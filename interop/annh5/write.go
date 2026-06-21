package annh5

import (
	"encoding/binary"
	"math"
	"os"
	"path/filepath"
	"sort"
)

// Write writes attrs and datasets to an HDF5 file at path, creating parent
// directories. attrs values may be string, bool, any signed/unsigned integer, or
// float32/float64; everything else is rejected rather than guessed. The file uses
// 8-byte offsets and lengths, a superblock version 0, an old-style symbol-table
// root group, and contiguous data layout, the shape ann-benchmarks writes and
// reads.
func Write(path string, attrs map[string]any, datasets []Dataset) error {
	for _, d := range datasets {
		if err := d.validate(); err != nil {
			return err
		}
	}
	b, err := encodeFile(attrs, datasets)
	if err != nil {
		return err
	}
	if err := os.MkdirAll(filepath.Dir(path), 0o755); err != nil {
		return err
	}
	return os.WriteFile(path, b, 0o644)
}

const (
	offSize = 8
	lenSize = 8
	// sentinel for an undefined 8-byte address (free space, sibling pointers).
	undefAddr = uint64(0xffffffffffffffff)
	// the local heap reserves its first 8 bytes; names start after them.
	heapNameStart = 8
	// H5HL_FREE_NULL: a free-list head of 1 means the heap has no free block.
	heapFreeNull = uint64(1)
)

// encodeFile lays out the whole file. Sizes are computed first so every forward
// reference (root header address, B-tree and heap addresses, each dataset's
// header and data address) is known before any bytes are written, then the file
// is emitted in one pass.
func encodeFile(attrs map[string]any, datasets []Dataset) ([]byte, error) {
	ds := sortDatasets(datasets)

	// Attribute object-header messages, built independently of any address.
	attrMsgs, err := encodeAttrMessages(attrs)
	if err != nil {
		return nil, err
	}

	// Root object header: a symbol-table message plus the attributes.
	symTableMsgLen := 8 + 2*offSize // message header + (btree addr, heap addr)
	rootMsgsLen := symTableMsgLen
	for _, m := range attrMsgs {
		rootMsgsLen += len(m)
	}
	rootOHAddr := uint64(superblockLen())
	rootOHLen := objHeaderPrefixLen + rootMsgsLen

	// Local heap holding the dataset names.
	heapHeaderAddr := rootOHAddr + uint64(rootOHLen)
	heapHeaderLen := 8 + lenSize + lenSize + offSize // "HEAP"+ver+res, segsize, freelist, segaddr
	heapDataAddr := heapHeaderAddr + uint64(heapHeaderLen)
	heapData, nameOffsets := buildHeap(ds)
	heapDataLen := len(heapData)

	// Group B-tree and its single symbol-table node.
	btreeAddr := heapDataAddr + uint64(heapDataLen)
	btreeLen := 8 + 2*offSize + (lenSize + offSize + lenSize) // header, siblings, key0+child0+key1
	snodAddr := btreeAddr + uint64(btreeLen)
	snodLen := 8 + len(ds)*symEntryLen

	// Each dataset: an object header immediately followed by its raw data.
	dsOHAddr := make([]uint64, len(ds))
	dsDataAddr := make([]uint64, len(ds))
	cur := snodAddr + uint64(snodLen)
	for i, d := range ds {
		dsOHAddr[i] = cur
		ohLen := datasetOHLen(d)
		dsDataAddr[i] = cur + uint64(ohLen)
		dataLen := d.count() * d.elemSize()
		cur = dsDataAddr[i] + uint64(dataLen)
	}
	eof := cur

	out := make([]byte, eof)

	writeSuperblock(out, rootOHAddr, btreeAddr, heapHeaderAddr, eof)

	// Root object header.
	symBody := make([]byte, 2*offSize)
	putU64(symBody[0:], btreeAddr)
	putU64(symBody[offSize:], heapHeaderAddr)
	var rootMsgs []byte
	rootMsgs = append(rootMsgs, objHeaderMsg(msgSymbolTable, symBody)...)
	for _, m := range attrMsgs {
		rootMsgs = append(rootMsgs, m...)
	}
	writeObjHeader(out[rootOHAddr:], len(attrMsgs)+1, rootMsgs)

	// Local heap header and data segment.
	writeHeapHeader(out[heapHeaderAddr:], uint64(heapDataLen), heapDataAddr)
	copy(out[heapDataAddr:], heapData)

	// Group B-tree with one leaf child, the SNOD.
	writeGroupBTree(out[btreeAddr:], snodAddr, nameOffsets)

	// Symbol-table node listing the datasets.
	writeSNOD(out[snodAddr:], ds, nameOffsets, dsOHAddr)

	// Dataset object headers and data.
	for i, d := range ds {
		writeDatasetOH(out[dsOHAddr[i]:], d, dsDataAddr[i])
		writeDatasetData(out[dsDataAddr[i]:], d)
	}
	return out, nil
}

// superblockLen is the on-disk size of a version-0 superblock with the root
// group's symbol-table entry, for 8-byte offsets.
func superblockLen() int { return 96 }

func writeSuperblock(out []byte, rootOH, btree, heap, eof uint64) {
	copy(out[0:8], []byte("\x89HDF\r\n\x1a\n"))
	out[8] = 0  // superblock version
	out[9] = 0  // free-space version
	out[10] = 0 // root group symbol-table version
	out[11] = 0 // reserved
	out[12] = 0 // shared header message version
	out[13] = offSize
	out[14] = lenSize
	out[15] = 0
	binary.LittleEndian.PutUint16(out[16:18], 4)  // group leaf node K
	binary.LittleEndian.PutUint16(out[18:20], 16) // group internal node K
	binary.LittleEndian.PutUint32(out[20:24], 0)  // consistency flags
	putU64(out[24:], 0)                           // base address
	putU64(out[32:], undefAddr)                   // free-space address
	putU64(out[40:], eof)                         // end-of-file address
	putU64(out[48:], undefAddr)                   // driver info block
	// Root group symbol-table entry.
	putU64(out[56:], 0)        // link name offset
	putU64(out[64:], rootOH)   // object header address
	binary.LittleEndian.PutUint32(out[72:76], 1) // cache type 1: B-tree + heap in scratch
	binary.LittleEndian.PutUint32(out[76:80], 0) // reserved
	putU64(out[80:], btree)    // scratch: B-tree address
	putU64(out[88:], heap)     // scratch: heap address
}

// objHeaderPrefixLen is the version-1 object header prefix: version, reserved,
// message count, reference count, header size, padded to an 8-byte boundary.
const objHeaderPrefixLen = 16

func writeObjHeader(out []byte, nmsgs int, msgs []byte) {
	out[0] = 1 // version
	out[1] = 0
	binary.LittleEndian.PutUint16(out[2:4], uint16(nmsgs))
	binary.LittleEndian.PutUint32(out[4:8], 1) // reference count
	binary.LittleEndian.PutUint32(out[8:12], uint32(len(msgs)))
	copy(out[objHeaderPrefixLen:], msgs)
}

// objHeaderMsg frames one object-header message: a 2-byte type, a 2-byte body
// length padded to 8, a flags byte, three reserved bytes, then the padded body.
func objHeaderMsg(typ uint16, body []byte) []byte {
	padded := pad8(len(body))
	msg := make([]byte, 8+padded)
	binary.LittleEndian.PutUint16(msg[0:2], typ)
	binary.LittleEndian.PutUint16(msg[2:4], uint16(padded))
	msg[4] = 0 // flags
	copy(msg[8:], body)
	return msg
}

const (
	msgDataspace   = 0x0001
	msgDatatype    = 0x0003
	msgDataLayout  = 0x0008
	msgAttribute   = 0x000C
	msgSymbolTable = 0x0011
)

const symEntryLen = 2*offSize + 4 + 4 + 16 // name off, OH addr, cache type, reserved, scratch

// buildHeap lays out the dataset names in a local heap data segment, returning the
// segment bytes and each name's offset within it. The first heapNameStart bytes
// are reserved, matching libhdf5, and each name is null-terminated and 8-aligned.
func buildHeap(ds []Dataset) ([]byte, map[string]uint64) {
	offsets := map[string]uint64{}
	data := make([]byte, heapNameStart)
	for _, d := range ds {
		off := uint64(len(data))
		offsets[d.Name] = off
		data = append(data, []byte(d.Name)...)
		data = append(data, 0)
		for len(data)%8 != 0 {
			data = append(data, 0)
		}
	}
	if len(data) < 16 {
		data = append(data, make([]byte, 16-len(data))...)
	}
	return data, offsets
}

func writeHeapHeader(out []byte, segSize, segAddr uint64) {
	copy(out[0:4], []byte("HEAP"))
	out[4] = 0 // version
	putU64(out[8:], segSize)
	putU64(out[8+lenSize:], heapFreeNull)
	putU64(out[8+2*lenSize:], segAddr)
}

// writeGroupBTree writes a one-level group B-tree node with a single SNOD child.
// The keys bracket the node's names by their heap offsets; the reader only needs
// the child pointer, but h5py uses the keys to search, so they bound the range.
func writeGroupBTree(out []byte, snodAddr uint64, nameOffsets map[string]uint64) {
	copy(out[0:4], []byte("TREE"))
	out[4] = 0 // node type: group
	out[5] = 0 // node level: leaf
	binary.LittleEndian.PutUint16(out[6:8], 1)
	p := 8
	putU64(out[p:], undefAddr) // left sibling
	p += offSize
	putU64(out[p:], undefAddr) // right sibling
	p += offSize
	lo, hi := keyBounds(nameOffsets)
	putU64(out[p:], lo) // key 0
	p += lenSize
	putU64(out[p:], snodAddr) // child 0
	p += offSize
	putU64(out[p:], hi) // key 1
}

func keyBounds(nameOffsets map[string]uint64) (lo, hi uint64) {
	first := true
	for _, o := range nameOffsets {
		if first || o < lo {
			lo = o
		}
		if first || o > hi {
			hi = o
		}
		first = false
	}
	return lo, hi
}

// writeSNOD writes the symbol-table node entries, one per dataset, sorted by name.
func writeSNOD(out []byte, ds []Dataset, nameOffsets map[string]uint64, ohAddr []uint64) {
	copy(out[0:4], []byte("SNOD"))
	out[4] = 1 // version
	out[5] = 0
	binary.LittleEndian.PutUint16(out[6:8], uint16(len(ds)))
	sorted := append([]Dataset(nil), ds...)
	sort.Slice(sorted, func(i, j int) bool { return sorted[i].Name < sorted[j].Name })
	p := 8
	for i, d := range sorted {
		putU64(out[p:], nameOffsets[d.Name]) // link name offset
		putU64(out[p+offSize:], ohAddr[i])   // object header address
		// cache type 0, reserved, and 16 scratch bytes are all zero.
		p += symEntryLen
	}
}

// datasetOHLen is the size of one dataset's object header: prefix plus the
// dataspace, datatype, and contiguous-layout messages.
func datasetOHLen(d Dataset) int {
	return objHeaderPrefixLen +
		len(objHeaderMsg(msgDataspace, dataspaceBody(d.Shape))) +
		len(objHeaderMsg(msgDatatype, datatypeBody(d.Kind))) +
		len(objHeaderMsg(msgDataLayout, layoutBody(0, d.count()*d.elemSize())))
}

func writeDatasetOH(out []byte, d Dataset, dataAddr uint64) {
	var msgs []byte
	msgs = append(msgs, objHeaderMsg(msgDataspace, dataspaceBody(d.Shape))...)
	msgs = append(msgs, objHeaderMsg(msgDatatype, datatypeBody(d.Kind))...)
	msgs = append(msgs, objHeaderMsg(msgDataLayout, layoutBody(dataAddr, d.count()*d.elemSize()))...)
	writeObjHeader(out, 3, msgs)
}

func writeDatasetData(out []byte, d Dataset) {
	switch d.Kind {
	case F32:
		for i, v := range d.F32 {
			binary.LittleEndian.PutUint32(out[i*4:], math.Float32bits(v))
		}
	case I32:
		for i, v := range d.I32 {
			binary.LittleEndian.PutUint32(out[i*4:], uint32(v))
		}
	}
}

// dataspaceBody encodes a simple dataspace message (version 1) for the given
// shape. A scalar attribute uses dataspaceScalar instead.
func dataspaceBody(shape []int) []byte {
	b := make([]byte, 8+len(shape)*lenSize)
	b[0] = 1            // version
	b[1] = byte(len(shape)) // dimensionality
	p := 8
	for _, dim := range shape {
		putU64(b[p:], uint64(dim))
		p += lenSize
	}
	return b
}

func dataspaceScalar() []byte {
	b := make([]byte, 8)
	b[0] = 1 // version
	b[1] = 0 // rank 0: scalar
	return b
}

// datatypeBody encodes a datatype message for a dataset element type.
func datatypeBody(k Kind) []byte {
	switch k {
	case I32:
		return fixedPointType(4, true)
	default:
		return floatType(4)
	}
}

// fixedPointType encodes a little-endian fixed-point integer datatype message.
func fixedPointType(size int, signed bool) []byte {
	b := make([]byte, 12)
	b[0] = (1 << 4) | 0x00 // version 1, class 0 (fixed-point)
	if signed {
		b[1] = 0x08 // little-endian, signed
	}
	binary.LittleEndian.PutUint32(b[4:8], uint32(size))
	binary.LittleEndian.PutUint16(b[8:10], 0)              // bit offset
	binary.LittleEndian.PutUint16(b[10:12], uint16(size*8)) // precision
	return b
}

// floatType encodes a little-endian IEEE 754 floating-point datatype message for
// a 4- or 8-byte float.
func floatType(size int) []byte {
	b := make([]byte, 20)
	b[0] = (1 << 4) | 0x01 // version 1, class 1 (floating-point)
	b[1] = 0x20            // little-endian, mantissa normalization: implied MSB set
	if size == 8 {
		b[2] = 63 // sign bit location
	} else {
		b[2] = 31
	}
	binary.LittleEndian.PutUint32(b[4:8], uint32(size))
	binary.LittleEndian.PutUint16(b[8:10], 0) // bit offset
	if size == 8 {
		binary.LittleEndian.PutUint16(b[10:12], 64) // precision
		b[12] = 52                                  // exponent location
		b[13] = 11                                  // exponent size
		b[14] = 0                                   // mantissa location
		b[15] = 52                                  // mantissa size
		binary.LittleEndian.PutUint32(b[16:20], 1023)
	} else {
		binary.LittleEndian.PutUint16(b[10:12], 32)
		b[12] = 23
		b[13] = 8
		b[14] = 0
		b[15] = 23
		binary.LittleEndian.PutUint32(b[16:20], 127)
	}
	return b
}

// layoutBody encodes a version-3 contiguous data layout message.
func layoutBody(addr uint64, size int) []byte {
	b := make([]byte, 2+offSize+lenSize)
	b[0] = 3 // version
	b[1] = 1 // class: contiguous
	putU64(b[2:], addr)
	putU64(b[2+offSize:], uint64(size))
	return b
}

func putU64(b []byte, v uint64) { binary.LittleEndian.PutUint64(b[0:8], v) }

func pad8(n int) int { return (n + 7) &^ 7 }

func boolToInt(v bool) int64 {
	if v {
		return 1
	}
	return 0
}
