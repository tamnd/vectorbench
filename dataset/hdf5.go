package dataset

import (
	"bytes"
	"compress/zlib"
	"encoding/binary"
	"fmt"
	"io"
	"math"
	"os"
)

// A pure-Go reader for the HDF5 subset the ann-benchmarks containers use: one
// file holding the train, test, neighbors, and distances datasets plus a root
// `distance` attribute naming the metric. It parses superblock v0 and v2/v3,
// object headers v1 and v2, old-style symbol-table groups and compact link
// messages, contiguous and chunked (v1 B-tree) data layout, and the gzip and
// shuffle filters. Anything outside that subset fails loud rather than guessing.
// See bench spec doc 04 section 3.3.

const hdf5Sig = "\x89HDF\r\n\x1a\n"

type hdf5File struct {
	data    []byte
	offSize int
	lenSize int
	root    uint64 // root group object header address
}

// hdf5Dataset is a parsed dataset: its shape, element type, and the raw
// row-major bytes after any filter decode.
type hdf5Dataset struct {
	shape   []int
	class   int // 0 = fixed-point integer, 1 = floating-point
	size    int // bytes per element
	signed  bool
	littleE bool
	raw     []byte
}

func openHDF5(path string) (*hdf5File, error) {
	data, err := os.ReadFile(path)
	if err != nil {
		return nil, err
	}
	if len(data) < 8 || string(data[:8]) != hdf5Sig {
		return nil, fmt.Errorf("hdf5: bad signature")
	}
	h := &hdf5File{data: data}
	switch data[8] {
	case 0, 1:
		return h, h.parseSuperblockV0()
	case 2, 3:
		return h, h.parseSuperblockV23()
	default:
		return nil, fmt.Errorf("hdf5: unsupported superblock version %d", data[8])
	}
}

func (h *hdf5File) parseSuperblockV0() error {
	d := h.data
	h.offSize = int(d[13])
	h.lenSize = int(d[14])
	// base(off), freespace(off), eof(off), driverinfo(off) start at byte 24,
	// then the root group symbol table entry: link name offset, object header
	// address, cache type, reserved, scratch.
	p := 24 + 4*h.offSize
	p += h.offSize // skip symbol table entry link name offset
	h.root = h.readOff(p)
	return nil
}

func (h *hdf5File) parseSuperblockV23() error {
	d := h.data
	h.offSize = int(d[9])
	h.lenSize = int(d[10])
	// base(off), superblock extension(off), eof(off), root object header(off)
	p := 12
	p += 3 * h.offSize
	h.root = h.readOff(p)
	return nil
}

func (h *hdf5File) readOff(p int) uint64 { return h.readUint(p, h.offSize) }

func (h *hdf5File) readUint(p, size int) uint64 {
	var v uint64
	for i := 0; i < size; i++ {
		v |= uint64(h.data[p+i]) << (8 * i)
	}
	return v
}

func undef(v uint64, size int) bool {
	mask := uint64(0xffffffffffffffff)
	if size < 8 {
		mask = (uint64(1) << (8 * size)) - 1
	}
	return v == mask
}

// group resolves a group's object header into the named children and any
// attributes. It dispatches on object header version.
func (h *hdf5File) readObjectHeader(addr uint64) (*objHeader, error) {
	if string(h.data[addr:addr+4]) == "OHDR" {
		return h.readObjectHeaderV2(addr)
	}
	return h.readObjectHeaderV1(addr)
}

type objHeader struct {
	links map[string]uint64  // child name -> object header address
	attrs map[string][]byte  // attribute name -> raw value bytes (datatype-decoded externally)
	attrS map[string]string  // string attributes decoded
	attrN map[string]float64 // numeric (int or float) scalar attributes decoded
	msgs  []rawMsg
}

type rawMsg struct {
	typ  uint16
	body []byte
}

func (h *hdf5File) readObjectHeaderV1(addr uint64) (*objHeader, error) {
	d := h.data
	nmsg := int(binary.LittleEndian.Uint16(d[addr+2 : addr+4]))
	oh := &objHeader{links: map[string]uint64{}, attrs: map[string][]byte{}, attrS: map[string]string{}, attrN: map[string]float64{}}
	// First block: messages begin 16 bytes in (12-byte prefix padded to 8).
	type block struct{ start, end int }
	blocks := []block{{int(addr) + 16, 0}}
	// The block length comes from header size; track remaining message count.
	hdrSize := int(binary.LittleEndian.Uint32(d[addr+8 : addr+12]))
	blocks[0].end = blocks[0].start + hdrSize
	read := 0
	for bi := 0; bi < len(blocks) && read < nmsg; bi++ {
		p := blocks[bi].start
		for p+8 <= blocks[bi].end && read < nmsg {
			typ := binary.LittleEndian.Uint16(d[p : p+2])
			size := int(binary.LittleEndian.Uint16(d[p+2 : p+4]))
			body := d[p+8 : p+8+size]
			read++
			p += 8 + size
			if typ == 0x0010 { // object header continuation
				off := h.readOff2(body, 0)
				ln := h.readLen2(body, h.offSize)
				blocks = append(blocks, block{int(off), int(off) + int(ln)})
				continue
			}
			h.handleMessage(oh, typ, body)
		}
	}
	return oh, nil
}

func (h *hdf5File) readObjectHeaderV2(addr uint64) (*objHeader, error) {
	d := h.data
	oh := &objHeader{links: map[string]uint64{}, attrs: map[string][]byte{}, attrS: map[string]string{}, attrN: map[string]float64{}}
	p := int(addr) + 4 // skip "OHDR"
	_ = d[p]           // version
	flags := d[p+1]
	p += 2
	if flags&0x20 != 0 { // times present
		p += 16
	}
	if flags&0x10 != 0 { // max compact / min dense
		p += 4
	}
	// Size of chunk 0 field width is encoded in the low 2 bits of flags.
	chunkFieldLen := 1 << (flags & 0x03)
	chunkSize := int(h.readUint(p, chunkFieldLen))
	p += chunkFieldLen
	creationOrder := flags&0x04 != 0

	blockStart, blockEnd := p, p+chunkSize
	type block struct{ start, end int }
	blocks := []block{{blockStart, blockEnd}}
	for bi := 0; bi < len(blocks); bi++ {
		q := blocks[bi].start
		end := blocks[bi].end
		for q+4 <= end {
			typ := uint16(d[q])
			size := int(binary.LittleEndian.Uint16(d[q+1 : q+3]))
			q += 4
			if creationOrder {
				q += 2
			}
			if q+size > end {
				break
			}
			body := d[q : q+size]
			q += size
			if typ == 0x0010 {
				off := h.readOff2(body, 0)
				ln := h.readLen2(body, h.offSize)
				// v2 continuation blocks carry an "OCHK" signature + trailing checksum.
				s := int(off)
				e := s + int(ln)
				if string(d[s:s+4]) == "OCHK" {
					blocks = append(blocks, block{s + 4, e - 4})
				} else {
					blocks = append(blocks, block{s, e})
				}
				continue
			}
			h.handleMessage(oh, typ, body)
		}
	}
	return oh, nil
}

func (h *hdf5File) readOff2(b []byte, p int) uint64 { return leUint(b[p : p+h.offSize]) }
func (h *hdf5File) readLen2(b []byte, p int) uint64 { return leUint(b[p : p+h.lenSize]) }

func leUint(b []byte) uint64 {
	var v uint64
	for i := 0; i < len(b); i++ {
		v |= uint64(b[i]) << (8 * i)
	}
	return v
}

func (h *hdf5File) handleMessage(oh *objHeader, typ uint16, body []byte) {
	switch typ {
	case 0x0011: // symbol table (old-style group)
		btree := h.readOff2(body, 0)
		heap := h.readOff2(body, h.offSize)
		h.walkSymbolTable(oh, btree, heap)
	case 0x0006: // link message (new-style compact group)
		h.parseLinkMessage(oh, body)
	case 0x000C: // attribute
		h.parseAttribute(oh, body)
	}
	oh.msgs = append(oh.msgs, rawMsg{typ, append([]byte(nil), body...)})
}

// walkSymbolTable follows a v1 B-tree of group nodes to the SNOD symbol table
// nodes and reads each child's name (from the local heap) and object header.
func (h *hdf5File) walkSymbolTable(oh *objHeader, btree, heap uint64) {
	heapData := h.localHeapData(heap)
	h.walkBTreeGroup(oh, btree, heapData)
}

func (h *hdf5File) localHeapData(addr uint64) uint64 {
	// HEAP signature, version, reserved(3), data segment size(len), free list
	// head(len), data segment address(off). Return the data segment address.
	p := int(addr) + 8
	p += h.lenSize // data segment size
	p += h.lenSize // free list head offset
	return h.readOff(p)
}

func (h *hdf5File) walkBTreeGroup(oh *objHeader, addr, heapData uint64) {
	d := h.data
	p := int(addr)
	if string(d[p:p+4]) != "TREE" {
		return
	}
	nodeType := d[p+4]
	nodeLevel := d[p+5]
	entries := int(binary.LittleEndian.Uint16(d[p+6 : p+8]))
	_ = nodeType
	q := p + 8 + 2*h.offSize // skip left and right sibling addresses
	// keys and child pointers alternate: key0, child0, key1, child1, ... keyN.
	// For group nodes a key is a length-sized offset into the local heap.
	q += h.lenSize // first key
	for i := 0; i < entries; i++ {
		child := h.readOff(q)
		q += h.offSize
		q += h.lenSize // next key
		if nodeLevel > 0 {
			h.walkBTreeGroup(oh, child, heapData)
		} else {
			h.readSNOD(oh, child, heapData)
		}
	}
}

func (h *hdf5File) readSNOD(oh *objHeader, addr, heapData uint64) {
	d := h.data
	p := int(addr)
	if string(d[p:p+4]) != "SNOD" {
		return
	}
	nsyms := int(binary.LittleEndian.Uint16(d[p+6 : p+8]))
	q := p + 8
	for i := 0; i < nsyms; i++ {
		nameOff := h.readOff(q)
		objHdr := h.readOff(q + h.offSize)
		q += 2*h.offSize + 4 + 4 + 16 // name off, obj hdr, cache type, reserved, scratch
		name := h.cstr(heapData + nameOff)
		oh.links[name] = objHdr
	}
}

func (h *hdf5File) cstr(addr uint64) string {
	d := h.data
	end := addr
	for end < uint64(len(d)) && d[end] != 0 {
		end++
	}
	return string(d[addr:end])
}

// parseLinkMessage reads a compact link: version, flags, optional type and
// creation order, the name, and a hard-link object header address.
func (h *hdf5File) parseLinkMessage(oh *objHeader, b []byte) {
	p := 1 // version
	flags := b[p]
	p++
	linkType := byte(0)
	if flags&0x08 != 0 {
		linkType = b[p]
		p++
	}
	if flags&0x04 != 0 { // creation order
		p += 8
	}
	if flags&0x10 != 0 { // link name charset
		p++
	}
	nameLenSize := 1 << (flags & 0x03)
	nameLen := int(leUint(b[p : p+nameLenSize]))
	p += nameLenSize
	name := string(b[p : p+nameLen])
	p += nameLen
	if linkType == 0 { // hard link
		oh.links[name] = leUint(b[p : p+h.offSize])
	}
}

// parseAttribute reads an attribute message far enough to capture a scalar
// fixed-length string value, which is all the ann-benchmarks `distance` attr is.
func (h *hdf5File) parseAttribute(oh *objHeader, b []byte) {
	ver := b[0]
	var nameSize, dtSize, dsSize int
	var p int
	switch ver {
	case 1:
		nameSize = int(binary.LittleEndian.Uint16(b[2:4]))
		dtSize = int(binary.LittleEndian.Uint16(b[4:6]))
		dsSize = int(binary.LittleEndian.Uint16(b[6:8]))
		p = 8
		name := cstrTrim(b[p : p+pad8(nameSize)])
		p += pad8(nameSize)
		dt := b[p : p+pad8(dtSize)]
		p += pad8(dtSize)
		p += pad8(dsSize)
		h.storeAttr(oh, name, dt, b[p:])
	case 2, 3:
		nameSize = int(binary.LittleEndian.Uint16(b[2:4]))
		dtSize = int(binary.LittleEndian.Uint16(b[4:6]))
		dsSize = int(binary.LittleEndian.Uint16(b[6:8]))
		p = 8
		if ver == 3 {
			p++ // name character set encoding
		}
		name := cstrTrim(b[p : p+nameSize])
		p += nameSize
		dt := b[p : p+dtSize]
		p += dtSize
		p += dsSize
		h.storeAttr(oh, name, dt, b[p:])
	}
}

func (h *hdf5File) storeAttr(oh *objHeader, name string, dt, val []byte) {
	oh.attrs[name] = append([]byte(nil), val...)
	if len(dt) == 0 {
		return
	}
	// datatype class is the low 4 bits of dt[0].
	switch dt[0] & 0x0f {
	case 0: // fixed-point integer
		if n, ok := decodeIntAttr(dt, val); ok {
			oh.attrN[name] = n
		}
	case 1: // floating-point
		if n, ok := decodeFloatAttr(dt, val); ok {
			oh.attrN[name] = n
		}
	case 3: // fixed-length string, stored inline
		oh.attrS[name] = cstrTrim(val)
	case 9: // variable-length; a string when the bit field low nibble is 1
		if len(dt) > 1 && dt[1]&0x0f == 1 {
			if s, ok := h.readVlenString(val); ok {
				oh.attrS[name] = s
			}
		}
	}
}

// decodeIntAttr reads a scalar fixed-point integer attribute value using the
// datatype's element size, byte order, and signedness. ann-benchmarks writes
// count, run_count, and the boolean flags this way.
func decodeIntAttr(dt, val []byte) (float64, bool) {
	if len(dt) < 8 {
		return 0, false
	}
	size := int(binary.LittleEndian.Uint32(dt[4:8]))
	if size == 0 || len(val) < size {
		return 0, false
	}
	le := dt[1]&0x01 == 0
	signed := dt[1]&0x08 != 0
	u := orderUint(val[:size], le)
	if signed {
		switch size {
		case 1:
			return float64(int8(u)), true
		case 2:
			return float64(int16(u)), true
		case 4:
			return float64(int32(u)), true
		case 8:
			return float64(int64(u)), true
		}
	}
	return float64(u), true
}

// decodeFloatAttr reads a scalar IEEE float attribute value. build_time and
// best_search_time come through here.
func decodeFloatAttr(dt, val []byte) (float64, bool) {
	if len(dt) < 8 {
		return 0, false
	}
	size := int(binary.LittleEndian.Uint32(dt[4:8]))
	le := dt[1]&0x01 == 0
	switch size {
	case 4:
		if len(val) < 4 {
			return 0, false
		}
		return float64(math.Float32frombits(orderU32(val[:4], le))), true
	case 8:
		if len(val) < 8 {
			return 0, false
		}
		return math.Float64frombits(orderU64(val[:8], le)), true
	}
	return 0, false
}

// readVlenString resolves a variable-length string attribute value. The inline
// value is a descriptor (element count, global heap address, object index); the
// bytes live in a global heap collection. h5py writes the root `distance`
// attribute this way under both the default and latest libvers.
func (h *hdf5File) readVlenString(val []byte) (string, bool) {
	if len(val) < 4+h.offSize+4 {
		return "", false
	}
	addr := leUint(val[4 : 4+h.offSize])
	index := binary.LittleEndian.Uint32(val[4+h.offSize : 8+h.offSize])
	b, ok := h.globalHeapObject(addr, uint16(index))
	if !ok {
		return "", false
	}
	return cstrTrim(b), true
}

// globalHeapObject reads one object out of a GCOL collection by its index.
func (h *hdf5File) globalHeapObject(addr uint64, index uint16) ([]byte, bool) {
	d := h.data
	p := int(addr)
	if p+8 > len(d) || string(d[p:p+4]) != "GCOL" {
		return nil, false
	}
	collSize := int(h.readLen2(d, p+8))
	end := p + collSize
	q := p + 8 + h.lenSize
	for q+8+h.lenSize <= end {
		idx := binary.LittleEndian.Uint16(d[q : q+2])
		if idx == 0 { // index 0 marks the free space terminator
			break
		}
		objSize := int(h.readUint(q+8, h.lenSize))
		dataStart := q + 8 + h.lenSize
		if idx == index {
			if dataStart+objSize > len(d) {
				return nil, false
			}
			return d[dataStart : dataStart+objSize], true
		}
		q = dataStart + pad8(objSize)
	}
	return nil, false
}

func cstrTrim(b []byte) string {
	if i := bytes.IndexByte(b, 0); i >= 0 {
		b = b[:i]
	}
	return string(b)
}

func pad8(n int) int { return (n + 7) &^ 7 }

// dataset parses a named child dataset into shape, element type, and raw bytes.
func (h *hdf5File) dataset(name string) (*hdf5Dataset, error) {
	root, err := h.readObjectHeader(h.root)
	if err != nil {
		return nil, err
	}
	addr, ok := root.links[name]
	if !ok {
		return nil, fmt.Errorf("hdf5: no dataset %q", name)
	}
	oh, err := h.readObjectHeader(addr)
	if err != nil {
		return nil, err
	}
	ds := &hdf5Dataset{littleE: true}
	var layoutBody, filterBody []byte
	for _, m := range oh.msgs {
		switch m.typ {
		case 0x0001: // dataspace
			ds.shape = h.parseDataspace(m.body)
		case 0x0003: // datatype
			ds.class, ds.size, ds.signed, ds.littleE = parseDatatype(m.body)
		case 0x0008: // data layout
			layoutBody = m.body
		case 0x000B: // filter pipeline
			filterBody = m.body
		}
	}
	if ds.shape == nil || layoutBody == nil {
		return nil, fmt.Errorf("hdf5: dataset %q missing dataspace or layout", name)
	}
	raw, err := h.readLayout(layoutBody, filterBody, ds)
	if err != nil {
		return nil, err
	}
	ds.raw = raw
	return ds, nil
}

func (h *hdf5File) parseDataspace(b []byte) []int {
	ver := b[0]
	ndims := int(b[1])
	var p int
	if ver == 1 {
		p = 8
	} else {
		p = 4 // version, dimensionality, flags, type
	}
	dims := make([]int, ndims)
	for i := 0; i < ndims; i++ {
		dims[i] = int(leUint(b[p : p+h.lenSize]))
		p += h.lenSize
	}
	return dims
}

func parseDatatype(b []byte) (class, size int, signed, littleE bool) {
	class = int(b[0] & 0x0f)
	bits0 := b[1]
	size = int(binary.LittleEndian.Uint32(b[4:8]))
	littleE = bits0&0x01 == 0
	if class == 0 { // fixed-point
		signed = bits0&0x08 != 0
	}
	return
}

func (h *hdf5File) readLayout(b, filter []byte, ds *hdf5Dataset) ([]byte, error) {
	ver := b[0]
	total := ds.size
	for _, s := range ds.shape {
		total *= s
	}
	if ver == 4 || ver == 5 {
		return h.readLayoutV4(b, filter, ds, total)
	}
	if ver != 3 {
		return nil, fmt.Errorf("hdf5: unsupported data layout version %d", ver)
	}
	class := b[1]
	switch class {
	case 0: // compact
		size := int(binary.LittleEndian.Uint16(b[2:4]))
		return b[4 : 4+size], nil
	case 1: // contiguous
		addr := h.readOff2(b, 2)
		size := int(h.readLen2(b, 2+h.offSize))
		if undef(addr, h.offSize) {
			return make([]byte, total), nil
		}
		return h.data[addr : addr+uint64(size)], nil
	case 2: // chunked
		return h.readChunked(b, filter, ds, total)
	default:
		return nil, fmt.Errorf("hdf5: unknown layout class %d", class)
	}
}

func (h *hdf5File) readChunked(b, filter []byte, ds *hdf5Dataset, total int) ([]byte, error) {
	// version 3 chunked: class(1), dimensionality(1), btree address(off), then
	// per-dimension chunk sizes (4 bytes each, dimensionality of them, the last
	// being the element size), so chunk shape is the first ndims-1 entries.
	dimr := int(b[2])
	p := 3
	btree := h.readOff2(b, p)
	p += h.offSize
	chunkDims := make([]int, dimr)
	for i := 0; i < dimr; i++ {
		chunkDims[i] = int(binary.LittleEndian.Uint32(b[p : p+4]))
		p += 4
	}
	// chunkDims has ndims+1 entries: the last is element size.
	ndims := len(ds.shape)
	out := make([]byte, total)
	filters := parseFilterPipeline(filter)
	rowBytes := make([]int, ndims)
	stride := ds.size
	for i := ndims - 1; i >= 0; i-- {
		rowBytes[i] = stride
		stride *= ds.shape[i]
	}
	chunkElemBytes := ds.size
	for i := 0; i < ndims; i++ {
		chunkElemBytes *= chunkDims[i]
	}
	if err := h.walkChunkBTree(btree, ndims, chunkDims, ds, filters, out, rowBytes, chunkElemBytes); err != nil {
		return nil, err
	}
	return out, nil
}

func (h *hdf5File) walkChunkBTree(addr uint64, ndims int, chunkDims []int, ds *hdf5Dataset, filters []uint16, out []byte, rowBytes []int, chunkElemBytes int) error {
	d := h.data
	p := int(addr)
	if string(d[p:p+4]) != "TREE" {
		return fmt.Errorf("hdf5: chunk btree missing TREE at %d", addr)
	}
	level := d[p+5]
	entries := int(binary.LittleEndian.Uint16(d[p+6 : p+8]))
	q := p + 8 + 2*h.offSize
	// Each key for a raw-data chunk: chunk size(4), filter mask(4), then
	// (dimensionality) 8-byte offsets, where dimensionality = ndims+1.
	keyLen := 8 + (ndims+1)*8
	for i := 0; i < entries; i++ {
		chunkSize := int(binary.LittleEndian.Uint32(d[q : q+4]))
		filterMask := binary.LittleEndian.Uint32(d[q+4 : q+8])
		offs := make([]int, ndims)
		for dctr := 0; dctr < ndims; dctr++ {
			offs[dctr] = int(binary.LittleEndian.Uint64(d[q+8+dctr*8 : q+16+dctr*8]))
		}
		q += keyLen
		child := h.readOff(q)
		q += h.offSize
		if level > 0 {
			if err := h.walkChunkBTree(child, ndims, chunkDims, ds, filters, out, rowBytes, chunkElemBytes); err != nil {
				return err
			}
			continue
		}
		chunkRaw := d[child : child+uint64(chunkSize)]
		dec, err := applyFilters(chunkRaw, filters, filterMask, chunkElemBytes, ds.size)
		if err != nil {
			return err
		}
		h.scatterChunk(out, dec, offs, chunkDims, ds, rowBytes)
	}
	return nil
}

// scatterChunk copies a decoded chunk into the right place in the row-major
// output, clipping at the dataset edges where a chunk overhangs.
func (h *hdf5File) scatterChunk(out, chunk []byte, offs, chunkDims []int, ds *hdf5Dataset, rowBytes []int) {
	ndims := len(ds.shape)
	if ndims == 2 {
		rows, cols := chunkDims[0], chunkDims[1]
		for r := 0; r < rows; r++ {
			dr := offs[0] + r
			if dr >= ds.shape[0] {
				break
			}
			copyCols := cols
			if offs[1]+copyCols > ds.shape[1] {
				copyCols = ds.shape[1] - offs[1]
			}
			srcOff := r * cols * ds.size
			dstOff := dr*rowBytes[0] + offs[1]*ds.size
			n := copyCols * ds.size
			copy(out[dstOff:dstOff+n], chunk[srcOff:srcOff+n])
		}
		return
	}
	// 1-D fallback.
	dstOff := offs[0] * ds.size
	n := chunkDims[0] * ds.size
	if dstOff+n > len(out) {
		n = len(out) - dstOff
	}
	copy(out[dstOff:dstOff+n], chunk[:n])
}

// readLayoutV4 handles data layout message versions 4 and 5, used by the
// "latest" libver. Compact and contiguous match version 3. For chunked it reads
// the version-4 dimension encoding and supports the single-chunk index, where
// one chunk covers the whole dataset (filtered or not). Other chunk index types
// (fixed array, extensible array, v2 B-tree) are not produced by the
// ann-benchmarks writers and fail loud here.
func (h *hdf5File) readLayoutV4(b, filter []byte, ds *hdf5Dataset, total int) ([]byte, error) {
	class := b[1]
	switch class {
	case 0: // compact
		size := int(binary.LittleEndian.Uint16(b[2:4]))
		return b[4 : 4+size], nil
	case 1: // contiguous
		addr := h.readOff2(b, 2)
		size := int(h.readLen2(b, 2+h.offSize))
		if undef(addr, h.offSize) {
			return make([]byte, total), nil
		}
		return h.data[addr : addr+uint64(size)], nil
	case 2: // chunked
		// version, class, flags, dimensionality, dim-size-encoded-length.
		flags := b[2]
		dimr := int(b[3])
		encLen := int(b[4])
		p := 5
		chunkDims := make([]int, dimr)
		for i := 0; i < dimr; i++ {
			chunkDims[i] = int(leUint(b[p : p+encLen]))
			p += encLen
		}
		indexType := b[p]
		p++
		if indexType != 1 {
			return nil, fmt.Errorf("hdf5: unsupported chunk index type %d (only single-chunk)", indexType)
		}
		filters := parseFilterPipeline(filter)
		var chunkSize int
		var filterMask uint32
		if flags&0x02 != 0 { // single chunk written with filters
			chunkSize = int(leUint(b[p : p+h.lenSize]))
			p += h.lenSize
			filterMask = uint32(leUint(b[p : p+4]))
			p += 4
		}
		addr := leUint(b[p : p+h.offSize])
		if undef(addr, h.offSize) {
			return make([]byte, total), nil
		}
		if flags&0x02 == 0 { // unfiltered single chunk holds the raw bytes
			return h.data[addr : addr+uint64(total)], nil
		}
		raw := h.data[addr : addr+uint64(chunkSize)]
		// chunkDims carries the element-size as its last entry; the leading
		// entries are the chunk shape, which here equals the dataset shape.
		chunkElemBytes := ds.size
		for i := 0; i < len(ds.shape); i++ {
			chunkElemBytes *= chunkDims[i]
		}
		dec, err := applyFilters(raw, filters, filterMask, chunkElemBytes, ds.size)
		if err != nil {
			return nil, err
		}
		if len(dec) < total {
			return nil, fmt.Errorf("hdf5: single chunk decoded %d bytes, want %d", len(dec), total)
		}
		return dec[:total], nil
	default:
		return nil, fmt.Errorf("hdf5: unknown layout class %d", class)
	}
}

func parseFilterPipeline(b []byte) []uint16 {
	if len(b) == 0 {
		return nil
	}
	ver := b[0]
	nfilt := int(b[1])
	var ids []uint16
	p := 2
	if ver == 1 {
		p = 8
	}
	for i := 0; i < nfilt; i++ {
		id := binary.LittleEndian.Uint16(b[p : p+2])
		p += 2
		nameLen := 0
		if ver == 1 || id >= 256 {
			nameLen = int(binary.LittleEndian.Uint16(b[p : p+2]))
			p += 2
		}
		p += 2 // flags
		ncv := int(binary.LittleEndian.Uint16(b[p : p+2]))
		p += 2
		if ver == 1 {
			p += pad8(nameLen)
		} else {
			p += nameLen
		}
		p += 4 * ncv
		if ver == 1 && ncv%2 == 1 {
			p += 4
		}
		ids = append(ids, id)
	}
	return ids
}

func applyFilters(raw []byte, filters []uint16, mask uint32, chunkBytes, elemSize int) ([]byte, error) {
	// Filters are stored in pipeline order and applied in reverse on read.
	out := raw
	for i := len(filters) - 1; i >= 0; i-- {
		if mask&(1<<uint(i)) != 0 {
			continue // filter skipped for this chunk
		}
		switch filters[i] {
		case 1: // deflate (zlib-wrapped)
			zr, err := zlib.NewReader(bytes.NewReader(out))
			if err != nil {
				return nil, fmt.Errorf("hdf5: deflate: %w", err)
			}
			dec, err := io.ReadAll(zr)
			zr.Close()
			if err != nil {
				return nil, fmt.Errorf("hdf5: deflate read: %w", err)
			}
			out = dec
		case 2: // shuffle
			out = unshuffle(out, elemSize)
		default:
			return nil, fmt.Errorf("hdf5: unsupported filter id %d", filters[i])
		}
	}
	return out, nil
}

// unshuffle reverses the byte-shuffle filter: bytes are stored plane by plane
// (all first bytes, then all second bytes, ...) and rearranged back to element
// order.
func unshuffle(in []byte, elemSize int) []byte {
	if elemSize <= 1 {
		return in
	}
	n := len(in) / elemSize
	out := make([]byte, len(in))
	for b := 0; b < elemSize; b++ {
		for i := 0; i < n; i++ {
			out[i*elemSize+b] = in[b*n+i]
		}
	}
	return out
}

// Float32Matrix returns a named 2-D dataset as flat row-major float32, whatever
// the stored numeric type was, plus its row and column counts.
func (h *hdf5File) Float32Matrix(name string) ([]float32, int, int, error) {
	ds, err := h.dataset(name)
	if err != nil {
		return nil, 0, 0, err
	}
	if len(ds.shape) != 2 {
		return nil, 0, 0, fmt.Errorf("hdf5: %q is not 2-D (shape %v)", name, ds.shape)
	}
	rows, cols := ds.shape[0], ds.shape[1]
	out := make([]float32, rows*cols)
	for i := range out {
		out[i] = ds.elemFloat(i)
	}
	return out, rows, cols, nil
}

// Int32Matrix returns a named 2-D integer dataset as rows of uint32, the shape
// the ground-truth neighbor lists take.
func (h *hdf5File) Int32Matrix(name string) ([][]uint32, error) {
	ds, err := h.dataset(name)
	if err != nil {
		return nil, err
	}
	if len(ds.shape) != 2 {
		return nil, fmt.Errorf("hdf5: %q is not 2-D", name)
	}
	rows, cols := ds.shape[0], ds.shape[1]
	out := make([][]uint32, rows)
	for r := 0; r < rows; r++ {
		row := make([]uint32, cols)
		for c := 0; c < cols; c++ {
			row[c] = uint32(int64(ds.elemFloat(r*cols + c)))
		}
		out[r] = row
	}
	return out, nil
}

// Attr returns a decoded string attribute on the root group.
func (h *hdf5File) Attr(name string) (string, bool) {
	root, err := h.readObjectHeader(h.root)
	if err != nil {
		return "", false
	}
	s, ok := root.attrS[name]
	return s, ok
}

func (ds *hdf5Dataset) elemFloat(i int) float32 {
	b := ds.raw[i*ds.size : (i+1)*ds.size]
	if ds.class == 1 { // float
		switch ds.size {
		case 4:
			return math.Float32frombits(orderU32(b, ds.littleE))
		case 8:
			return float32(math.Float64frombits(orderU64(b, ds.littleE)))
		}
	}
	// fixed-point integer
	u := orderUint(b, ds.littleE)
	if ds.signed {
		switch ds.size {
		case 1:
			return float32(int8(u))
		case 2:
			return float32(int16(u))
		case 4:
			return float32(int32(u))
		case 8:
			return float32(int64(u))
		}
	}
	return float32(u)
}

func orderU32(b []byte, le bool) uint32 {
	if le {
		return binary.LittleEndian.Uint32(b)
	}
	return binary.BigEndian.Uint32(b)
}

func orderU64(b []byte, le bool) uint64 {
	if le {
		return binary.LittleEndian.Uint64(b)
	}
	return binary.BigEndian.Uint64(b)
}

func orderUint(b []byte, le bool) uint64 {
	v := uint64(0)
	if le {
		for i := len(b) - 1; i >= 0; i-- {
			v = v<<8 | uint64(b[i])
		}
	} else {
		for i := 0; i < len(b); i++ {
			v = v<<8 | uint64(b[i])
		}
	}
	return v
}

// ResultHDF5 is a read handle on an ann-benchmarks result file (not a dataset
// container): a flat root group of scalar attributes plus the times, neighbors,
// and distances datasets. It exposes the attributes and datasets the result
// interop in the result package needs to reconstruct a MeasurementRecord. See
// bench spec doc 08 section 4.5.
type ResultHDF5 struct {
	h    *hdf5File
	root *objHeader
}

// OpenResultHDF5 opens an ann-benchmarks-shaped result file for reading.
func OpenResultHDF5(path string) (*ResultHDF5, error) {
	h, err := openHDF5(path)
	if err != nil {
		return nil, err
	}
	root, err := h.readObjectHeader(h.root)
	if err != nil {
		return nil, err
	}
	return &ResultHDF5{h: h, root: root}, nil
}

// StringAttr returns a root string attribute.
func (r *ResultHDF5) StringAttr(name string) (string, bool) {
	s, ok := r.root.attrS[name]
	return s, ok
}

// NumberAttr returns a root numeric attribute as a float64, covering both the
// integer and floating-point attributes ann-benchmarks writes.
func (r *ResultHDF5) NumberAttr(name string) (float64, bool) {
	n, ok := r.root.attrN[name]
	return n, ok
}

// HasDataset reports whether a named child dataset is present.
func (r *ResultHDF5) HasDataset(name string) bool {
	_, ok := r.root.links[name]
	return ok
}

// Float32Vector returns a named 1-D float dataset, the shape the times dataset
// takes.
func (r *ResultHDF5) Float32Vector(name string) ([]float32, error) {
	ds, err := r.h.dataset(name)
	if err != nil {
		return nil, err
	}
	n := 1
	for _, s := range ds.shape {
		n *= s
	}
	out := make([]float32, n)
	for i := range out {
		out[i] = ds.elemFloat(i)
	}
	return out, nil
}

// Float32Matrix returns a named 2-D float dataset flattened row-major with its
// row and column counts, the shape distances takes.
func (r *ResultHDF5) Float32Matrix(name string) ([]float32, int, int, error) {
	return r.h.Float32Matrix(name)
}

// Int32Matrix returns a named 2-D integer dataset as rows of int32, the shape
// the neighbors dataset takes. ann-benchmarks pads short rows with -1, so a
// signed type is kept rather than the uint32 the dataset loader uses.
func (r *ResultHDF5) Int32Matrix(name string) ([][]int32, error) {
	ds, err := r.h.dataset(name)
	if err != nil {
		return nil, err
	}
	if len(ds.shape) != 2 {
		return nil, fmt.Errorf("hdf5: %q is not 2-D", name)
	}
	rows, cols := ds.shape[0], ds.shape[1]
	out := make([][]int32, rows)
	for rr := 0; rr < rows; rr++ {
		row := make([]int32, cols)
		for c := 0; c < cols; c++ {
			row[c] = int32(ds.elemFloat(rr*cols + c))
		}
		out[rr] = row
	}
	return out, nil
}

// LoadHDF5 reads an ann-benchmarks container into a Data plus its published
// neighbor and distance matrices. The root `distance` attribute selects the
// metric (angular maps to cosine). train is the base, test the queries. The
// caller turns neighbors and distances into a ground-truth set. See doc 04
// sections 2 and 3.3.
func LoadHDF5(name, path string) (*Data, [][]uint32, [][]float32, error) {
	h, err := openHDF5(path)
	if err != nil {
		return nil, nil, nil, err
	}
	base, brows, dim, err := h.Float32Matrix("train")
	if err != nil {
		return nil, nil, nil, fmt.Errorf("train: %w", err)
	}
	query, qrows, qdim, err := h.Float32Matrix("test")
	if err != nil {
		return nil, nil, nil, fmt.Errorf("test: %w", err)
	}
	if qdim != dim {
		return nil, nil, nil, fmt.Errorf("%s: query dim %d != base dim %d", name, qdim, dim)
	}
	metric := "l2"
	if dstr, ok := h.Attr("distance"); ok {
		switch dstr {
		case "angular":
			metric = "cosine"
		case "euclidean":
			metric = "l2"
		case "jaccard":
			metric = "jaccard"
		default:
			metric = dstr
		}
	}
	d := &Data{
		Name: name, Metric: metric, Dim: dim,
		Base: base, Query: query, Count: brows, Queries: qrows,
	}
	if metric == "cosine" {
		normalizeRows(d.Base, dim)
		normalizeRows(d.Query, dim)
	}
	d.Checksum = checksum(d)
	neighbors, _ := h.Int32Matrix("neighbors")
	var dists [][]float32
	if dm, dr, dc, err := h.Float32Matrix("distances"); err == nil {
		dists = make([][]float32, dr)
		for r := 0; r < dr; r++ {
			dists[r] = dm[r*dc : (r+1)*dc]
		}
	}
	return d, neighbors, dists, nil
}
