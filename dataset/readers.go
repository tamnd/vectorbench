package dataset

import (
	"bufio"
	"encoding/binary"
	"fmt"
	"io"
	"math"
	"os"
	"path/filepath"
	"sort"
	"strings"
)

// RowReader yields dense vectors one row at a time as little-endian float32,
// whatever the on-disk component type was. Every dense format in the suite
// (TEXMEX fvecs/bvecs, big-ann fbin/u8bin/i8bin/ibin, npy) presents through this
// one interface so the rest of the code never branches on format. Next fills dst
// when dst has room and returns the row plus its zero-based index, and io.EOF
// cleanly at end of file. See bench spec doc 04 section 3.
type RowReader interface {
	Next(dst []float32) (row []float32, index int, err error)
	Dim() int
	Close() error
}

// OpenRowReader opens a dense vector file and picks the reader by suffix. A
// double suffix like .csr.gz is handled by the sparse path, not here; this is the
// dense entry point only.
func OpenRowReader(path string) (RowReader, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	suffix := strings.TrimPrefix(strings.ToLower(filepath.Ext(path)), ".")
	switch suffix {
	case "fvecs", "bvecs":
		return newTexmexReader(f, suffix)
	case "fbin", "u8bin", "i8bin", "ibin":
		rd, err := newBinReader(f, suffix)
		if err != nil {
			f.Close()
			return nil, err
		}
		return rd, nil
	case "npy":
		rd, err := newNpyReader(f)
		if err != nil {
			f.Close()
			return nil, err
		}
		return rd, nil
	default:
		f.Close()
		return nil, fmt.Errorf("dataset: no dense reader for %q", path)
	}
}

// texmexReader streams the TEXMEX per-row formats. fvecs components are float32,
// bvecs components are uint8; both prefix every row with the dimension as an
// int32, so the reader asserts a single dimension across the whole file and fails
// on a ragged or concatenated file rather than producing shifted rows. See doc 04
// section 3.1.
type texmexReader struct {
	c      io.Closer
	r      *bufio.Reader
	dim    int
	elem   int // bytes per component: 4 for fvecs, 1 for bvecs
	uint8s bool
	row    int
}

func newTexmexReader(f *os.File, suffix string) (*texmexReader, error) {
	tr := &texmexReader{c: f, r: bufio.NewReaderSize(f, 1<<20)}
	if suffix == "bvecs" {
		tr.elem, tr.uint8s = 1, true
	} else {
		tr.elem = 4
	}
	return tr, nil
}

func (tr *texmexReader) Dim() int     { return tr.dim }
func (tr *texmexReader) Close() error { return tr.c.Close() }

func (tr *texmexReader) Next(dst []float32) ([]float32, int, error) {
	var hdr [4]byte
	if _, err := io.ReadFull(tr.r, hdr[:]); err != nil {
		return nil, 0, err // io.EOF here is a clean end of file
	}
	d := int(int32(binary.LittleEndian.Uint32(hdr[:])))
	if d <= 0 || d > 1<<20 {
		return nil, 0, fmt.Errorf("texmex: implausible dim %d at row %d", d, tr.row)
	}
	if tr.dim == 0 {
		tr.dim = d
	} else if d != tr.dim {
		return nil, 0, fmt.Errorf("texmex: ragged dim %d at row %d, want %d", d, tr.row, tr.dim)
	}
	if cap(dst) < d {
		dst = make([]float32, d)
	}
	dst = dst[:d]
	buf := make([]byte, d*tr.elem)
	if _, err := io.ReadFull(tr.r, buf); err != nil {
		return nil, 0, fmt.Errorf("texmex: short row %d: %w", tr.row, err)
	}
	if tr.uint8s {
		for i := 0; i < d; i++ {
			dst[i] = float32(buf[i])
		}
	} else {
		for i := 0; i < d; i++ {
			dst[i] = math.Float32frombits(binary.LittleEndian.Uint32(buf[i*4:]))
		}
	}
	idx := tr.row
	tr.row++
	return dst, idx, nil
}

// binReader streams the big-ann formats. One 8-byte header (npts, ndims) up
// front, then rows back to back with no per-row prefix, so the reader knows the
// row count and dimension before reading any data. The component decode is chosen
// by the file suffix. See doc 04 section 3.2.
type binReader struct {
	c     io.Closer
	r     io.Reader
	npts  int
	ndims int
	elem  int
	dec   func(b []byte) float32
	row   int
}

func newBinReader(f *os.File, suffix string) (*binReader, error) {
	var hdr [8]byte
	r := bufio.NewReaderSize(f, 1<<20)
	if _, err := io.ReadFull(r, hdr[:]); err != nil {
		return nil, fmt.Errorf("bin: header: %w", err)
	}
	br := &binReader{
		c:     f,
		r:     r,
		npts:  int(binary.LittleEndian.Uint32(hdr[0:4])),
		ndims: int(binary.LittleEndian.Uint32(hdr[4:8])),
	}
	switch suffix {
	case "fbin":
		br.elem, br.dec = 4, func(b []byte) float32 {
			return math.Float32frombits(binary.LittleEndian.Uint32(b))
		}
	case "u8bin":
		br.elem, br.dec = 1, func(b []byte) float32 { return float32(b[0]) }
	case "i8bin":
		br.elem, br.dec = 1, func(b []byte) float32 { return float32(int8(b[0])) }
	case "ibin":
		br.elem, br.dec = 4, func(b []byte) float32 {
			return float32(int32(binary.LittleEndian.Uint32(b)))
		}
	default:
		return nil, fmt.Errorf("bin: unknown suffix %q", suffix)
	}
	if br.ndims <= 0 || br.ndims > 1<<20 {
		return nil, fmt.Errorf("bin: implausible ndims %d", br.ndims)
	}
	return br, nil
}

func (br *binReader) Dim() int     { return br.ndims }
func (br *binReader) Close() error { return br.c.Close() }

func (br *binReader) Next(dst []float32) ([]float32, int, error) {
	if br.row >= br.npts {
		return nil, 0, io.EOF
	}
	buf := make([]byte, br.ndims*br.elem)
	if _, err := io.ReadFull(br.r, buf); err != nil {
		return nil, 0, fmt.Errorf("bin: short row %d: %w", br.row, err)
	}
	if cap(dst) < br.ndims {
		dst = make([]float32, br.ndims)
	}
	dst = dst[:br.ndims]
	for i := 0; i < br.ndims; i++ {
		dst[i] = br.dec(buf[i*br.elem:])
	}
	idx := br.row
	br.row++
	return dst, idx, nil
}

// SparseRow is one row of a CSR matrix: the column indices that are present and
// their values, kept in lockstep and sorted by index. A jaccard row uses the
// indices and ignores values; a max-inner-product row uses both.
type SparseRow struct {
	Indices []int32
	Values  []float32
}

// SparseMatrix is a CSR matrix read whole. indptr has nrow+1 entries; row i
// spans indices[indptr[i]:indptr[i+1]]. See doc 04 section 3.5.
type SparseMatrix struct {
	NRow    int
	NCol    int
	NNZ     int
	Indptr  []int64
	Indices []int32
	Data    []float32
}

// Row returns row i as a SparseRow view over the backing arrays. The slices alias
// the matrix, so a caller that mutates them corrupts the matrix.
func (m *SparseMatrix) Row(i int) SparseRow {
	lo, hi := m.Indptr[i], m.Indptr[i+1]
	return SparseRow{Indices: m.Indices[lo:hi], Values: m.Data[lo:hi]}
}

// ReadCSR reads a .csr file: an int64 header of nrow, ncol, nnz, then the int64
// indptr of nrow+1 entries, then the int32 indices of nnz entries, then the
// float32 data of nnz entries, all little-endian. It validates the row pointers
// are non-decreasing, end at nnz, and that each row's column indices are sorted
// and in range, so a corrupt file fails here rather than scoring as garbage.
func ReadCSR(r io.Reader) (*SparseMatrix, error) {
	br := bufio.NewReaderSize(r, 1<<20)
	var head [24]byte
	if _, err := io.ReadFull(br, head[:]); err != nil {
		return nil, fmt.Errorf("csr: header: %w", err)
	}
	m := &SparseMatrix{
		NRow: int(int64(binary.LittleEndian.Uint64(head[0:8]))),
		NCol: int(int64(binary.LittleEndian.Uint64(head[8:16]))),
		NNZ:  int(int64(binary.LittleEndian.Uint64(head[16:24]))),
	}
	if m.NRow < 0 || m.NCol < 0 || m.NNZ < 0 {
		return nil, fmt.Errorf("csr: negative dims nrow=%d ncol=%d nnz=%d", m.NRow, m.NCol, m.NNZ)
	}

	m.Indptr = make([]int64, m.NRow+1)
	pbuf := make([]byte, (m.NRow+1)*8)
	if _, err := io.ReadFull(br, pbuf); err != nil {
		return nil, fmt.Errorf("csr: indptr: %w", err)
	}
	for i := range m.Indptr {
		m.Indptr[i] = int64(binary.LittleEndian.Uint64(pbuf[i*8:]))
	}
	if m.Indptr[0] != 0 || m.Indptr[m.NRow] != int64(m.NNZ) {
		return nil, fmt.Errorf("csr: indptr spans [%d,%d], want [0,%d]", m.Indptr[0], m.Indptr[m.NRow], m.NNZ)
	}
	for i := 1; i <= m.NRow; i++ {
		if m.Indptr[i] < m.Indptr[i-1] {
			return nil, fmt.Errorf("csr: indptr not monotone at row %d", i)
		}
	}

	m.Indices = make([]int32, m.NNZ)
	ibuf := make([]byte, m.NNZ*4)
	if _, err := io.ReadFull(br, ibuf); err != nil {
		return nil, fmt.Errorf("csr: indices: %w", err)
	}
	for i := range m.Indices {
		m.Indices[i] = int32(binary.LittleEndian.Uint32(ibuf[i*4:]))
	}

	m.Data = make([]float32, m.NNZ)
	dbuf := make([]byte, m.NNZ*4)
	if _, err := io.ReadFull(br, dbuf); err != nil {
		return nil, fmt.Errorf("csr: data: %w", err)
	}
	for i := range m.Data {
		m.Data[i] = math.Float32frombits(binary.LittleEndian.Uint32(dbuf[i*4:]))
	}

	for i := 0; i < m.NRow; i++ {
		row := m.Indices[m.Indptr[i]:m.Indptr[i+1]]
		if !sort.SliceIsSorted(row, func(a, b int) bool { return row[a] < row[b] }) {
			return nil, fmt.Errorf("csr: row %d column indices not sorted", i)
		}
		for _, c := range row {
			if c < 0 || int(c) >= m.NCol {
				return nil, fmt.Errorf("csr: row %d column %d out of range [0,%d)", i, c, m.NCol)
			}
		}
	}
	return m, nil
}

// SparseDot is the max-inner-product score between two CSR rows whose indices are
// sorted ascending. It walks both index lists in lockstep, which is why the reader
// insists the columns are sorted. See doc 04 section 3.5.
func SparseDot(a, b SparseRow) float32 {
	var sum float32
	i, j := 0, 0
	for i < len(a.Indices) && j < len(b.Indices) {
		switch {
		case a.Indices[i] < b.Indices[j]:
			i++
		case a.Indices[i] > b.Indices[j]:
			j++
		default:
			sum += a.Values[i] * b.Values[j]
			i++
			j++
		}
	}
	return sum
}

// SparseJaccard is the Jaccard similarity of two 0/1 rows given as sorted index
// lists: intersection over union. Values are ignored; presence is the signal.
func SparseJaccard(a, b SparseRow) float32 {
	inter := 0
	i, j := 0, 0
	for i < len(a.Indices) && j < len(b.Indices) {
		switch {
		case a.Indices[i] < b.Indices[j]:
			i++
		case a.Indices[i] > b.Indices[j]:
			j++
		default:
			inter++
			i++
			j++
		}
	}
	union := len(a.Indices) + len(b.Indices) - inter
	if union == 0 {
		return 0
	}
	return float32(inter) / float32(union)
}

// LoadDense reads a whole dense file into a flat row-major slice, applying limit
// rows (0 means all). It is the bulk path the in-memory datasets use; the
// streaming RowReader is for the larger-than-RAM and ground-truth sweeps.
func LoadDense(path string, limit int) ([]float32, int, error) {
	rd, err := OpenRowReader(path)
	if err != nil {
		return nil, 0, err
	}
	defer rd.Close()
	var out []float32
	dim := 0
	scratch := make([]float32, 0, 1024)
	for {
		row, _, err := rd.Next(scratch)
		if err == io.EOF {
			break
		}
		if err != nil {
			return nil, 0, err
		}
		if dim == 0 {
			dim = len(row)
		}
		out = append(out, row...)
		if limit > 0 && len(out)/dim >= limit {
			break
		}
	}
	return out, dim, nil
}
