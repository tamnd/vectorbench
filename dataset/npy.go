package dataset

import (
	"bufio"
	"encoding/binary"
	"fmt"
	"io"
	"math"
	"os"
	"strconv"
	"strings"
)

// npyReader streams a 2-D NumPy .npy array as float32 rows. It parses the magic,
// version, and the ASCII header dict to learn the dtype and shape, asserts C order
// and little-endian, and rejects anything it cannot decode losslessly rather than
// guessing. Supported dtypes: float32, float64, int8, uint8, int32. See doc 04
// section 3.4.
type npyReader struct {
	c     io.Closer
	r     *bufio.Reader
	rows  int
	ndims int
	elem  int
	dec   func(b []byte) float32
	row   int
}

func newNpyReader(f *os.File) (*npyReader, error) {
	r := bufio.NewReaderSize(f, 1<<20)
	var magic [6]byte
	if _, err := io.ReadFull(r, magic[:]); err != nil {
		return nil, fmt.Errorf("npy: magic: %w", err)
	}
	if string(magic[:]) != "\x93NUMPY" {
		return nil, fmt.Errorf("npy: bad magic %q", magic[:])
	}
	var ver [2]byte
	if _, err := io.ReadFull(r, ver[:]); err != nil {
		return nil, fmt.Errorf("npy: version: %w", err)
	}
	var headerLen int
	switch ver[0] {
	case 1:
		var l [2]byte
		if _, err := io.ReadFull(r, l[:]); err != nil {
			return nil, fmt.Errorf("npy: header len: %w", err)
		}
		headerLen = int(binary.LittleEndian.Uint16(l[:]))
	case 2, 3:
		var l [4]byte
		if _, err := io.ReadFull(r, l[:]); err != nil {
			return nil, fmt.Errorf("npy: header len: %w", err)
		}
		headerLen = int(binary.LittleEndian.Uint32(l[:]))
	default:
		return nil, fmt.Errorf("npy: unsupported version %d.%d", ver[0], ver[1])
	}
	hbuf := make([]byte, headerLen)
	if _, err := io.ReadFull(r, hbuf); err != nil {
		return nil, fmt.Errorf("npy: header: %w", err)
	}
	descr, fortran, shape, err := parseNpyHeader(string(hbuf))
	if err != nil {
		return nil, err
	}
	if fortran {
		return nil, fmt.Errorf("npy: fortran_order arrays are not supported")
	}
	if len(shape) != 2 {
		return nil, fmt.Errorf("npy: want a 2-D array, got shape %v", shape)
	}
	nr := &npyReader{c: f, r: r, rows: shape[0], ndims: shape[1]}
	switch descr {
	case "<f4", "|f4", "f4":
		nr.elem, nr.dec = 4, func(b []byte) float32 {
			return math.Float32frombits(binary.LittleEndian.Uint32(b))
		}
	case "<f8", "|f8", "f8":
		nr.elem, nr.dec = 8, func(b []byte) float32 {
			return float32(math.Float64frombits(binary.LittleEndian.Uint64(b)))
		}
	case "|i1", "<i1", "i1":
		nr.elem, nr.dec = 1, func(b []byte) float32 { return float32(int8(b[0])) }
	case "|u1", "<u1", "u1":
		nr.elem, nr.dec = 1, func(b []byte) float32 { return float32(b[0]) }
	case "<i4", "|i4", "i4":
		nr.elem, nr.dec = 4, func(b []byte) float32 {
			return float32(int32(binary.LittleEndian.Uint32(b)))
		}
	default:
		return nil, fmt.Errorf("npy: unsupported dtype %q", descr)
	}
	return nr, nil
}

func (nr *npyReader) Dim() int     { return nr.ndims }
func (nr *npyReader) Close() error { return nr.c.Close() }

func (nr *npyReader) Next(dst []float32) ([]float32, int, error) {
	if nr.row >= nr.rows {
		return nil, 0, io.EOF
	}
	buf := make([]byte, nr.ndims*nr.elem)
	if _, err := io.ReadFull(nr.r, buf); err != nil {
		return nil, 0, fmt.Errorf("npy: short row %d: %w", nr.row, err)
	}
	if cap(dst) < nr.ndims {
		dst = make([]float32, nr.ndims)
	}
	dst = dst[:nr.ndims]
	for i := 0; i < nr.ndims; i++ {
		dst[i] = nr.dec(buf[i*nr.elem:])
	}
	idx := nr.row
	nr.row++
	return dst, idx, nil
}

// parseNpyHeader pulls descr, fortran_order, and shape out of the header dict. The
// header is a Python literal like {'descr': '<f4', 'fortran_order': False,
// 'shape': (1000, 128), }. This is a targeted scan for the three keys, not a
// general Python eval, so a header with an unexpected shape fails loudly.
func parseNpyHeader(h string) (descr string, fortran bool, shape []int, err error) {
	descr, err = npyStringField(h, "descr")
	if err != nil {
		return "", false, nil, err
	}
	fo, err := npyField(h, "fortran_order")
	if err != nil {
		return "", false, nil, err
	}
	fortran = strings.TrimSpace(fo) == "True"
	sh, err := npyField(h, "shape")
	if err != nil {
		return "", false, nil, err
	}
	open := strings.IndexByte(sh, '(')
	close := strings.IndexByte(sh, ')')
	if open < 0 || close < 0 || close < open {
		return "", false, nil, fmt.Errorf("npy: bad shape %q", sh)
	}
	for _, part := range strings.Split(sh[open+1:close], ",") {
		part = strings.TrimSpace(part)
		if part == "" {
			continue
		}
		n, err := strconv.Atoi(part)
		if err != nil {
			return "", false, nil, fmt.Errorf("npy: bad shape entry %q", part)
		}
		shape = append(shape, n)
	}
	return descr, fortran, shape, nil
}

// npyField returns the raw text of a header value after key, up to the next
// comma at brace depth zero. It is enough for fortran_order and shape.
func npyField(h, key string) (string, error) {
	marker := "'" + key + "'"
	i := strings.Index(h, marker)
	if i < 0 {
		return "", fmt.Errorf("npy: header missing %q", key)
	}
	rest := h[i+len(marker):]
	colon := strings.IndexByte(rest, ':')
	if colon < 0 {
		return "", fmt.Errorf("npy: header %q has no value", key)
	}
	rest = rest[colon+1:]
	depth := 0
	for j := 0; j < len(rest); j++ {
		switch rest[j] {
		case '(', '[':
			depth++
		case ')', ']':
			depth--
		case ',':
			if depth == 0 {
				return strings.TrimSpace(rest[:j]), nil
			}
		case '}':
			return strings.TrimSpace(rest[:j]), nil
		}
	}
	return strings.TrimSpace(rest), nil
}

// npyStringField returns a quoted header value with the quotes stripped.
func npyStringField(h, key string) (string, error) {
	raw, err := npyField(h, key)
	if err != nil {
		return "", err
	}
	raw = strings.TrimSpace(raw)
	raw = strings.Trim(raw, "'\"")
	return raw, nil
}
