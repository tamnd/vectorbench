package dataset

import (
	"bufio"
	"encoding/binary"
	"fmt"
	"io"
	"math"
	"os"
)

// ReadFvecs reads the TEXMEX fvecs format: each row is a little-endian int32
// dimension d followed by d little-endian float32 values. limit caps the number
// of rows read (0 means all). It returns the flat row-major slice and the
// dimension. See bench spec doc 04 section 3.
func ReadFvecs(path string, limit int) ([]float32, int, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, 0, err
	}
	defer f.Close()
	r := bufio.NewReaderSize(f, 1<<20)
	var out []float32
	dim := 0
	var hdr [4]byte
	rows := 0
	for {
		if _, err := io.ReadFull(r, hdr[:]); err == io.EOF {
			break
		} else if err != nil {
			return nil, 0, err
		}
		d := int(binary.LittleEndian.Uint32(hdr[:]))
		if dim == 0 {
			dim = d
		} else if d != dim {
			return nil, 0, fmt.Errorf("fvecs %s: row %d dim %d, want %d", path, rows, d, dim)
		}
		buf := make([]byte, d*4)
		if _, err := io.ReadFull(r, buf); err != nil {
			return nil, 0, err
		}
		for j := 0; j < d; j++ {
			bits := binary.LittleEndian.Uint32(buf[j*4:])
			out = append(out, float32frombits(bits))
		}
		rows++
		if limit > 0 && rows >= limit {
			break
		}
	}
	return out, dim, nil
}

// ReadIvecs reads the TEXMEX ivecs format, the int32 sibling of fvecs, used for
// ground-truth neighbor lists. It returns one row of neighbor ids per query.
func ReadIvecs(path string, limit int) ([][]uint32, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	defer f.Close()
	r := bufio.NewReaderSize(f, 1<<20)
	var out [][]uint32
	var hdr [4]byte
	for {
		if _, err := io.ReadFull(r, hdr[:]); err == io.EOF {
			break
		} else if err != nil {
			return nil, err
		}
		d := int(binary.LittleEndian.Uint32(hdr[:]))
		buf := make([]byte, d*4)
		if _, err := io.ReadFull(r, buf); err != nil {
			return nil, err
		}
		row := make([]uint32, d)
		for j := 0; j < d; j++ {
			row[j] = binary.LittleEndian.Uint32(buf[j*4:])
		}
		out = append(out, row)
		if limit > 0 && len(out) >= limit {
			break
		}
	}
	return out, nil
}

// ReadFbin reads the big-ann-benchmarks fbin format: a uint32 row count and a
// uint32 dimension header, then row*dim little-endian float32 values. limit caps
// rows. See bench spec doc 04 section 3.
func ReadFbin(path string, limit int) ([]float32, int, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, 0, err
	}
	defer f.Close()
	r := bufio.NewReaderSize(f, 1<<20)
	var hdr [8]byte
	if _, err := io.ReadFull(r, hdr[:]); err != nil {
		return nil, 0, err
	}
	n := int(binary.LittleEndian.Uint32(hdr[0:]))
	dim := int(binary.LittleEndian.Uint32(hdr[4:]))
	if limit > 0 && limit < n {
		n = limit
	}
	out := make([]float32, n*dim)
	buf := make([]byte, dim*4)
	for i := 0; i < n; i++ {
		if _, err := io.ReadFull(r, buf); err != nil {
			return nil, 0, err
		}
		for j := 0; j < dim; j++ {
			out[i*dim+j] = float32frombits(binary.LittleEndian.Uint32(buf[j*4:]))
		}
	}
	return out, dim, nil
}

// LoadFvecsSet assembles a Data from a TEXMEX dataset directory laid out as
// base.fvecs, query.fvecs, and an optional groundtruth.ivecs. baseLimit caps the
// base rows for a CI-sized subset. The returned ground truth is nil when no
// groundtruth file is present; the harness then computes it by brute force.
func LoadFvecsSet(name, metric, baseFile, queryFile string, baseLimit int) (*Data, error) {
	base, dim, err := ReadFvecs(baseFile, baseLimit)
	if err != nil {
		return nil, fmt.Errorf("base: %w", err)
	}
	query, qdim, err := ReadFvecs(queryFile, 0)
	if err != nil {
		return nil, fmt.Errorf("query: %w", err)
	}
	if qdim != dim {
		return nil, fmt.Errorf("%s: query dim %d != base dim %d", name, qdim, dim)
	}
	d := &Data{
		Name: name, Metric: metric, Dim: dim,
		Base: base, Query: query,
		Count: len(base) / dim, Queries: len(query) / dim,
	}
	if metric == "cosine" || metric == "angular" {
		normalizeRows(d.Base, dim)
		normalizeRows(d.Query, dim)
	}
	d.Checksum = checksum(d)
	return d, nil
}

func float32frombits(b uint32) float32 { return math.Float32frombits(b) }
