package groundtruth

import (
	"bufio"
	"encoding/binary"
	"fmt"
	"io"
	"math"
	"os"
)

// The suite writes every ground-truth artifact in the big-ann layout regardless
// of the source dataset's on-disk format, so there is exactly one ground-truth
// reader. The layout is: uint32 num_queries, uint32 K, then the id matrix as
// num_queries rows of K uint32, then the distance matrix as num_queries rows of K
// float32, all little-endian. See bench spec doc 04 section 3.2.

// WriteBigANN serializes a truth set in the big-ann ground-truth layout. Every
// query must carry exactly K neighbors and K distances.
func WriteBigANN(w io.Writer, t *Truth) error {
	bw := bufio.NewWriterSize(w, 1<<20)
	nq := len(t.Neighbors)
	k := t.K
	var hdr [8]byte
	binary.LittleEndian.PutUint32(hdr[0:4], uint32(nq))
	binary.LittleEndian.PutUint32(hdr[4:8], uint32(k))
	if _, err := bw.Write(hdr[:]); err != nil {
		return err
	}
	var cell [4]byte
	for qi := 0; qi < nq; qi++ {
		row := t.Neighbors[qi]
		if len(row) != k {
			return fmt.Errorf("groundtruth: query %d has %d ids, want K=%d", qi, len(row), k)
		}
		for _, id := range row {
			binary.LittleEndian.PutUint32(cell[:], id)
			if _, err := bw.Write(cell[:]); err != nil {
				return err
			}
		}
	}
	for qi := 0; qi < nq; qi++ {
		row := t.Distances[qi]
		if len(row) != k {
			return fmt.Errorf("groundtruth: query %d has %d distances, want K=%d", qi, len(row), k)
		}
		for _, d := range row {
			binary.LittleEndian.PutUint32(cell[:], math.Float32bits(d))
			if _, err := bw.Write(cell[:]); err != nil {
				return err
			}
		}
	}
	return bw.Flush()
}

// ReadBigANN parses a big-ann ground-truth artifact. The returned truth carries
// the stored K; call AtK to reslice it to a smaller report k with a correct
// boundary-tie accept set.
func ReadBigANN(r io.Reader) (*Truth, error) {
	br := bufio.NewReaderSize(r, 1<<20)
	var hdr [8]byte
	if _, err := io.ReadFull(br, hdr[:]); err != nil {
		return nil, fmt.Errorf("groundtruth: header: %w", err)
	}
	nq := int(binary.LittleEndian.Uint32(hdr[0:4]))
	k := int(binary.LittleEndian.Uint32(hdr[4:8]))
	if nq < 0 || k <= 0 || k > 1<<20 {
		return nil, fmt.Errorf("groundtruth: implausible num_queries=%d K=%d", nq, k)
	}
	ids := make([][]uint32, nq)
	idbuf := make([]byte, k*4)
	for qi := 0; qi < nq; qi++ {
		if _, err := io.ReadFull(br, idbuf); err != nil {
			return nil, fmt.Errorf("groundtruth: id row %d: %w", qi, err)
		}
		row := make([]uint32, k)
		for j := 0; j < k; j++ {
			row[j] = binary.LittleEndian.Uint32(idbuf[j*4:])
		}
		ids[qi] = row
	}
	dists := make([][]float32, nq)
	for qi := 0; qi < nq; qi++ {
		if _, err := io.ReadFull(br, idbuf); err != nil {
			return nil, fmt.Errorf("groundtruth: distance row %d: %w", qi, err)
		}
		row := make([]float32, k)
		for j := 0; j < k; j++ {
			row[j] = math.Float32frombits(binary.LittleEndian.Uint32(idbuf[j*4:]))
		}
		dists[qi] = row
	}
	return &Truth{K: k, Neighbors: ids, Distances: dists}, nil
}

// WriteFile writes a truth artifact to path in the big-ann layout.
func WriteFile(path string, t *Truth) error {
	f, err := os.Create(path)
	if err != nil {
		return err
	}
	if err := WriteBigANN(f, t); err != nil {
		f.Close()
		return err
	}
	return f.Close()
}

// ReadFile reads a truth artifact from path.
func ReadFile(path string) (*Truth, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	defer f.Close()
	return ReadBigANN(f)
}

// AtK reslices a stored top-K truth down to a smaller report k. Neighbors keep
// the first k stored ids (the stored order already carries the dataset's
// deterministic tie-break); Accept gathers any stored ids past position k whose
// distance ties the k-th neighbor's distance, so an engine that returns an
// equally good point still gets credit. A reslice to the full stored K leaves
// Accept empty. See doc 04 section 5.1.
func (t *Truth) AtK(k int) *Truth {
	if k >= t.K {
		return t
	}
	nq := len(t.Neighbors)
	ids := make([][]uint32, nq)
	dists := make([][]float32, nq)
	accept := make([][]uint32, nq)
	for qi := 0; qi < nq; qi++ {
		src := t.Neighbors[qi]
		sd := t.Distances[qi]
		ids[qi] = append([]uint32(nil), src[:k]...)
		dists[qi] = append([]float32(nil), sd[:k]...)
		if len(sd) == 0 {
			continue
		}
		dk := sd[k-1]
		eps := tieEps(dk)
		for j := k; j < len(src); j++ {
			if absf(sd[j]-dk) <= eps {
				accept[qi] = append(accept[qi], src[j])
			}
		}
	}
	return &Truth{K: k, Neighbors: ids, Distances: dists, Accept: accept}
}
