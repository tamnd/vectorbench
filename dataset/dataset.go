// Package dataset loads the standard ANN datasets and the synthetic generators
// into a common in-memory shape the harness indexes and queries. It reads the
// TEXMEX fvecs/ivecs family and big-ann fbin family, generates labeled synthetic
// sets for offline runs, and caches downloads in a content-addressed store. See
// bench spec doc 04.
package dataset

import (
	"crypto/sha256"
	"encoding/hex"
	"fmt"
	"math"
	"math/rand"
)

// Data is a dataset resident in memory: a base set to index, a query set to
// search with, and the metric they are compared under. Vectors are row-major
// float32. The base and query slices hold Count*Dim and Queries*Dim elements.
type Data struct {
	Name    string
	Metric  string // "l2", "cosine", "angular", "ip"
	Dim     int
	Base    []float32
	Query   []float32
	Count   int
	Queries int
	// Checksum is a content hash over the base and query bytes, used to key the
	// ground-truth cache and to stamp provenance. Synthetic sets hash their seed
	// and shape so a regenerated set matches.
	Checksum string
	// Synthetic marks a generated set so every result built from it is labeled
	// synthetic and never confused with a published dataset.
	Synthetic bool
}

// BaseAt returns the i-th base vector as a sub-slice of Base.
func (d *Data) BaseAt(i int) []float32 { return d.Base[i*d.Dim : (i+1)*d.Dim] }

// QueryAt returns the i-th query vector as a sub-slice of Query.
func (d *Data) QueryAt(i int) []float32 { return d.Query[i*d.Dim : (i+1)*d.Dim] }

// Queries2D returns the query set as a slice of row slices, the shape the
// workload feeds to an adapter.
func (d *Data) Queries2D() [][]float32 {
	out := make([][]float32, d.Queries)
	for i := range out {
		out[i] = d.QueryAt(i)
	}
	return out
}

// Synthetic builds a clustered synthetic dataset of count base vectors and
// queries query vectors in dim dimensions, seeded for reproducibility. Queries
// are drawn near cluster centers with added noise so the set has real near
// neighbors rather than uniform noise, which would make every recall trivial or
// impossible. The set is labeled synthetic.
func Synthetic(name string, count, queries, dim, clusters int, metric string, seed int64) *Data {
	rng := rand.New(rand.NewSource(seed))
	centers := make([][]float32, clusters)
	for c := range centers {
		centers[c] = make([]float32, dim)
		for j := 0; j < dim; j++ {
			centers[c][j] = float32(rng.NormFloat64())
		}
	}
	base := make([]float32, count*dim)
	for i := 0; i < count; i++ {
		c := centers[rng.Intn(clusters)]
		row := base[i*dim : (i+1)*dim]
		for j := 0; j < dim; j++ {
			row[j] = c[j] + float32(rng.NormFloat64())*0.35
		}
	}
	q := make([]float32, queries*dim)
	for i := 0; i < queries; i++ {
		c := centers[rng.Intn(clusters)]
		row := q[i*dim : (i+1)*dim]
		for j := 0; j < dim; j++ {
			row[j] = c[j] + float32(rng.NormFloat64())*0.35
		}
	}
	d := &Data{
		Name: name, Metric: metric, Dim: dim,
		Base: base, Query: q, Count: count, Queries: queries,
		Synthetic: true,
	}
	if metric == "cosine" || metric == "angular" {
		normalizeRows(d.Base, dim)
		normalizeRows(d.Query, dim)
	}
	d.Checksum = checksum(d)
	return d
}

func normalizeRows(v []float32, dim int) {
	for i := 0; i < len(v); i += dim {
		var s float64
		for j := 0; j < dim; j++ {
			s += float64(v[i+j]) * float64(v[i+j])
		}
		n := float32(math.Sqrt(s))
		if n == 0 {
			continue
		}
		for j := 0; j < dim; j++ {
			v[i+j] /= n
		}
	}
}

func checksum(d *Data) string {
	h := sha256.New()
	var buf [8]byte
	put := func(n int) {
		for i := 0; i < 8; i++ {
			buf[i] = byte(n >> (8 * i))
		}
		h.Write(buf[:])
	}
	put(d.Dim)
	put(d.Count)
	put(d.Queries)
	h.Write(float32Bytes(d.Base))
	h.Write(float32Bytes(d.Query))
	return hex.EncodeToString(h.Sum(nil))[:16]
}

func float32Bytes(v []float32) []byte {
	b := make([]byte, len(v)*4)
	for i, f := range v {
		bits := math.Float32bits(f)
		b[i*4] = byte(bits)
		b[i*4+1] = byte(bits >> 8)
		b[i*4+2] = byte(bits >> 16)
		b[i*4+3] = byte(bits >> 24)
	}
	return b
}

// Validate checks the shape invariants the rest of the harness relies on.
func (d *Data) Validate() error {
	if d.Dim <= 0 {
		return fmt.Errorf("dataset %s: dim %d", d.Name, d.Dim)
	}
	if len(d.Base) != d.Count*d.Dim {
		return fmt.Errorf("dataset %s: base has %d floats, want %d", d.Name, len(d.Base), d.Count*d.Dim)
	}
	if len(d.Query) != d.Queries*d.Dim {
		return fmt.Errorf("dataset %s: query has %d floats, want %d", d.Name, len(d.Query), d.Queries*d.Dim)
	}
	return nil
}
