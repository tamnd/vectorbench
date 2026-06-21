// Package groundtruth computes the exact top-k neighbors for a query set by
// brute force. It sits above every engine: it runs at most once per (dataset,
// metric, k) and feeds every adapter the same neighbor lists, so recall is
// comparable across engines and no engine ever computes its own denominator. See
// bench spec doc 04 section 4 and doc 02.
package groundtruth

import (
	"runtime"
	"sort"
	"sync"
)

// Truth holds the exact top-k neighbor ids for each query, row-aligned with the
// query set. It is the recall denominator for every engine on this dataset.
type Truth struct {
	K         int
	Neighbors [][]uint32
}

// Compute returns the exact top-k neighbors of every query under the given
// metric, computed by full-scan brute force across all cores. base and query are
// flat row-major float32 of width dim. metric is "l2", "cosine"/"angular", or
// "ip". For cosine and ip the ranking is by descending similarity; for l2 by
// ascending distance.
func Compute(base, query []float32, dim, k int, metric string) *Truth {
	nb := len(base) / dim
	nq := len(query) / dim
	if k > nb {
		k = nb
	}
	out := make([][]uint32, nq)
	dist := distanceFn(metric)
	smaller := metric == "l2" // l2 ranks ascending; similarities descending

	var wg sync.WaitGroup
	workers := runtime.NumCPU()
	chunk := (nq + workers - 1) / workers
	for w := 0; w < workers; w++ {
		lo := w * chunk
		hi := lo + chunk
		if lo >= nq {
			break
		}
		if hi > nq {
			hi = nq
		}
		wg.Add(1)
		go func(lo, hi int) {
			defer wg.Done()
			h := make(topk, 0, k+1)
			for qi := lo; qi < hi; qi++ {
				q := query[qi*dim : (qi+1)*dim]
				h = h[:0]
				for bi := 0; bi < nb; bi++ {
					d := dist(q, base[bi*dim:(bi+1)*dim])
					h.consider(uint32(bi), d, k, smaller)
				}
				out[qi] = h.sorted(smaller)
			}
		}(lo, hi)
	}
	wg.Wait()
	return &Truth{K: k, Neighbors: out}
}

// Equal reports whether two truth sets agree on the top-k ids for every query,
// ignoring ties past position k. It is how the harness checks a brute-force run
// against a dataset's shipped ground truth.
func (t *Truth) Equal(o *Truth) bool {
	if len(t.Neighbors) != len(o.Neighbors) {
		return false
	}
	for i := range t.Neighbors {
		a, b := t.Neighbors[i], o.Neighbors[i]
		n := t.K
		if len(a) < n {
			n = len(a)
		}
		if len(b) < n {
			n = len(b)
		}
		sa := append([]uint32(nil), a[:n]...)
		sb := append([]uint32(nil), b[:n]...)
		sort.Slice(sa, func(i, j int) bool { return sa[i] < sa[j] })
		sort.Slice(sb, func(i, j int) bool { return sb[i] < sb[j] })
		for j := range sa {
			if sa[j] != sb[j] {
				return false
			}
		}
	}
	return true
}

type entry struct {
	id uint32
	d  float32
}

type topk []entry

// consider keeps the running best-k. smaller selects l2 ordering.
func (h *topk) consider(id uint32, d float32, k int, smaller bool) {
	s := *h
	if len(s) < k {
		s = append(s, entry{id, d})
		*h = s
		return
	}
	// find current worst
	worst := 0
	for i := 1; i < len(s); i++ {
		if smaller {
			if s[i].d > s[worst].d {
				worst = i
			}
		} else if s[i].d < s[worst].d {
			worst = i
		}
	}
	if (smaller && d < s[worst].d) || (!smaller && d > s[worst].d) {
		s[worst] = entry{id, d}
	}
}

func (h topk) sorted(smaller bool) []uint32 {
	s := append([]entry(nil), h...)
	sort.Slice(s, func(i, j int) bool {
		if smaller {
			return s[i].d < s[j].d
		}
		return s[i].d > s[j].d
	})
	out := make([]uint32, len(s))
	for i := range s {
		out[i] = s[i].id
	}
	return out
}

func distanceFn(metric string) func(a, b []float32) float32 {
	switch metric {
	case "cosine", "angular", "ip", "inner", "dot":
		return dot // vectors normalized upstream for cosine; ip uses raw
	default:
		return l2sq
	}
}

func l2sq(a, b []float32) float32 {
	var s float32
	for i := range a {
		d := a[i] - b[i]
		s += d * d
	}
	return s
}

func dot(a, b []float32) float32 {
	var s float32
	for i := range a {
		s += a[i] * b[i]
	}
	return s
}
