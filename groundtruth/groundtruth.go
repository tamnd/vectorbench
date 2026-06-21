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

// Truth holds the exact top-k neighbors for each query, row-aligned with the
// query set. It is the recall denominator for every engine on this dataset.
//
// Neighbors is the deterministic top-k: ties at the boundary distance are broken
// by ascending base id, so two runs produce byte-identical lists. Distances is
// the metric-native score of each neighbor (squared L2 for l2, the raw similarity
// for ip and cosine). Accept holds any extra ids whose distance equals the k-th
// neighbor's distance but which did not win the ascending-id tie-break, so recall
// can credit an engine that returns an equally good but differently chosen point.
// See bench spec doc 04 sections 4.4 and 5.1.
type Truth struct {
	K         int
	Neighbors [][]uint32
	Distances [][]float32
	Accept    [][]uint32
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
	ids := make([][]uint32, nq)
	dists := make([][]float32, nq)
	accept := make([][]uint32, nq)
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
				// h holds the k best by distance but not deterministically tie-broken.
				// Find the boundary distance, then re-derive a stable top-k plus the
				// boundary-tie accept set with a second scan over the base.
				dk := h.boundary(smaller)
				nbrs, nd, acc := finalize(q, base, dim, k, dist, smaller, dk)
				ids[qi], dists[qi], accept[qi] = nbrs, nd, acc
			}
		}(lo, hi)
	}
	wg.Wait()
	return &Truth{K: k, Neighbors: ids, Distances: dists, Accept: accept}
}

// finalize turns the boundary distance dk into a deterministic top-k. It scans
// the base once: every id strictly better than dk is an inside neighbor, every id
// equal to dk within eps is a boundary tie. Inside neighbors sort by (distance,
// id); the smallest-id boundary ties fill the remaining slots; the rest become
// the accept set. This makes the neighbor list reproducible and lets recall give
// boundary credit. See doc 04 section 4.4.
func finalize(q, base []float32, dim, k int, dist func(a, b []float32) float32, smaller bool, dk float32) ([]uint32, []float32, []uint32) {
	type ent struct {
		id uint32
		d  float32
	}
	eps := tieEps(dk)
	var inside, ties []ent
	nb := len(base) / dim
	for bi := 0; bi < nb; bi++ {
		d := dist(q, base[bi*dim:(bi+1)*dim])
		if absf(d-dk) <= eps {
			ties = append(ties, ent{uint32(bi), d})
			continue
		}
		better := d < dk
		if !smaller {
			better = d > dk
		}
		if better {
			inside = append(inside, ent{uint32(bi), d})
		}
	}
	sort.Slice(inside, func(i, j int) bool {
		if inside[i].d != inside[j].d {
			if smaller {
				return inside[i].d < inside[j].d
			}
			return inside[i].d > inside[j].d
		}
		return inside[i].id < inside[j].id
	})
	sort.Slice(ties, func(i, j int) bool { return ties[i].id < ties[j].id })

	nbrs := make([]uint32, 0, k)
	nd := make([]float32, 0, k)
	for _, e := range inside {
		if len(nbrs) == k {
			break
		}
		nbrs = append(nbrs, e.id)
		nd = append(nd, e.d)
	}
	var accept []uint32
	for _, e := range ties {
		if len(nbrs) < k {
			nbrs = append(nbrs, e.id)
			nd = append(nd, e.d)
		} else {
			accept = append(accept, e.id)
		}
	}
	return nbrs, nd, accept
}

// tieEps is the slack for calling two distances equal: exact for integers,
// 1e-6 relative for floats, per doc 04 section 4.4.
func tieEps(d float32) float32 {
	scale := absf(d)
	if scale < 1 {
		scale = 1
	}
	return 1e-6 * scale
}

func absf(x float32) float32 {
	if x < 0 {
		return -x
	}
	return x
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

// RecallAt scores one query's returned ids against the truth. A returned id
// counts if it is one of the top-k neighbors or a boundary tie in the accept set.
// The denominator is always k, so returning fewer than k ids lowers recall. The
// count is capped at k so boundary credit can never push recall above 1.0. See
// doc 04 section 5.1.
func (t *Truth) RecallAt(got []uint32, qi, k int) float64 {
	if k <= 0 {
		return 0
	}
	want := make(map[uint32]struct{}, 2*k)
	for _, id := range t.Neighbors[qi] {
		want[id] = struct{}{}
	}
	if qi < len(t.Accept) {
		for _, id := range t.Accept[qi] {
			want[id] = struct{}{}
		}
	}
	hits := 0
	seen := make(map[uint32]struct{}, len(got))
	for _, id := range got {
		if _, dup := seen[id]; dup {
			continue
		}
		seen[id] = struct{}{}
		if _, ok := want[id]; ok {
			hits++
		}
	}
	if hits > k {
		hits = k
	}
	return float64(hits) / float64(k)
}

// MeanRecall averages RecallAt over every query. got is row-aligned with the
// query set; a nil row scores zero.
func (t *Truth) MeanRecall(got [][]uint32, k int) float64 {
	if len(got) == 0 {
		return 0
	}
	var sum float64
	for qi := range got {
		sum += t.RecallAt(got[qi], qi, k)
	}
	return sum / float64(len(got))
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

// boundary returns the worst distance currently held: the k-th neighbor's
// distance, which is the tie boundary for recall credit.
func (h topk) boundary(smaller bool) float32 {
	if len(h) == 0 {
		return 0
	}
	worst := h[0].d
	for _, e := range h[1:] {
		if (smaller && e.d > worst) || (!smaller && e.d < worst) {
			worst = e.d
		}
	}
	return worst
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
