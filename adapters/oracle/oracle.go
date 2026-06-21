// Package oracle is the reference brute-force adapter. Its recall is exactly 1.0
// by construction, so the harness checks its own recall computation against it:
// if the oracle ever reports recall below 1.0, the harness has a bug. It is the
// first adapter the SPI was written against, with no engine to special-case, and
// it stays in the tree forever as the conformance anchor. See bench spec doc 03.
package oracle

import (
	"context"
	"sort"

	"github.com/tamnd/vectorbench/adapter"
)

func init() {
	adapter.Register("oracle", func() adapter.Engine { return &engine{} })
}

type engine struct{}

func (e *engine) Name() string { return "oracle" }

func (e *engine) Capabilities() adapter.Capabilities {
	return adapter.Capabilities{
		Methods: []adapter.Method{adapter.Flat},
		Metrics: []adapter.Metric{adapter.L2, adapter.Cosine, adapter.InnerProduct},
		Bridge:  "in-process-go",
	}
}

func (e *engine) Build(ctx context.Context, spec adapter.BuildSpec) (adapter.Index, error) {
	n := spec.Vectors.Len()
	dim := spec.Dim
	data := make([]float32, n*dim)
	for i := 0; i < n; i++ {
		copy(data[i*dim:(i+1)*dim], spec.Vectors.At(i))
	}
	return &index{data: data, dim: dim, n: n, metric: spec.Metric}, nil
}

type index struct {
	data   []float32
	dim    int
	n      int
	metric adapter.Metric
}

func (ix *index) Search(ctx context.Context, q []float32, k int, _ adapter.EffortKnob) ([]adapter.ID, error) {
	if k > ix.n {
		k = ix.n
	}
	type pair struct {
		id uint32
		d  float32
	}
	scored := make([]pair, ix.n)
	smaller := ix.metric == adapter.L2
	for i := 0; i < ix.n; i++ {
		scored[i] = pair{uint32(i), ix.distance(q, ix.data[i*ix.dim:(i+1)*ix.dim])}
	}
	sort.Slice(scored, func(a, b int) bool {
		if smaller {
			return scored[a].d < scored[b].d
		}
		return scored[a].d > scored[b].d
	})
	out := make([]adapter.ID, k)
	for i := 0; i < k; i++ {
		out[i] = scored[i].id
	}
	return out, nil
}

func (ix *index) BatchSearch(ctx context.Context, queries [][]float32, k int, e adapter.EffortKnob) ([][]adapter.ID, error) {
	out := make([][]adapter.ID, len(queries))
	for i, q := range queries {
		r, err := ix.Search(ctx, q, k, e)
		if err != nil {
			return nil, err
		}
		out[i] = r
	}
	return out, nil
}

func (ix *index) Size() (int, int64) { return ix.n, int64(len(ix.data) * 4) }
func (ix *index) Close() error       { return nil }

func (ix *index) distance(a, b []float32) float32 {
	if ix.metric == adapter.L2 {
		var s float32
		for i := range a {
			d := a[i] - b[i]
			s += d * d
		}
		return s
	}
	var s float32
	for i := range a {
		s += a[i] * b[i]
	}
	return s
}
