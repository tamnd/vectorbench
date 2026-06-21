// Package oracle is the reference brute-force adapter. Its recall is exactly 1.0
// by construction, so the harness checks its own recall computation against it:
// if the oracle ever reports recall below 1.0, the harness has a bug. It is the
// first adapter the SPI was written against, with no engine to special-case, and
// it stays in the tree forever as the conformance anchor. See bench spec doc 03.
package oracle

import (
	"context"
	"sort"

	"github.com/tamnd/vectorbench/adapters"
	"github.com/tamnd/vectorbench/spi"
)

func init() {
	adapters.Register("oracle", func(cfg adapters.Config) (spi.Engine, error) {
		return &engine{}, nil
	})
}

type engine struct{}

func (e *engine) Name() string { return "oracle" }

func (e *engine) Capabilities() spi.Capabilities {
	return spi.Capabilities{
		Methods: []spi.Method{spi.MethodFlat},
		Metrics: []spi.Metric{spi.MetricL2, spi.MetricCosine, spi.MetricInnerProduct},
		Bridge:  spi.BridgeInProcess,
	}
}

// Flat is exact, so the effort grid is one degenerate point and there are no
// build knobs.
func (e *engine) BuildGrid(spi.Method) spi.BuildGrid  { return spi.BuildGrid{Default: spi.Params{}} }
func (e *engine) EffortGrid(spi.Method) spi.EffortGrid { return spi.EffortGrid{Points: []spi.Params{{}}} }

func (e *engine) Build(ctx context.Context, spec spi.BuildSpec) (spi.Index, error) {
	data, _, err := spi.Drain(spec.Vectors)
	if err != nil {
		return nil, err
	}
	return &index{data: data, dim: spec.Dim, n: len(data) / spec.Dim, metric: spec.Metric}, nil
}

type index struct {
	data   []float32
	dim    int
	n      int
	metric spi.Metric
}

func (ix *index) Search(ctx context.Context, q []float32, k int, _ spi.EffortKnob) ([]spi.ID, error) {
	if k > ix.n {
		k = ix.n
	}
	type pair struct {
		id spi.ID
		d  float32
	}
	scored := make([]pair, ix.n)
	smaller := ix.metric == spi.MetricL2
	for i := 0; i < ix.n; i++ {
		scored[i] = pair{spi.ID(i), ix.distance(q, ix.data[i*ix.dim:(i+1)*ix.dim])}
	}
	sort.Slice(scored, func(a, b int) bool {
		if smaller {
			return scored[a].d < scored[b].d
		}
		return scored[a].d > scored[b].d
	})
	out := make([]spi.ID, k)
	for i := 0; i < k; i++ {
		out[i] = scored[i].id
	}
	return out, nil
}

func (ix *index) BatchSearch(ctx context.Context, queries [][]float32, k int, e spi.EffortKnob) ([][]spi.ID, error) {
	out := make([][]spi.ID, len(queries))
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
	if ix.metric == spi.MetricL2 {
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
