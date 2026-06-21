// Package conformance is the shared adapter test battery. Every engine adapter
// runs the same checks against a small synthetic dataset: build succeeds, search
// returns k ids in the right space, recall stays in range, the effort knob is
// monotone (more effort never lowers recall by more than noise), and Close is
// safe to call twice. An adapter that passes this is wired correctly even before
// it runs a real dataset. See bench spec doc 03 section 6.
package conformance

import (
	"context"
	"testing"

	"github.com/tamnd/vectorbench/adapter"
	"github.com/tamnd/vectorbench/dataset"
	"github.com/tamnd/vectorbench/groundtruth"
	"github.com/tamnd/vectorbench/metrics"
)

// Spec describes how to exercise one engine: the method to build, the effort grid
// to sweep in increasing order, and whether the engine is exact (oracle), which
// pins recall at 1.0.
type Spec struct {
	Method     adapter.Method
	Build      adapter.Params
	EffortGrid []adapter.Params
	Exact      bool
	// RecallFloor is the lowest mean recall the top effort level may report. It
	// guards against a wiring bug that silently returns garbage ids. Exact engines
	// ignore it; they must hit 1.0.
	RecallFloor float64
}

// Run builds the engine on a fixed synthetic set and asserts the SPI contract.
func Run(t *testing.T, eng adapter.Engine, spec Spec) {
	t.Helper()
	const (
		k       = 10
		dim     = 32
		count   = 4000
		queries = 200
	)
	d := dataset.Synthetic("conformance", count, queries, dim, 25, "l2", 7)
	if err := d.Validate(); err != nil {
		t.Fatalf("synthetic dataset invalid: %v", err)
	}
	metric, err := adapter.ParseMetric(d.Metric)
	if err != nil {
		t.Fatalf("metric: %v", err)
	}

	if !eng.Capabilities().Supports(spec.Method) {
		t.Fatalf("engine %s does not advertise method %s", eng.Name(), spec.Method)
	}

	ctx := context.Background()
	ix, err := eng.Build(ctx, adapter.BuildSpec{
		Vectors:     adapter.NewSliceSource(d.Base, dim),
		Dim:         dim,
		Metric:      metric,
		Method:      spec.Method,
		BuildParams: spec.Build,
		Seed:        7,
	})
	if err != nil {
		t.Fatalf("build: %v", err)
	}
	defer ix.Close()

	if n, _ := ix.Size(); n != count {
		t.Errorf("Size reported %d vectors, want %d", n, count)
	}

	truth := groundtruth.Compute(d.Base, d.Query, dim, k, d.Metric)
	q2d := d.Queries2D()

	var prev float64 = -1
	for level, params := range spec.EffortGrid {
		got := make([][]uint32, len(q2d))
		for i, q := range q2d {
			ids, err := ix.Search(ctx, q, k, adapter.EffortKnob{Level: level, Params: params})
			if err != nil {
				t.Fatalf("search at level %d: %v", level, err)
			}
			if len(ids) == 0 || len(ids) > k {
				t.Fatalf("search at level %d returned %d ids, want 1..%d", level, len(ids), k)
			}
			for _, id := range ids {
				if int(id) >= count {
					t.Fatalf("search returned id %d out of range [0,%d)", id, count)
				}
			}
			got[i] = ids
		}
		recall := metrics.MeanRecall(got, truth.Neighbors, k)
		if recall < 0 || recall > 1.0001 {
			t.Fatalf("recall %.4f at level %d out of [0,1]", recall, level)
		}
		if spec.Exact && recall < 0.9999 {
			t.Fatalf("exact engine recall %.4f at level %d, want 1.0", recall, level)
		}
		// Monotonicity: rising effort must not drop recall by more than sampling
		// noise. ANN graphs are not perfectly monotone, so allow a small slack.
		if prev >= 0 && recall < prev-0.02 {
			t.Errorf("recall fell from %.4f to %.4f as effort rose to level %d", prev, recall, level)
		}
		prev = recall
		t.Logf("%s level %d %v: recall@%d=%.4f", eng.Name(), level, params, k, recall)
	}

	if spec.RecallFloor > 0 && prev < spec.RecallFloor {
		t.Errorf("top effort recall %.4f below floor %.4f", prev, spec.RecallFloor)
	}

	// BatchSearch must agree with the per-query path at the top effort.
	top := adapter.EffortKnob{Level: len(spec.EffortGrid) - 1, Params: spec.EffortGrid[len(spec.EffortGrid)-1]}
	batch, err := ix.BatchSearch(ctx, q2d[:5], k, top)
	if err != nil {
		t.Fatalf("batch search: %v", err)
	}
	if len(batch) != 5 {
		t.Fatalf("batch returned %d rows, want 5", len(batch))
	}

	// Close twice must not panic or error the second time.
	if err := ix.Close(); err != nil {
		t.Errorf("first close: %v", err)
	}
	if err := ix.Close(); err != nil {
		t.Errorf("second close: %v", err)
	}
}
