package result

import (
	"math"
	"testing"
)

// rec builds a minimal record for curve tests: one effort point on a shared build.
func rec(recall, qps float64, ef int, flags ...Flag) MeasurementRecord {
	return MeasurementRecord{
		RunID:       "run-1",
		BuildID:     "build-1",
		EngineID:    "vec",
		WorkloadID:  "static-ann",
		K:           10,
		ClientCount: 1,
		BuildParams: map[string]any{"M": 16},
		EffortKnob:  map[string]any{"ef_search": ef},
		RecallAtK:   recall,
		QPS:         qps,
		Flags:       flags,
	}
}

func TestBuildCurvesMarksFrontier(t *testing.T) {
	recs := []MeasurementRecord{
		rec(0.80, 10000, 16),
		rec(0.90, 6000, 64),
		rec(0.85, 4000, 48), // dominated by the 0.90/6000 point on both axes
		rec(0.95, 3000, 256),
	}
	curves := BuildCurves(recs)
	if len(curves) != 1 {
		t.Fatalf("expected one curve, got %d", len(curves))
	}
	c := curves[0]
	// Points are sorted by recall ascending.
	for i := 1; i < len(c.Points); i++ {
		if c.Points[i-1].RecallAtK > c.Points[i].RecallAtK {
			t.Errorf("points not sorted by recall ascending")
		}
	}
	byEffort := map[int]CurvePoint{}
	for _, p := range c.Points {
		byEffort[p.Effort["ef_search"].(int)] = p
	}
	if byEffort[48].OnFrontier {
		t.Error("the dominated point (ef 48) should not be on the frontier")
	}
	for _, ef := range []int{16, 64, 256} {
		if !byEffort[ef].OnFrontier {
			t.Errorf("point ef %d should be on the frontier", ef)
		}
	}
}

func TestDisqualifiedPointOffFrontier(t *testing.T) {
	dq := NewFlag("oom_killed", "killed")
	recs := []MeasurementRecord{
		rec(0.80, 10000, 16),
		rec(0.99, 99999, 512, dq), // would dominate everything, but disqualified
	}
	curves := BuildCurves(recs)
	for _, p := range curves[0].Points {
		if p.Effort["ef_search"].(int) == 512 && p.OnFrontier {
			t.Error("a disqualified point must never sit on the frontier")
		}
	}
}

func TestFailureRecordsDropFromCurves(t *testing.T) {
	r := rec(0.9, 5000, 64)
	r.Failure = &FailureRecord{Phase: "query", Kind: "timeout"}
	curves := BuildCurves([]MeasurementRecord{r})
	if len(curves) != 0 {
		t.Errorf("a record with a failure should not produce a curve point, got %d curves", len(curves))
	}
}

func TestCompareInterpolatesOnRecallGrid(t *testing.T) {
	curves := BuildCurves([]MeasurementRecord{
		rec(0.90, 10000, 16),
		rec(0.98, 1000, 256),
	})
	cmp := Compare(curves, []float64{0.94, 0.999}, "vec")
	row := cmp.QPSAtRecall["vec"]
	// 0.94 is halfway between 0.90 and 0.98 in recall; log-QPS halfway between
	// 10000 and 1000 is sqrt(10000*1000) ~ 3162.
	want := math.Sqrt(10000 * 1000)
	if math.Abs(row[0]-want)/want > 0.02 {
		t.Errorf("interpolated QPS at recall 0.94 = %v, want ~%v", row[0], want)
	}
	// 0.999 is above the curve's max recall: the honest answer is NaN, not an
	// extrapolation.
	if !math.IsNaN(row[1]) {
		t.Errorf("QPS at unreachable recall should be NaN, got %v", row[1])
	}
}
