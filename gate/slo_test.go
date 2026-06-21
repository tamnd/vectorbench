package gate

import (
	"strings"
	"testing"

	"github.com/tamnd/vectorbench/result"
)

// sloCurve builds vec's sweep from the worked example in doc 10 section 3.6, one
// frontier point per ef_search row. The caller passes the rows so a test can
// shift the curve and watch the operating point move.
func sloCurve(rows [][4]float64) result.ParetoCurve {
	pts := make([]result.CurvePoint, 0, len(rows))
	for i, r := range rows {
		pts = append(pts, result.CurvePoint{
			RecordID:   string(rune('a' + i)),
			RecallAtK:  r[0],
			QPS:        r[1],
			P50MS:      r[2],
			P99MS:      r[3],
			OnFrontier: true,
		})
	}
	return result.ParetoCurve{
		EngineID:   "vec",
		DatasetID:  "gist-960-euclidean",
		WorkloadID: "static-ann",
		K:          10,
		Points:     pts,
	}
}

// goodRows are the section 3.6 numbers: ef_search 64 clears recall 0.95 at QPS
// 15500, p50 0.8, p99 3.4, so all four assertions hold.
func goodRows() [][4]float64 {
	return [][4]float64{
		{0.86, 38000, 0.4, 1.9},
		{0.92, 26000, 0.6, 2.6},
		{0.96, 15500, 0.8, 3.4},
		{0.98, 9200, 1.2, 4.9},
		{0.99, 5100, 1.9, 7.8},
	}
}

func TestSLOGatePassesWhenRecallAndTimingClear(t *testing.T) {
	v := SLOGate(sloCurve(goodRows()), DefaultSLO(), true)
	if !v.Pass {
		t.Fatalf("expected SLO pass, got fail: %s", v.String())
	}
	if v.OperatingRecall != 0.96 {
		t.Errorf("operating recall: want 0.96 (the recall floor), got %g", v.OperatingRecall)
	}
	if v.OperatingQPS != 15500 {
		t.Errorf("operating QPS: want 15500, got %g", v.OperatingQPS)
	}
	for _, a := range v.Assertions {
		if !a.Held {
			t.Errorf("assertion %s did not hold: %s", a.Name, a.Detail)
		}
	}
}

func TestSLOGateNamesFailingP99(t *testing.T) {
	// Push p99 at the operating row over the 5ms max while recall and the rest
	// still clear, so only the p99 assertion misses.
	rows := goodRows()
	rows[2][3] = 5.4 // p99 at ef_search 64 now 5.4ms
	v := SLOGate(sloCurve(rows), DefaultSLO(), true)
	if v.Pass {
		t.Fatalf("expected SLO fail on p99 over max, got pass: %s", v.String())
	}
	a := assertionByName(t, v, "p99_under_max")
	if a.Held {
		t.Errorf("p99_under_max should have missed at 5.4ms")
	}
	if a.Observed != 5.4 {
		t.Errorf("p99 observed: want 5.4, got %g", a.Observed)
	}
	if !strings.Contains(a.Detail, "5.4") {
		t.Errorf("p99 detail should name the 5.4ms reading: %q", a.Detail)
	}
}

func TestSLOGateFailsWhenRecallFloorUnreached(t *testing.T) {
	// No row reaches 0.95, so assertion 1 fails and the timing assertions have
	// nothing to read.
	rows := [][4]float64{
		{0.86, 38000, 0.4, 1.9},
		{0.92, 26000, 0.6, 2.6},
		{0.94, 18000, 0.7, 3.0},
	}
	v := SLOGate(sloCurve(rows), DefaultSLO(), true)
	if v.Pass {
		t.Fatalf("expected fail when recall floor is never reached, got pass: %s", v.String())
	}
	a := assertionByName(t, v, "recall_floor_reached")
	if a.Held {
		t.Errorf("recall_floor_reached should have missed")
	}
	if len(v.Assertions) != 4 {
		t.Errorf("verdict should still name all four assertions, got %d", len(v.Assertions))
	}
}

func TestSLOGateProxyTimingAdvisory(t *testing.T) {
	// On a hosted proxy the timing assertions are advisory: a p99 over the max
	// does not fail the gate, but recall stays hard. Here recall still clears, so
	// the proxy gate passes despite the timing miss (doc 10 sections 3.3, 11.2).
	rows := goodRows()
	rows[2][3] = 5.4
	v := SLOGate(sloCurve(rows), DefaultSLO(), false)
	if !v.Pass {
		t.Fatalf("expected proxy pass with advisory timing, got fail: %s", v.String())
	}
	if v.ReferenceMachine {
		t.Errorf("proxy run should not be marked reference machine")
	}
	a := assertionByName(t, v, "p99_under_max")
	if a.Held {
		t.Errorf("p99_under_max should still report the miss even when advisory")
	}
}

func TestSLOGateProxyStillHardOnRecall(t *testing.T) {
	// Even on a proxy a recall miss fails, because recall is machine-independent.
	rows := [][4]float64{
		{0.86, 38000, 0.4, 1.9},
		{0.92, 26000, 0.6, 2.6},
		{0.94, 18000, 0.7, 3.0},
	}
	v := SLOGate(sloCurve(rows), DefaultSLO(), false)
	if v.Pass {
		t.Fatalf("expected proxy fail on recall miss, got pass: %s", v.String())
	}
}

func TestSLOVerdictMarkdownNamesAssertions(t *testing.T) {
	rows := goodRows()
	rows[2][3] = 5.4
	v := SLOGate(sloCurve(rows), DefaultSLO(), true)
	md := v.Markdown()
	if !strings.Contains(md, "p99_under_max") {
		t.Errorf("markdown missing the p99 assertion:\n%s", md)
	}
	if !strings.Contains(md, "failed") {
		t.Errorf("markdown missing failed heading:\n%s", md)
	}
}

func assertionByName(t *testing.T, v SLOVerdict, name string) Assertion {
	t.Helper()
	for _, a := range v.Assertions {
		if a.Name == name {
			return a
		}
	}
	t.Fatalf("no assertion named %q in verdict", name)
	return Assertion{}
}
