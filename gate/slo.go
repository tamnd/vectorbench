package gate

import (
	"fmt"
	"sort"
	"strings"

	"github.com/tamnd/vectorbench/result"
)

// SLO carries the thresholds the vec SLO gate asserts against a curve. vec's
// published claim is recall@10 >= 0.95 while p50 < 1ms and p99 < 5ms at some QPS
// on 1M x 768, so the defaults encode exactly that (doc 10 section 3.1). The
// thresholds are read at the operating point, the lowest-effort point that clears
// the recall floor, which is the highest-QPS point that still meets accuracy (doc
// 10 section 3.2). This is the regression gate's hard recall rule plus the
// published p50/p99 thresholds, applied to vec because vec published an SLO, not
// because vec is special (doc 10 section 11.3).
type SLO struct {
	EngineID    string
	DatasetID   string
	WorkloadID  string
	K           int
	RecallFloor float64 // 0.95 for the vec claim
	P50MaxMS    float64 // 1.0
	P99MaxMS    float64 // 5.0
	QPSFloor    float64 // 10000
}

// DefaultSLO is vec's published SLO: recall@10 >= 0.95, p50 < 1ms, p99 < 5ms, and
// QPS > 10000 at the recall floor on the 1M x 768 workload.
func DefaultSLO() SLO {
	return SLO{
		EngineID:    "vec",
		DatasetID:   "gist-960-euclidean",
		WorkloadID:  "static-ann",
		K:           10,
		RecallFloor: 0.95,
		P50MaxMS:    1.0,
		P99MaxMS:    5.0,
		QPSFloor:    10000,
	}
}

// Assertion is one of the four SLO assertions and whether it held. The four are
// read off the curve at the operating point, so a failure reads as "p99 was 5.4ms
// at the recall-0.95 point" rather than a bare boolean (doc 10 section 3.2).
type Assertion struct {
	Name     string  `json:"name"`
	Held     bool    `json:"held"`
	Observed float64 `json:"observed"` // the value read off the curve, e.g. the p99 in ms
	Limit    float64 `json:"limit"`    // the threshold it was checked against
	Detail   string  `json:"detail"`
}

// SLOVerdict is the vec SLO gate's decision: an overall Pass plus the four named
// assertions and the operating point they were read at. ReferenceMachine records
// whether the run was on the pinned reference machine or a hosted proxy: on the
// reference machine the timing assertions are binding, on a proxy they are
// advisory and only the recall assertion is hard (doc 10 sections 3.3, 11.2).
type SLOVerdict struct {
	EngineID         string `json:"engine_id"`
	DatasetID        string `json:"dataset_id"`
	WorkloadID       string `json:"workload_id"`
	ReferenceMachine bool   `json:"reference_machine"`
	Pass             bool   `json:"pass"`
	// OperatingRecall and the operating-point readings are the recall, QPS, p50,
	// and p99 at the lowest-effort point that cleared the recall floor. They are 0
	// when no point cleared the floor (assertion 1 failed), in which case the
	// timing assertions have nothing to read.
	OperatingRecall float64     `json:"operating_recall"`
	OperatingQPS    float64     `json:"operating_qps"`
	OperatingP50MS  float64     `json:"operating_p50_ms"`
	OperatingP99MS  float64     `json:"operating_p99_ms"`
	Assertions      []Assertion `json:"assertions"`
}

// SLOGate reads the four SLO assertions off curve at the operating point and
// returns the verdict. It finds the operating point (the lowest-effort frontier
// point that clears slo.RecallFloor, which is the highest-QPS point that still
// meets accuracy), then reads QPS, p50, and p99 there. The four assertions are:
// a point reaches the recall floor at all; at the operating point QPS clears the
// floor; p50 clears its max; p99 clears its max (doc 10 section 3.2).
//
// When the run is on a hosted proxy (refMachine false) the three timing
// assertions are advisory: they are still named and their observed values
// reported, but they do not fail the gate, because a hosted timing number is
// noise (doc 10 sections 3.3, 11.2). The recall assertion stays hard on every
// machine, since recall is machine-independent. On the reference machine all four
// are binding. The gate carries refMachine so a reader can tell which it was.
func SLOGate(curve result.ParetoCurve, slo SLO, refMachine bool) SLOVerdict {
	v := SLOVerdict{
		EngineID:         curve.EngineID,
		DatasetID:        curve.DatasetID,
		WorkloadID:       curve.WorkloadID,
		ReferenceMachine: refMachine,
		Pass:             true,
	}
	if v.EngineID == "" {
		v.EngineID = slo.EngineID
	}

	op, found := operatingPoint(curve, slo.RecallFloor)

	// Assertion 1: a point on the sweep reaches the recall floor at all. This is
	// the hard recall rule and it is binding on every machine.
	reach := Assertion{
		Name:   "recall_floor_reached",
		Held:   found,
		Limit:  slo.RecallFloor,
		Detail: fmt.Sprintf("a point with recall@%d >= %.3g exists", slo.K, slo.RecallFloor),
	}
	if found {
		reach.Observed = op.RecallAtK
	} else {
		reach.Detail = fmt.Sprintf("no point on the sweep reaches recall@%d >= %.3g", slo.K, slo.RecallFloor)
		v.Pass = false
	}
	v.Assertions = append(v.Assertions, reach)

	if !found {
		// Without an operating point the timing assertions have nothing to read.
		// Record them as not held with no observed value so the verdict still names
		// all four, then return.
		v.Assertions = append(v.Assertions,
			pendingAssertion("qps_over_floor", slo.QPSFloor),
			pendingAssertion("p50_under_max", slo.P50MaxMS),
			pendingAssertion("p99_under_max", slo.P99MaxMS),
		)
		return v
	}

	v.OperatingRecall = op.RecallAtK
	v.OperatingQPS = op.QPS
	v.OperatingP50MS = op.P50MS
	v.OperatingP99MS = op.P99MS

	// Assertion 2: QPS clears the floor at the operating point.
	qps := Assertion{
		Name:     "qps_over_floor",
		Held:     op.QPS > slo.QPSFloor,
		Observed: op.QPS,
		Limit:    slo.QPSFloor,
		Detail:   fmt.Sprintf("QPS %.0f at the recall-%.3g point, floor %.0f", op.QPS, op.RecallAtK, slo.QPSFloor),
	}
	v.Assertions = append(v.Assertions, qps)

	// Assertion 3: p50 clears its max at the operating point.
	p50 := Assertion{
		Name:     "p50_under_max",
		Held:     op.P50MS < slo.P50MaxMS,
		Observed: op.P50MS,
		Limit:    slo.P50MaxMS,
		Detail:   fmt.Sprintf("p50 %.3gms at the recall-%.3g point, max %.3gms", op.P50MS, op.RecallAtK, slo.P50MaxMS),
	}
	v.Assertions = append(v.Assertions, p50)

	// Assertion 4: p99 clears its max at the operating point.
	p99 := Assertion{
		Name:     "p99_under_max",
		Held:     op.P99MS < slo.P99MaxMS,
		Observed: op.P99MS,
		Limit:    slo.P99MaxMS,
		Detail:   fmt.Sprintf("p99 %.3gms at the recall-%.3g point, max %.3gms", op.P99MS, op.RecallAtK, slo.P99MaxMS),
	}
	v.Assertions = append(v.Assertions, p99)

	// On the reference machine all four are binding. On a proxy the three timing
	// assertions are advisory, so a timing miss does not fail the gate; recall
	// already failed the gate above if it missed.
	if refMachine {
		for _, a := range []Assertion{qps, p50, p99} {
			if !a.Held {
				v.Pass = false
			}
		}
	}
	return v
}

// operatingPoint returns the operating point on curve: the lowest-effort frontier
// point that clears floor, which is the highest-QPS point that still meets the
// recall floor (doc 10 section 3.2). Frontier points are sorted by recall
// ascending, so the first point at or above the floor is the cheapest setting that
// is accurate enough, exactly the point the gate reads at. It returns false when
// no frontier point clears the floor.
func operatingPoint(curve result.ParetoCurve, floor float64) (result.CurvePoint, bool) {
	var front []result.CurvePoint
	for _, p := range curve.Points {
		if p.OnFrontier {
			front = append(front, p)
		}
	}
	if len(front) == 0 {
		return result.CurvePoint{}, false
	}
	// Sort by recall ascending so the first point clearing the floor is the
	// lowest-effort (highest-QPS) one that is accurate enough.
	sort.SliceStable(front, func(i, j int) bool {
		if front[i].RecallAtK != front[j].RecallAtK {
			return front[i].RecallAtK < front[j].RecallAtK
		}
		// Tie on recall: prefer the higher-QPS point.
		return front[i].QPS > front[j].QPS
	})
	for _, p := range front {
		if p.RecallAtK >= floor {
			return p, true
		}
	}
	return result.CurvePoint{}, false
}

// pendingAssertion names a timing assertion that could not be read because no
// operating point was found, so the verdict still lists all four assertions.
func pendingAssertion(name string, limit float64) Assertion {
	return Assertion{
		Name:   name,
		Held:   false,
		Limit:  limit,
		Detail: "not read: no point cleared the recall floor",
	}
}

// String renders the SLO verdict as a short plain-text summary, one line per
// assertion.
func (v SLOVerdict) String() string {
	var b strings.Builder
	head := "PASS"
	if !v.Pass {
		head = "FAIL"
	}
	machine := "hosted proxy (timing advisory)"
	if v.ReferenceMachine {
		machine = "reference machine (timing binding)"
	}
	fmt.Fprintf(&b, "%s SLO gate: %s on %s/%s, %s\n", head, v.EngineID, v.DatasetID, v.WorkloadID, machine)
	for _, a := range v.Assertions {
		mark := "ok"
		if !a.Held {
			mark = "MISS"
		}
		fmt.Fprintf(&b, "  %s: %s (%s)\n", a.Name, mark, a.Detail)
	}
	return b.String()
}

// Markdown renders the SLO verdict as a Markdown block for a PR comment.
func (v SLOVerdict) Markdown() string {
	var b strings.Builder
	head := "passed"
	if !v.Pass {
		head = "failed"
	}
	machine := "hosted proxy (timing advisory)"
	if v.ReferenceMachine {
		machine = "reference machine (timing binding)"
	}
	fmt.Fprintf(&b, "### SLO gate %s: %s on %s / %s\n\n", head, v.EngineID, v.DatasetID, v.WorkloadID)
	fmt.Fprintf(&b, "Ran on %s.\n\n", machine)
	b.WriteString("| assertion | observed | limit | result |\n")
	b.WriteString("| --- | --- | --- | --- |\n")
	for _, a := range v.Assertions {
		mark := "ok"
		if !a.Held {
			mark = "miss"
		}
		fmt.Fprintf(&b, "| %s | %.3g | %.3g | %s |\n", a.Name, a.Observed, a.Limit, mark)
	}
	return b.String()
}
