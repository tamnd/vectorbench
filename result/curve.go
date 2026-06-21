package result

import (
	"math"
	"sort"
)

// CurvePoint is one record reduced to its frontier coordinates, with a handle
// back to the full record for latency and provenance. The atomic unit of
// measurement is the recall-vs-QPS Pareto curve, not a single number, so the
// curve is a first-class object, not a chart artifact. See bench spec doc 08
// section 2.
type CurvePoint struct {
	RecordID   string         `json:"record_id"`
	Effort     map[string]any `json:"effort"`
	RecallAtK  float64        `json:"recall_at_k"`
	QPS        float64        `json:"qps"`
	P50MS      float64        `json:"p50_ms"`
	P99MS      float64        `json:"p99_ms"`
	P999MS     float64        `json:"p999_ms"`
	Dominated  bool           `json:"dominated"`
	OnFrontier bool           `json:"on_frontier"`
	Flags      []Flag         `json:"flags,omitempty"`
}

// ParetoCurve groups the points for one engine plus build on one dataset plus
// workload. Holding build params and client count fixed is deliberate: a curve
// answers one question, for this index built this way, queried with this many
// clients, how does turning the search knob trade recall for throughput. Points
// are stored ordered by recall ascending, the natural reading order of the
// recall-vs-QPS plot.
type ParetoCurve struct {
	SchemaVersion string         `json:"schema_version"`
	CurveID       string         `json:"curve_id"`
	RunID         string         `json:"run_id"`
	EngineID      string         `json:"engine_id"`
	EngineDisplay string         `json:"engine_display"`
	DatasetID     string         `json:"dataset_id"`
	WorkloadID    string         `json:"workload_id"`
	K             int            `json:"k"`
	ClientCount   int            `json:"client_count"`
	BuildParams   map[string]any `json:"build_params"`
	BuildID       string         `json:"build_id"`
	Points        []CurvePoint   `json:"points"`
	Flags         []Flag         `json:"flags,omitempty"`
}

// CurveComparison aligns several curves on the same axes for plotting and
// diffing. Two curves are made comparable by interpolating each onto a shared
// recall grid: for each grid recall the harness finds the QPS the engine's
// frontier achieves at exactly that recall by log-QPS interpolation between the
// two bracketing frontier points. This interpolation is the only place the
// harness invents a number, and it is never written back into a
// MeasurementRecord. See bench spec doc 08 section 2.4.
type CurveComparison struct {
	SchemaVersion string               `json:"schema_version"`
	DatasetID     string               `json:"dataset_id"`
	WorkloadID    string               `json:"workload_id"`
	K             int                  `json:"k"`
	Curves        []ParetoCurve        `json:"curves"`
	RecallGrid    []float64            `json:"recall_grid"`
	QPSAtRecall   map[string][]float64 `json:"qps_at_recall"`
	Baseline      string               `json:"baseline,omitempty"`
}

// BuildCurves groups a set of records into Pareto curves, one per (engine, build,
// dataset, workload, k, client_count) tuple, marks dominated points, and sorts
// each curve's points by recall ascending. Records carrying a disqualify flag are
// kept in the curve but excluded from the frontier computation, so the reader
// sees the engine was tried and why its number does not count without that point
// defining or moving the frontier.
func BuildCurves(recs []MeasurementRecord) []ParetoCurve {
	groups := map[string][]MeasurementRecord{}
	var order []string
	for _, r := range recs {
		if r.Failure != nil {
			continue // failures are recorded, never plotted as a curve point
		}
		key := CurveID(r.BuildID, r.K, r.ClientCount, r.WorkloadID)
		if _, ok := groups[key]; !ok {
			order = append(order, key)
		}
		groups[key] = append(groups[key], r)
	}
	var curves []ParetoCurve
	for _, key := range order {
		g := groups[key]
		r0 := g[0]
		pts := make([]CurvePoint, 0, len(g))
		for _, r := range g {
			pts = append(pts, CurvePoint{
				RecordID:  r.RecordID,
				Effort:    r.EffortKnob,
				RecallAtK: r.RecallAtK,
				QPS:       r.QPS,
				P50MS:     r.Latency.P50MS,
				P99MS:     r.Latency.P99MS,
				P999MS:    r.Latency.P999MS,
				Flags:     r.Flags,
			})
		}
		sortPointsByRecall(pts)
		markFrontier(pts)
		curves = append(curves, ParetoCurve{
			SchemaVersion: SchemaVersion,
			CurveID:       key,
			RunID:         r0.RunID,
			EngineID:      r0.EngineID,
			EngineDisplay: r0.EngineDisplay,
			DatasetID:     r0.DatasetID,
			WorkloadID:    r0.WorkloadID,
			K:             r0.K,
			ClientCount:   r0.ClientCount,
			BuildParams:   r0.BuildParams,
			BuildID:       r0.BuildID,
			Points:        pts,
		})
	}
	return curves
}

// sortPointsByRecall orders points by recall ascending, breaking a recall tie by
// QPS descending so the higher-QPS point at a given recall sorts first among
// equals, and breaking a full tie by record id so the order is deterministic.
func sortPointsByRecall(pts []CurvePoint) {
	sort.SliceStable(pts, func(i, j int) bool {
		if pts[i].RecallAtK != pts[j].RecallAtK {
			return pts[i].RecallAtK < pts[j].RecallAtK
		}
		if pts[i].QPS != pts[j].QPS {
			return pts[i].QPS > pts[j].QPS
		}
		return pts[i].RecordID < pts[j].RecordID
	})
}

// markFrontier sets Dominated and OnFrontier by true Pareto dominance, which is
// order-independent so two points at the same recall but different QPS resolve the
// same way regardless of how the slice happens to be sorted. A point is on the
// frontier iff no other eligible point dominates it: a point q dominates p when q
// has recall and QPS both at least p's and at least one strictly greater. Two
// points equal on both axes do not dominate each other, so the tie is broken by
// record id (the smallest stays on the frontier, the rest are dominated) to keep
// the result deterministic and to draw one line, not a stack of coincident dots.
// Points carrying a disqualify flag are skipped entirely: they stay in the slice,
// drawn struck through, but cannot define, move, or sit on the frontier.
func markFrontier(pts []CurvePoint) {
	for i := range pts {
		if Disqualifies(pts[i].Flags) {
			pts[i].OnFrontier = false
			pts[i].Dominated = false
			continue
		}
		dominated := false
		for j := range pts {
			if i == j || Disqualifies(pts[j].Flags) {
				continue
			}
			if dominates(pts[j], pts[i]) {
				dominated = true
				break
			}
			// Full tie on both axes: keep the smaller record id, dominate the rest.
			if pts[j].RecallAtK == pts[i].RecallAtK && pts[j].QPS == pts[i].QPS && pts[j].RecordID < pts[i].RecordID {
				dominated = true
				break
			}
		}
		pts[i].OnFrontier = !dominated
		pts[i].Dominated = dominated
	}
}

// dominates reports whether q strictly Pareto-dominates p: at least as good on
// both recall and QPS, and strictly better on at least one.
func dominates(q, p CurvePoint) bool {
	if q.RecallAtK < p.RecallAtK || q.QPS < p.QPS {
		return false
	}
	return q.RecallAtK > p.RecallAtK || q.QPS > p.QPS
}

// Compare aligns a set of curves over the same (dataset, workload, k) onto a
// shared recall grid, the diff substrate the regression gate and the compare
// command consume. baseline is the engine_id treated as the reference, or empty
// for none. The curves should already share a dataset, workload, and k; the first
// curve's values set those fields on the comparison.
func Compare(curves []ParetoCurve, recallGrid []float64, baseline string) CurveComparison {
	cmp := CurveComparison{
		SchemaVersion: SchemaVersion,
		Curves:        curves,
		RecallGrid:    recallGrid,
		QPSAtRecall:   map[string][]float64{},
		Baseline:      baseline,
	}
	if len(curves) > 0 {
		cmp.DatasetID = curves[0].DatasetID
		cmp.WorkloadID = curves[0].WorkloadID
		cmp.K = curves[0].K
	}
	for _, c := range curves {
		row := make([]float64, len(recallGrid))
		for i, target := range recallGrid {
			row[i] = qpsAtRecall(c, target)
		}
		cmp.QPSAtRecall[c.EngineID] = row
	}
	return cmp
}

// qpsAtRecall reads the QPS a curve's frontier achieves at exactly target recall
// by log-QPS interpolation between the two bracketing frontier points (QPS spans
// orders of magnitude, so the interpolation is linear in log space). If target is
// above the curve's maximum achieved recall, the result is NaN, the honest answer
// that the engine cannot reach that recall at all, never an extrapolation.
func qpsAtRecall(c ParetoCurve, target float64) float64 {
	type fp struct{ recall, qps float64 }
	var front []fp
	for _, p := range c.Points {
		if p.OnFrontier {
			front = append(front, fp{p.RecallAtK, p.QPS})
		}
	}
	if len(front) == 0 {
		return math.NaN()
	}
	sort.Slice(front, func(i, j int) bool { return front[i].recall < front[j].recall })
	if target < front[0].recall {
		// Below the lowest measured recall: the engine clears this recall with at
		// least the QPS of its lowest-recall frontier point.
		return front[0].qps
	}
	if target > front[len(front)-1].recall {
		return math.NaN()
	}
	for i := 1; i < len(front); i++ {
		lo, hi := front[i-1], front[i]
		if target >= lo.recall && target <= hi.recall {
			if hi.recall == lo.recall {
				return math.Max(lo.qps, hi.qps)
			}
			frac := (target - lo.recall) / (hi.recall - lo.recall)
			logLo, logHi := math.Log(lo.qps), math.Log(hi.qps)
			return math.Exp(logLo + frac*(logHi-logLo))
		}
	}
	return front[len(front)-1].qps
}
