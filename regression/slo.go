package regression

import (
	"math"
	"sort"

	"github.com/tamnd/vectorbench/result"
)

// SLOKey selects the slice of history the SLO time series is built from: one
// engine on one dataset and workload, projected onto one recall floor. The
// vec SLO names QPS at recall@10 >= 0.95 on the 1M x 768 dataset, so the zero
// value plus DefaultSLOKey lines up with the README claim. See bench spec doc 08
// section 8.3.
type SLOKey struct {
	EngineID    string
	DatasetID   string
	WorkloadID  string
	K           int
	RecallFloor float64
}

// DefaultSLOKey is the vec SLO target: QPS at recall@10 >= 0.95 on the static-ann
// workload over the 1M x 768 dataset.
func DefaultSLOKey() SLOKey {
	return SLOKey{
		EngineID:    "vec",
		DatasetID:   "gist-960-euclidean",
		WorkloadID:  "static-ann",
		K:           10,
		RecallFloor: 0.95,
	}
}

// SLOPoint is one run projected onto the SLO thresholds. It carries the
// provenance that orders the series (vectorbench_sha and engine_version), a
// sortable timestamp, the three SLO numbers at the recall floor, and the floor
// itself so a plot can draw the reference line without a second lookup.
type SLOPoint struct {
	RunID          string  `json:"run_id"`
	VectorbenchSHA string  `json:"vectorbench_sha"`
	EngineVersion  string  `json:"engine_version"`
	OrderUnixNanos int64   `json:"order_unix_nanos"` // FinishedAt, the sortable run order
	QPSAtFloor     float64 `json:"qps_at_floor"`
	P50MS          float64 `json:"p50_ms"`
	P99MS          float64 `json:"p99_ms"`
	RecallFloor    float64 `json:"recall_floor"`
	Reachable      bool    `json:"reachable"` // false if the run could not reach the floor
}

// SLOSeries projects each run that matches key onto the SLO thresholds and
// returns the points in run order. Run order is RunResult.FinishedAt, which is
// real run data; the series never calls time.Now. This is a projection over the
// history store, not a separate storage format: the same summaries the diff reads
// are folded down to the three SLO numbers at the recall floor.
//
// engineVersionOf supplies the engine version per run, since RunResult has no
// run-level engine version field. Passing nil leaves the EngineVersion empty.
func SLOSeries(runs []*result.RunResult, key SLOKey, engineVersionOf func(*result.RunResult) string) []SLOPoint {
	floor := key.RecallFloor
	if floor == 0 {
		floor = 0.95
	}
	var pts []SLOPoint
	for _, r := range runs {
		c := matchCurve(r, key)
		if c == nil {
			continue
		}
		qps := qpsAtRecall(*c, floor)
		p50 := p50AtRecall(*c, floor)
		p99 := p99AtRecall(*c, floor)
		ev := ""
		if engineVersionOf != nil {
			ev = engineVersionOf(r)
		}
		pts = append(pts, SLOPoint{
			RunID:          r.RunID,
			VectorbenchSHA: r.VectorbenchSHA,
			EngineVersion:  ev,
			OrderUnixNanos: r.FinishedAt.UnixNano(),
			QPSAtFloor:     zeroNaN(qps),
			P50MS:          zeroNaN(p50),
			P99MS:          zeroNaN(p99),
			RecallFloor:    floor,
			Reachable:      !math.IsNaN(qps),
		})
	}
	sort.SliceStable(pts, func(i, j int) bool {
		return pts[i].OrderUnixNanos < pts[j].OrderUnixNanos
	})
	return pts
}

// matchCurve returns the curve in r for the SLO engine, dataset, workload, and k,
// or nil when the run does not cover it. A k of 0 in the key matches any k, so a
// caller that only cares about the engine and dataset can leave it unset.
func matchCurve(r *result.RunResult, key SLOKey) *result.ParetoCurve {
	for i := range r.Curves {
		c := &r.Curves[i]
		if c.EngineID != key.EngineID || c.DatasetID != key.DatasetID || c.WorkloadID != key.WorkloadID {
			continue
		}
		if key.K != 0 && c.K != key.K {
			continue
		}
		return c
	}
	return nil
}

// p50AtRecall reads the p50 latency the frontier shows at target recall by linear
// interpolation, the same rule p99AtRecall uses for the tail.
func p50AtRecall(c result.ParetoCurve, target float64) float64 {
	type fp struct{ recall, p50 float64 }
	var front []fp
	for _, p := range c.Points {
		if p.OnFrontier {
			front = append(front, fp{p.RecallAtK, p.P50MS})
		}
	}
	if len(front) == 0 {
		return math.NaN()
	}
	sort.Slice(front, func(i, j int) bool { return front[i].recall < front[j].recall })
	if target < front[0].recall {
		return front[0].p50
	}
	if target > front[len(front)-1].recall {
		return math.NaN()
	}
	for i := 1; i < len(front); i++ {
		lo, hi := front[i-1], front[i]
		if target >= lo.recall && target <= hi.recall {
			if hi.recall == lo.recall {
				return math.Min(lo.p50, hi.p50)
			}
			frac := (target - lo.recall) / (hi.recall - lo.recall)
			return lo.p50 + frac*(hi.p50-lo.p50)
		}
	}
	return front[len(front)-1].p50
}
