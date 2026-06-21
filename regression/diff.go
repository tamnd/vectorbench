package regression

import (
	"math"
	"sort"

	"github.com/tamnd/vectorbench/result"
)

// RegressionDiff compares a candidate curve against a baseline curve at a set of
// recall thresholds. It is the substrate the CI gate decides on. A regression can
// hide in any of five families, so the diff carries all of them: an engine can
// keep its QPS while doubling its memory, or hold recall while its tail latency
// blows out. The QPS delta at a fixed recall is the headline, but the gate checks
// all five. See bench spec doc 08 section 8.2.
type RegressionDiff struct {
	DatasetID         string           `json:"dataset_id"`
	WorkloadID        string           `json:"workload_id"`
	EngineID          string           `json:"engine_id"`
	BaselineRef       string           `json:"baseline_ref"`  // run_id of the baseline
	CandidateRef      string           `json:"candidate_ref"` // run_id of the new run
	Thresholds        []ThresholdDelta `json:"thresholds"`
	BuildTimeDeltaPct float64          `json:"build_time_delta_pct"`
	IndexSizeDeltaPct float64          `json:"index_size_delta_pct"`
	PeakRSSDeltaPct   float64          `json:"peak_rss_delta_pct"`
}

// ThresholdDelta is the per-recall comparison of candidate against baseline.
// QPSDeltaPct is negative when the candidate is slower, P99DeltaPct is positive
// when the candidate's tail latency is worse, and RecallReachable is false when
// the candidate curve cannot reach this recall at all.
type ThresholdDelta struct {
	Recall          float64 `json:"recall"`
	BaselineQPS     float64 `json:"baseline_qps"`
	CandidateQPS    float64 `json:"candidate_qps"`
	QPSDeltaPct     float64 `json:"qps_delta_pct"` // negative = slower
	BaselineP99MS   float64 `json:"baseline_p99_ms"`
	CandidateP99MS  float64 `json:"candidate_p99_ms"`
	P99DeltaPct     float64 `json:"p99_delta_pct"`    // positive = worse
	RecallReachable bool    `json:"recall_reachable"` // false if candidate can't hit this recall
}

// Diff aligns the candidate and baseline curves on the shared recall grid and
// fills one ThresholdDelta per threshold. QPS is read off each frontier by log-QPS
// interpolation between the two bracketing points (the same interpolation the
// compare command uses, since QPS spans orders of magnitude). p99 is read off the
// frontier by linear interpolation in recall, which is fine for a latency value
// that does not span orders of magnitude. RecallReachable is false when the
// candidate cannot reach the threshold, which the interpolation reports as NaN.
//
// Diff fills only the per-threshold families. The build_time, index_size, and
// peak_rss deltas need the BuildResult and records behind each curve, so DiffRun
// fills those by pulling the matching build out of each RunResult.
func Diff(baseline, candidate result.ParetoCurve, thresholds []float64) RegressionDiff {
	d := RegressionDiff{
		DatasetID:    candidate.DatasetID,
		WorkloadID:   candidate.WorkloadID,
		EngineID:     candidate.EngineID,
		BaselineRef:  baseline.RunID,
		CandidateRef: candidate.RunID,
	}
	for _, target := range thresholds {
		bq := qpsAtRecall(baseline, target)
		cq := qpsAtRecall(candidate, target)
		bp := p99AtRecall(baseline, target)
		cp := p99AtRecall(candidate, target)
		td := ThresholdDelta{
			Recall:          target,
			BaselineQPS:     zeroNaN(bq),
			CandidateQPS:    zeroNaN(cq),
			QPSDeltaPct:     deltaPct(bq, cq),
			BaselineP99MS:   zeroNaN(bp),
			CandidateP99MS:  zeroNaN(cp),
			P99DeltaPct:     deltaPct(bp, cp),
			RecallReachable: !math.IsNaN(cq),
		}
		d.Thresholds = append(d.Thresholds, td)
	}
	return d
}

// DiffRun pulls the curve and build for engineID out of the baseline and
// candidate runs, fills the per-threshold QPS and p99 families with Diff, and
// fills the build_time, index_size, and peak_rss families from the matching
// BuildResult of each run. Peak RSS here is the build-phase peak, the only RSS a
// RunResult carries directly; the query-phase peak lives on the individual
// records behind RecordsRef, so a caller that wants the larger of the two folds
// it in after reading the records file.
func DiffRun(baseline, candidate *result.RunResult, engineID string, thresholds []float64) RegressionDiff {
	bc := curveFor(baseline, engineID)
	cc := curveFor(candidate, engineID)
	d := Diff(deref(bc), deref(cc), thresholds)
	d.BaselineRef = baseline.RunID
	d.CandidateRef = candidate.RunID
	if d.EngineID == "" {
		d.EngineID = engineID
	}
	bb := buildFor(baseline, engineID)
	cb := buildFor(candidate, engineID)
	if bb != nil && cb != nil {
		d.BuildTimeDeltaPct = deltaPct(bb.BuildTimeS, cb.BuildTimeS)
		d.IndexSizeDeltaPct = deltaPct(float64(bb.IndexSizeBytes), float64(cb.IndexSizeBytes))
		d.PeakRSSDeltaPct = deltaPct(float64(bb.BuildPeakRSSBytes), float64(cb.BuildPeakRSSBytes))
	}
	return d
}

// curveFor returns the curve for engineID in r, or nil if r has none.
func curveFor(r *result.RunResult, engineID string) *result.ParetoCurve {
	for i := range r.Curves {
		if r.Curves[i].EngineID == engineID {
			return &r.Curves[i]
		}
	}
	return nil
}

// buildFor returns the build for engineID in r, or nil if r has none.
func buildFor(r *result.RunResult, engineID string) *result.BuildResult {
	for i := range r.Builds {
		if r.Builds[i].EngineID == engineID {
			return &r.Builds[i]
		}
	}
	return nil
}

// deref returns the pointed-to curve or a zero curve, so Diff always has a value
// to align even when a run is missing the engine.
func deref(c *result.ParetoCurve) result.ParetoCurve {
	if c == nil {
		return result.ParetoCurve{}
	}
	return *c
}

// deltaPct returns the percent change from base to cand, with the convention that
// QPS-style deltas read negative when cand is smaller and latency-style deltas
// read positive when cand is larger. It returns NaN when either side is NaN and 0
// when the base is 0 so an absent measurement does not masquerade as a 100% move.
func deltaPct(base, cand float64) float64 {
	if math.IsNaN(base) || math.IsNaN(cand) {
		return math.NaN()
	}
	if base == 0 {
		return 0
	}
	return (cand - base) / base * 100
}

// zeroNaN maps NaN to 0 for the stored baseline/candidate value fields, where a
// missing measurement reads as 0; the RecallReachable flag carries the real
// "could not reach this recall" signal, so a 0 here is never mistaken for a true
// zero measurement once the flag is read.
func zeroNaN(v float64) float64 {
	if math.IsNaN(v) {
		return 0
	}
	return v
}

// qpsAtRecall reads the QPS a curve's frontier achieves at exactly target recall
// by log-QPS interpolation between the two bracketing frontier points. If target
// is above the curve's maximum achieved recall the result is NaN, the honest
// answer that the engine cannot reach that recall at all rather than an
// extrapolation. This mirrors result.Compare's unexported interpolation so the
// diff and the compare command agree on every aligned number.
func qpsAtRecall(c result.ParetoCurve, target float64) float64 {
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

// p99AtRecall reads the p99 latency a curve's frontier shows at exactly target
// recall by linear interpolation in recall. Latency does not span orders of
// magnitude the way QPS does, so a plain linear blend is fine. The reachability
// rule matches qpsAtRecall: above the curve's maximum recall the result is NaN.
func p99AtRecall(c result.ParetoCurve, target float64) float64 {
	type fp struct{ recall, p99 float64 }
	var front []fp
	for _, p := range c.Points {
		if p.OnFrontier {
			front = append(front, fp{p.RecallAtK, p.P99MS})
		}
	}
	if len(front) == 0 {
		return math.NaN()
	}
	sort.Slice(front, func(i, j int) bool { return front[i].recall < front[j].recall })
	if target < front[0].recall {
		return front[0].p99
	}
	if target > front[len(front)-1].recall {
		return math.NaN()
	}
	for i := 1; i < len(front); i++ {
		lo, hi := front[i-1], front[i]
		if target >= lo.recall && target <= hi.recall {
			if hi.recall == lo.recall {
				return math.Min(lo.p99, hi.p99)
			}
			frac := (target - lo.recall) / (hi.recall - lo.recall)
			return lo.p99 + frac*(hi.p99-lo.p99)
		}
	}
	return front[len(front)-1].p99
}
