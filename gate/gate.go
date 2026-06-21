// Package gate turns a regression diff and an SLO curve into a pass/fail verdict.
// The regression package owns the data the gate reads, the measurement layer owns
// the numbers, and this package owns the decision: given a diff and a policy, does
// the build go red. The split is deliberate, the diff says what moved and by how
// much, the gate says whether that move is allowed. See bench spec doc 10.
//
// Two rules run through every decision here. A timing move only counts when it
// clears the measured noise band, because a drop inside the run-to-run spread is
// noise and not a regression (doc 07 section 9.3). A recall move is hard: an
// engine that can no longer reach a recall it used to reach fails regardless of
// timing, because recall is machine-independent and a recall drop is a correctness
// regression (doc 10 sections 4.2 and 11.1).
package gate

import (
	"fmt"
	"math"
	"strings"

	"github.com/tamnd/vectorbench/regression"
)

// Status is the outcome of one check: it passed, it moved but stayed inside the
// measured noise band, or it failed. WithinNoise is a real outcome, not a pass
// in disguise, so the PR comment can show a metric that moved without failing the
// build (doc 07 section 9.3, doc 10 section 4.5).
type Status string

const (
	// StatusPass means the metric did not move past its tolerance.
	StatusPass Status = "pass"
	// StatusWithinNoise means the metric moved past its tolerance but the move is
	// inside the measured noise band, so it is reported and not failed.
	StatusWithinNoise Status = "within-noise"
	// StatusFail means the metric moved past its tolerance by more than the noise
	// band, or a recall the baseline could reach went unreachable.
	StatusFail Status = "fail"
)

// Policy carries the per-metric tolerances the regression gate decides against.
// Each tolerance is the largest move allowed before the metric is a candidate
// regression; a move past the tolerance is only a real regression when it also
// clears the noise band (NoiseBands). The recall the QPS gate reads at is fixed
// here so the QPS tolerance is tied to the recall it is supposed to hold at, the
// reading-at-the-recall-floor rule from doc 10 section 3.2.
type Policy struct {
	// QPSDropPct is the largest allowed QPS drop in percent at QPSRecall, a
	// positive number (e.g. 5 means a 5 percent drop is the limit). A candidate
	// QPS below baseline by more than this is a candidate QPS regression.
	QPSDropPct float64
	// P99RisePct is the largest allowed p99 rise in percent at QPSRecall, a
	// positive number. A candidate p99 above baseline by more than this is a
	// candidate tail-latency regression.
	P99RisePct float64
	// PeakRSSGrowthPct is the largest allowed peak-RSS growth in percent over
	// baseline. RSS is stable run to run, so this is a modest percent threshold
	// (doc 10 section 4.3), not a wide band.
	PeakRSSGrowthPct float64
	// BuildTimeGrowthPct is the largest allowed build-time growth in percent over
	// baseline. Build time has more variance than RSS, so this sits wider than the
	// RSS threshold (doc 10 section 4.3).
	BuildTimeGrowthPct float64
	// QPSRecall is the recall the QPS and p99 gates read at, e.g. 0.95 for the SLO
	// workload. The gate picks the ThresholdDelta at this recall out of the diff.
	QPSRecall float64
}

// DefaultPolicy is the vec SLO workload's gate policy: read QPS and p99 at
// recall 0.95, allow a small QPS drop and p99 rise, and hold RSS and build time
// to modest growth thresholds. The numbers are starting defaults, overridable per
// workload because a tiny workload is noisier in relative terms than a large one
// (doc 10 section 4.3).
func DefaultPolicy() Policy {
	return Policy{
		QPSDropPct:         5,
		P99RisePct:         10,
		PeakRSSGrowthPct:   10,
		BuildTimeGrowthPct: 20,
		QPSRecall:          0.95,
	}
}

// NoiseBands carries the per-metric noise width measured on the reference
// machine, in the same percent units as the policy tolerances. The gate compares
// each delta against the real measured run-to-run spread, not a guess, so a move
// inside the band is reported as within-noise and never fails (doc 07 section 9.3,
// doc 10 section 2.4). A zero band means the metric has no measured spread, so any
// move past tolerance counts; recall does not read a band here because its rule is
// hard (doc 10 section 11.1).
type NoiseBands struct {
	// QPSPct is the measured QPS run-to-run spread in percent at the gate recall.
	QPSPct float64
	// P99Pct is the measured p99 run-to-run spread in percent at the gate recall.
	P99Pct float64
	// PeakRSSPct is the measured peak-RSS run-to-run spread in percent.
	PeakRSSPct float64
	// BuildTimePct is the measured build-time run-to-run spread in percent.
	BuildTimePct float64
}

// Check is one metric's contribution to the verdict. It carries enough to render
// a PR line that says which check moved and by how much: the metric name, the
// recall it was read at, the observed delta in percent, the noise band, the
// tolerance, and the resulting status (doc 10 sections 4.5 and 4.6).
type Check struct {
	Metric       string  `json:"metric"`
	Recall       float64 `json:"recall,omitempty"` // the recall the metric was read at, 0 if not recall-keyed
	ObservedPct  float64 `json:"observed_pct"`     // signed: QPS drop is negative, p99/RSS/build rise is positive
	TolerancePct float64 `json:"tolerance_pct"`    // the largest allowed move, positive
	NoiseBandPct float64 `json:"noise_band_pct"`   // the measured noise width, positive
	Status       Status  `json:"status"`
	Detail       string  `json:"detail,omitempty"` // a short note for the hard recall-reachable case
}

// Verdict is the regression gate's decision: an overall Pass plus the per-check
// list. The list is the substrate the PR comment renders from, so a reader sees
// exactly which check moved, by how much, against what band and tolerance, and
// whether it passed, stayed within noise, or failed (doc 10 sections 4.5, 4.6).
type Verdict struct {
	DatasetID    string  `json:"dataset_id"`
	WorkloadID   string  `json:"workload_id"`
	EngineID     string  `json:"engine_id"`
	BaselineRef  string  `json:"baseline_ref"`
	CandidateRef string  `json:"candidate_ref"`
	Pass         bool    `json:"pass"`
	Checks       []Check `json:"checks"`
}

// Evaluate decides whether diff is a regression under policy and the measured
// noise bands. A metric fails only when it moves past its tolerance and the move
// is larger than the measured noise band for that metric, so a regression inside
// the band is reported as within-noise and does not fail the build (doc 07 section
// 9.3, doc 10 section 4.2). A recall the baseline could reach going unreachable on
// the candidate fails hard regardless of any band, because that is a correctness
// regression and recall is gated hard everywhere (doc 10 sections 4.2, 11.1).
//
// The QPS and p99 checks read at policy.QPSRecall, the recall the QPS gate is tied
// to. The RSS and build-time checks are per-run, not per-recall, so they read the
// diff's run-level deltas. Evaluate sets Pass false when any check fails and true
// otherwise, treating a within-noise move as a pass for the build while still
// surfacing it in the check list.
func Evaluate(diff regression.RegressionDiff, policy Policy, noise NoiseBands) Verdict {
	v := Verdict{
		DatasetID:    diff.DatasetID,
		WorkloadID:   diff.WorkloadID,
		EngineID:     diff.EngineID,
		BaselineRef:  diff.BaselineRef,
		CandidateRef: diff.CandidateRef,
		Pass:         true,
	}

	td, ok := thresholdAt(diff, policy.QPSRecall)
	if ok {
		// The hard recall-reachable rule comes first: a recall the baseline could
		// reach going unreachable is the most severe outcome and fails outright.
		if !td.RecallReachable && td.BaselineQPS > 0 {
			v.Checks = append(v.Checks, Check{
				Metric: "recall_reachable",
				Recall: policy.QPSRecall,
				Status: StatusFail,
				Detail: fmt.Sprintf("candidate cannot reach recall %.3g that baseline reached at %.0f QPS", policy.QPSRecall, td.BaselineQPS),
			})
			v.Pass = false
		} else {
			// QPS drop: QPSDeltaPct is negative when the candidate is slower, so a
			// drop past tolerance is QPSDeltaPct < -tolerance.
			qpsCheck := dropCheck("qps", policy.QPSRecall, td.QPSDeltaPct, policy.QPSDropPct, noise.QPSPct)
			v.Checks = append(v.Checks, qpsCheck)
			if qpsCheck.Status == StatusFail {
				v.Pass = false
			}

			// p99 rise: P99DeltaPct is positive when the tail is worse, so a rise
			// past tolerance is P99DeltaPct > tolerance.
			p99Check := riseCheck("p99", policy.QPSRecall, td.P99DeltaPct, policy.P99RisePct, noise.P99Pct)
			v.Checks = append(v.Checks, p99Check)
			if p99Check.Status == StatusFail {
				v.Pass = false
			}
		}
	}

	// Peak RSS and build time are run-level growth, not read at a recall.
	rssCheck := riseCheck("peak_rss", 0, diff.PeakRSSDeltaPct, policy.PeakRSSGrowthPct, noise.PeakRSSPct)
	v.Checks = append(v.Checks, rssCheck)
	if rssCheck.Status == StatusFail {
		v.Pass = false
	}

	buildCheck := riseCheck("build_time", 0, diff.BuildTimeDeltaPct, policy.BuildTimeGrowthPct, noise.BuildTimePct)
	v.Checks = append(v.Checks, buildCheck)
	if buildCheck.Status == StatusFail {
		v.Pass = false
	}

	return v
}

// thresholdAt returns the ThresholdDelta in diff at recall, matching on a small
// epsilon so a 0.95 in the policy lines up with a 0.9500000001 in the diff. It
// returns false when the diff carries no threshold at that recall, in which case
// the QPS and p99 checks are skipped rather than invented.
func thresholdAt(diff regression.RegressionDiff, recall float64) (regression.ThresholdDelta, bool) {
	for _, td := range diff.Thresholds {
		if math.Abs(td.Recall-recall) < 1e-9 {
			return td, true
		}
	}
	return regression.ThresholdDelta{}, false
}

// dropCheck builds a check for a metric where a negative delta is the bad
// direction (QPS dropping). It fails when the drop is past tolerance and larger
// than the noise band, reports within-noise when it is past tolerance but inside
// the band, and passes otherwise. A NaN delta (the metric was not measured)
// passes, since an absent measurement is not a regression.
func dropCheck(metric string, recall, deltaPct, tolerancePct, bandPct float64) Check {
	c := Check{
		Metric:       metric,
		Recall:       recall,
		ObservedPct:  deltaPct,
		TolerancePct: tolerancePct,
		NoiseBandPct: bandPct,
		Status:       StatusPass,
	}
	if math.IsNaN(deltaPct) {
		return c
	}
	drop := -deltaPct // a 5 percent drop reads as deltaPct -5, drop 5
	if drop > tolerancePct {
		if drop > bandPct {
			c.Status = StatusFail
		} else {
			c.Status = StatusWithinNoise
		}
	}
	return c
}

// riseCheck builds a check for a metric where a positive delta is the bad
// direction (p99, RSS, build time rising). It fails when the rise is past
// tolerance and larger than the noise band, reports within-noise when it is past
// tolerance but inside the band, and passes otherwise. A NaN delta passes.
func riseCheck(metric string, recall, deltaPct, tolerancePct, bandPct float64) Check {
	c := Check{
		Metric:       metric,
		Recall:       recall,
		ObservedPct:  deltaPct,
		TolerancePct: tolerancePct,
		NoiseBandPct: bandPct,
		Status:       StatusPass,
	}
	if math.IsNaN(deltaPct) {
		return c
	}
	if deltaPct > tolerancePct {
		if deltaPct > bandPct {
			c.Status = StatusFail
		} else {
			c.Status = StatusWithinNoise
		}
	}
	return c
}

// String renders the verdict as a short plain-text summary, one line per check,
// readable in a terminal or a log.
func (v Verdict) String() string {
	var b strings.Builder
	head := "PASS"
	if !v.Pass {
		head = "FAIL"
	}
	fmt.Fprintf(&b, "%s %s on %s/%s (baseline %s, candidate %s)\n",
		head, v.EngineID, v.DatasetID, v.WorkloadID, v.BaselineRef, v.CandidateRef)
	for _, c := range v.Checks {
		fmt.Fprintf(&b, "  %s\n", c.line())
	}
	return b.String()
}

// Markdown renders the verdict as a Markdown block for a PR comment: a heading
// with the overall outcome and a table of the per-check moves, so a reviewer sees
// which metric moved and by how much without leaving the PR (doc 10 sections 4.5,
// 4.6).
func (v Verdict) Markdown() string {
	var b strings.Builder
	head := "passed"
	if !v.Pass {
		head = "failed"
	}
	fmt.Fprintf(&b, "### Regression gate %s: %s on %s / %s\n\n", head, v.EngineID, v.DatasetID, v.WorkloadID)
	fmt.Fprintf(&b, "Baseline `%s` vs candidate `%s`.\n\n", v.BaselineRef, v.CandidateRef)
	b.WriteString("| metric | recall | observed | tolerance | noise band | result |\n")
	b.WriteString("| --- | --- | --- | --- | --- | --- |\n")
	for _, c := range v.Checks {
		fmt.Fprintf(&b, "| %s | %s | %s | %s | %s | %s |\n",
			c.Metric, recallCell(c.Recall), c.observedCell(), tolCell(c.TolerancePct), bandCell(c.NoiseBandPct), c.Status)
	}
	return b.String()
}

// line renders one check as a single plain-text line.
func (c Check) line() string {
	if c.Metric == "recall_reachable" {
		return fmt.Sprintf("recall_reachable: FAIL (%s)", c.Detail)
	}
	return fmt.Sprintf("%s%s: %s (observed %s, tolerance %.3g%%, band %.3g%%)",
		c.Metric, recallSuffix(c.Recall), c.Status, c.observedCell(), c.TolerancePct, c.NoiseBandPct)
}

// observedCell renders the observed delta as a signed percent, or the detail
// string for the recall-reachable check that has no numeric delta.
func (c Check) observedCell() string {
	if c.Metric == "recall_reachable" {
		return "unreachable"
	}
	return fmt.Sprintf("%+.3g%%", c.ObservedPct)
}

func recallCell(r float64) string {
	if r == 0 {
		return "-"
	}
	return fmt.Sprintf("%.3g", r)
}

func recallSuffix(r float64) string {
	if r == 0 {
		return ""
	}
	return fmt.Sprintf("@%.3g", r)
}

func tolCell(p float64) string  { return fmt.Sprintf("%.3g%%", p) }
func bandCell(p float64) string { return fmt.Sprintf("%.3g%%", p) }
