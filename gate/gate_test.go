package gate

import (
	"strings"
	"testing"

	"github.com/tamnd/vectorbench/regression"
)

// smallDiff builds a RegressionDiff with one threshold at recall 0.95 plus the
// run-level RSS and build-time deltas, so each test tweaks one field.
func smallDiff(qpsDeltaPct, p99DeltaPct, rssPct, buildPct float64, reachable bool) regression.RegressionDiff {
	return regression.RegressionDiff{
		DatasetID:    "gist-960-euclidean",
		WorkloadID:   "static-ann",
		EngineID:     "vec",
		BaselineRef:  "run-base",
		CandidateRef: "run-cand",
		Thresholds: []regression.ThresholdDelta{
			{
				Recall:          0.95,
				BaselineQPS:     15000,
				CandidateQPS:    15000 * (1 + qpsDeltaPct/100),
				QPSDeltaPct:     qpsDeltaPct,
				BaselineP99MS:   3.4,
				CandidateP99MS:  3.4 * (1 + p99DeltaPct/100),
				P99DeltaPct:     p99DeltaPct,
				RecallReachable: reachable,
			},
		},
		BuildTimeDeltaPct: buildPct,
		PeakRSSDeltaPct:   rssPct,
	}
}

func TestEvaluatePassesSmallRegression(t *testing.T) {
	// A 2 percent QPS drop and a 3 percent p99 rise, both inside tolerance.
	diff := smallDiff(-2, 3, 1, 5, true)
	v := Evaluate(diff, DefaultPolicy(), NoiseBands{QPSPct: 4, P99Pct: 8, PeakRSSPct: 3, BuildTimePct: 10})
	if !v.Pass {
		t.Fatalf("expected pass, got fail: %s", v.String())
	}
	for _, c := range v.Checks {
		if c.Status != StatusPass {
			t.Errorf("check %s: want pass, got %s", c.Metric, c.Status)
		}
	}
}

func TestEvaluateFailsQPSDropBeyondToleranceAndBand(t *testing.T) {
	// A 15 percent QPS drop, past the 5 percent tolerance and past the 4 percent
	// band: a real regression (doc 10 section 4.6 walkthrough).
	diff := smallDiff(-15, 0, 0, 0, true)
	v := Evaluate(diff, DefaultPolicy(), NoiseBands{QPSPct: 4, P99Pct: 8, PeakRSSPct: 3, BuildTimePct: 10})
	if v.Pass {
		t.Fatalf("expected fail on 15%% QPS drop, got pass: %s", v.String())
	}
	qps := checkByMetric(t, v, "qps")
	if qps.Status != StatusFail {
		t.Errorf("qps check: want fail, got %s", qps.Status)
	}
}

func TestEvaluateDoesNotFailDropInsideNoiseBand(t *testing.T) {
	// The same drop the gate would otherwise fail, but now the measured band is
	// wide enough to cover it. Per doc 07 section 9.3 a move inside the band is
	// noise, not a regression, so the build stays green.
	diff := smallDiff(-15, 0, 0, 0, true)
	v := Evaluate(diff, DefaultPolicy(), NoiseBands{QPSPct: 20, P99Pct: 8, PeakRSSPct: 3, BuildTimePct: 10})
	if !v.Pass {
		t.Fatalf("expected pass when drop is inside the band, got fail: %s", v.String())
	}
	qps := checkByMetric(t, v, "qps")
	if qps.Status != StatusWithinNoise {
		t.Errorf("qps check: want within-noise, got %s", qps.Status)
	}
}

func TestEvaluateFailsHardOnRecallReachableFlip(t *testing.T) {
	// The candidate can no longer reach recall 0.95 that the baseline reached.
	// This is the hard recall rule and fails regardless of any band.
	diff := smallDiff(0, 0, 0, 0, false)
	v := Evaluate(diff, DefaultPolicy(), NoiseBands{QPSPct: 100, P99Pct: 100, PeakRSSPct: 100, BuildTimePct: 100})
	if v.Pass {
		t.Fatalf("expected hard fail on recall_reachable flip, got pass: %s", v.String())
	}
	rr := checkByMetric(t, v, "recall_reachable")
	if rr.Status != StatusFail {
		t.Errorf("recall_reachable: want fail, got %s", rr.Status)
	}
}

func TestEvaluateFailsRSSGrowth(t *testing.T) {
	// RSS grew 15 percent, past the 10 percent threshold and past its 3 percent
	// band.
	diff := smallDiff(-1, 0, 15, 0, true)
	v := Evaluate(diff, DefaultPolicy(), NoiseBands{QPSPct: 4, P99Pct: 8, PeakRSSPct: 3, BuildTimePct: 10})
	if v.Pass {
		t.Fatalf("expected fail on RSS growth, got pass: %s", v.String())
	}
	rss := checkByMetric(t, v, "peak_rss")
	if rss.Status != StatusFail {
		t.Errorf("peak_rss: want fail, got %s", rss.Status)
	}
}

func TestMarkdownContainsMovedMetricAndDelta(t *testing.T) {
	diff := smallDiff(-15, 0, 0, 0, true)
	v := Evaluate(diff, DefaultPolicy(), NoiseBands{QPSPct: 4, P99Pct: 8, PeakRSSPct: 3, BuildTimePct: 10})
	md := v.Markdown()
	if !strings.Contains(md, "qps") {
		t.Errorf("markdown missing the moved metric qps:\n%s", md)
	}
	if !strings.Contains(md, "-15%") {
		t.Errorf("markdown missing the observed delta -15%%:\n%s", md)
	}
	if !strings.Contains(md, "failed") {
		t.Errorf("markdown missing the failed heading:\n%s", md)
	}
}

func checkByMetric(t *testing.T, v Verdict, metric string) Check {
	t.Helper()
	for _, c := range v.Checks {
		if c.Metric == metric {
			return c
		}
	}
	t.Fatalf("no check for metric %q in verdict", metric)
	return Check{}
}
