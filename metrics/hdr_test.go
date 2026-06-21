package metrics

import (
	"math"
	"testing"
)

func TestHDRConfigSurfaces(t *testing.T) {
	h := NewHDR(1_000, 60_000_000_000, 3)
	cfg, ok := h.Config()
	if !ok {
		t.Fatal("HDR histogram should report a config")
	}
	if cfg.LowestNs != 1_000 || cfg.HighestNs != 60_000_000_000 || cfg.SignificantDigits != 3 {
		t.Errorf("config = %+v", cfg)
	}
	// A raw histogram carries no declared range.
	if _, ok := NewHistogram(6).Config(); ok {
		t.Error("raw histogram should not report a config")
	}
}

func TestSubBitsForSigDigits(t *testing.T) {
	// Three significant digits needs at least 2000 sub-buckets, the next power
	// of two being 2048 = 2^11, which keeps the relative error under 0.1%.
	if got := subBitsForSigDigits(3); got != 11 {
		t.Errorf("subBitsForSigDigits(3) = %d, want 11", got)
	}
	if err := math.Exp2(-float64(subBitsForSigDigits(3))); err > 0.001 {
		t.Errorf("3-digit relative error %v exceeds 0.1%%", err)
	}
}

// A single long stall under coordinated-omission correction must move the high
// percentiles, the whole point of the open-loop correction. This reproduces the
// shape of doc 06 section 4.5: a 100k-request run at 1ms spacing with one 2s
// stall.
func TestRecordCorrectedMovesTail(t *testing.T) {
	const T = 1_000_000         // 1ms in ns
	const stall = 2_000_000_000 // 2s in ns
	naive := NewHDR(1_000, 60_000_000_000, 3)
	corrected := NewHDR(1_000, 60_000_000_000, 3)

	// 98,000 healthy 1ms requests, then one request that observed the full 2s
	// stall. Naive records just that one slow sample; corrected back-fills the
	// 2,000 scheduled slots the stall swallowed.
	for i := 0; i < 98_000; i++ {
		naive.Record(T)
		corrected.RecordCorrected(T, T)
	}
	naive.Record(stall)
	corrected.RecordCorrected(stall, T)

	// Naive p999: the lone slow sample is far under 0.1% of the run, so the tail
	// reads ~1ms and hides the stall.
	if naive.Quantile(0.999) > 2*T {
		t.Errorf("naive p999 = %dns, expected it to hide the stall near 1ms", naive.Quantile(0.999))
	}
	// Corrected p999: the back-filled ramp pushes the worst 0.1% up near the top
	// of the 2s stall.
	p999 := corrected.Quantile(0.999)
	if p999 < 1_500_000_000 {
		t.Errorf("corrected p999 = %dns, expected close to the 2s stall", p999)
	}
	// The body is unchanged: most queries are still ~1ms.
	if p50 := corrected.Quantile(0.50); p50 > 2*T {
		t.Errorf("corrected p50 = %dns, body should stay near 1ms", p50)
	}
}

func TestRecordCorrectedNoStallIsPlainRecord(t *testing.T) {
	h := NewHDR(1_000, 60_000_000_000, 3)
	for i := 0; i < 100; i++ {
		h.RecordCorrected(T_HALF, 1_000_000) // observed < interval, no back-fill
	}
	if h.Count() != 100 {
		t.Errorf("count = %d, want 100 (no synthetic samples when under interval)", h.Count())
	}
}

const T_HALF = 500_000
