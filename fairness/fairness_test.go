package fairness

import (
	"math"
	"testing"
)

// TestDeriveSeedWorkedExample pins the section 7.8 worked derivation. The plan's
// global seed is 20260621 and the named streams are query-order, workload-script,
// tuning-grid, and the per-engine build seed. These are the exact sub-seeds our
// sha256-truncated derivation produces from that global seed, recorded here so a
// change to the derivation cannot pass silently: a third party who applies the
// documented derivation must get these same numbers.
func TestDeriveSeedWorkedExample(t *testing.T) {
	const master = int64(20260621)
	cases := []struct {
		name string
		got  int64
		want int64
	}{
		{"query-order", QueryOrderSeed(master), -2716749240155095161},
		{"workload-script", WorkloadSeed(master), 7352779812447196531},
		{"tuning-grid", TuningGridSeed(master), 82905642980054918},
		{"build/vec", BuildSeed(master, "vec"), 8769533587941846545},
		{"build/faiss", BuildSeed(master, "faiss"), -8371670945669390106},
	}
	for _, c := range cases {
		if c.got != c.want {
			t.Errorf("%s: got %d, want %d", c.name, c.got, c.want)
		}
	}
}

// TestDeriveSeedStable checks the derivation is a pure function of its inputs: the
// same master and parts always give the same sub-seed (doc 07 section 7.1).
func TestDeriveSeedStable(t *testing.T) {
	a := DeriveSeed(20260621, StreamQueryOrder)
	b := DeriveSeed(20260621, StreamQueryOrder)
	if a != b {
		t.Fatalf("derivation not stable: %d != %d", a, b)
	}
}

// TestDeriveSeedDistinctPerStream checks each stream gets its own sub-seed, so
// adding or changing one subsystem does not perturb the others (doc 07 sections
// 7.1, 7.8).
func TestDeriveSeedDistinctPerStream(t *testing.T) {
	const master = int64(20260621)
	seeds := map[string]int64{
		"query-order": QueryOrderSeed(master),
		"workload":    WorkloadSeed(master),
		"tuning-grid": TuningGridSeed(master),
		"build/vec":   BuildSeed(master, "vec"),
		"build/faiss": BuildSeed(master, "faiss"),
	}
	seen := map[int64]string{}
	for name, s := range seeds {
		if other, ok := seen[s]; ok {
			t.Errorf("streams %s and %s collide on seed %d", name, other, s)
		}
		seen[s] = name
	}
}

// TestDeriveSeedDistinctPerMaster checks two different global seeds give different
// sub-seeds for the same stream, so a new plan replays a different stream.
func TestDeriveSeedDistinctPerMaster(t *testing.T) {
	if QueryOrderSeed(1) == QueryOrderSeed(2) {
		t.Fatal("different masters produced the same query-order seed")
	}
}

func TestMedian(t *testing.T) {
	if got := Median([]float64{3, 1, 2}); got != 2 {
		t.Errorf("odd median: got %v, want 2", got)
	}
	if got := Median([]float64{1, 2, 3, 4}); got != 2.5 {
		t.Errorf("even median: got %v, want 2.5", got)
	}
	if got := Median(nil); !math.IsNaN(got) {
		t.Errorf("empty median: got %v, want NaN", got)
	}
}

func TestSpreadOf(t *testing.T) {
	s := SpreadOf([]float64{5, 1, 3, 9, 2})
	if s.Min != 1 || s.Max != 9 {
		t.Errorf("spread: got %+v, want {1 9}", s)
	}
}

// TestNoiseBandTightVsWide is the band shape the gate relies on: a tight cluster
// of repetitions has a small noise band, a scattered sample has a wide one (doc
// 07 section 9.3).
func TestNoiseBandTightVsWide(t *testing.T) {
	tight := NoiseBand([]float64{1000, 1001, 999, 1000})
	wide := NoiseBand([]float64{1000, 1300, 700, 1100})
	if tight >= 1.0 {
		t.Errorf("tight cluster band should be small, got %v percent", tight)
	}
	if wide <= 10.0 {
		t.Errorf("spread sample band should be wide, got %v percent", wide)
	}
	if wide <= tight {
		t.Errorf("wide band %v should exceed tight band %v", wide, tight)
	}
}

func TestNoiseBandDegenerate(t *testing.T) {
	if got := NoiseBand([]float64{42}); got != 0 {
		t.Errorf("single-value band: got %v, want 0", got)
	}
	if got := NoiseBand(nil); got != 0 {
		t.Errorf("empty band: got %v, want 0", got)
	}
	if got := NoiseBand([]float64{0, 0}); got != 0 {
		t.Errorf("zero-median band: got %v, want 0", got)
	}
}

// TestRealBeyondNoise is the one rule the gate and this package share: a delta is
// real only when it clears the band, a delta inside the band is within noise (doc
// 07 section 9.3). A delta outside the band passes the real test, one inside is
// rejected.
func TestRealBeyondNoise(t *testing.T) {
	if !RealBeyondNoise(12, 4) {
		t.Error("a 12 percent delta outside a 4 percent band should be real")
	}
	if RealBeyondNoise(3, 4) {
		t.Error("a 3 percent delta inside a 4 percent band should be within noise")
	}
	// A QPS drop reads as a negative delta; only the magnitude matters.
	if !RealBeyondNoise(-12, 4) {
		t.Error("a negative delta past the band should be real")
	}
	if RealBeyondNoise(4, 4) {
		t.Error("a delta equal to the band should not be real (strictly beyond)")
	}
}

// TestFlaggedOutliersReportsAndKeeps is the outlier policy: the flaky run is
// flagged with its index and a message, and the full sample comes back untouched,
// never dropped (doc 07 sections 9.4, 9.5).
func TestFlaggedOutliersReportsAndKeeps(t *testing.T) {
	sample := []float64{1000, 1010, 990, 1005, 200}
	rep := FlaggedOutliers(sample)

	if len(rep.Outliers) != 1 {
		t.Fatalf("expected one outlier, got %d (%+v)", len(rep.Outliers), rep.Outliers)
	}
	if rep.Outliers[0].Index != 4 {
		t.Errorf("outlier index: got %d, want 4", rep.Outliers[0].Index)
	}
	if rep.Outliers[0].Value != 200 {
		t.Errorf("outlier value: got %v, want 200", rep.Outliers[0].Value)
	}
	if rep.Message == "" {
		t.Error("outlier report should carry a message naming the flagged run")
	}

	// The full sample is returned untouched, in its original order. Report, never
	// drop.
	if len(rep.Sample) != len(sample) {
		t.Fatalf("sample length changed: got %d, want %d", len(rep.Sample), len(sample))
	}
	for i := range sample {
		if rep.Sample[i] != sample[i] {
			t.Errorf("sample[%d] changed: got %v, want %v", i, rep.Sample[i], sample[i])
		}
	}
}

// TestFlaggedOutliersClean checks a tight sample flags nothing and still says so.
func TestFlaggedOutliersClean(t *testing.T) {
	rep := FlaggedOutliers([]float64{1000, 1010, 990, 1005})
	if len(rep.Outliers) != 0 {
		t.Errorf("clean sample flagged %d outliers: %+v", len(rep.Outliers), rep.Outliers)
	}
	if rep.Message == "" {
		t.Error("clean report should still carry a message")
	}
}

// TestFlaggedOutliersTooFew checks a sample too small for a stable quartile
// returns the whole sample with no flags.
func TestFlaggedOutliersTooFew(t *testing.T) {
	sample := []float64{1, 100}
	rep := FlaggedOutliers(sample)
	if len(rep.Outliers) != 0 {
		t.Errorf("too-few sample should flag nothing, got %+v", rep.Outliers)
	}
	if len(rep.Sample) != 2 {
		t.Errorf("sample should be returned whole, got len %d", len(rep.Sample))
	}
}
