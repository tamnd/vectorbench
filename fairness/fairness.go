// Package fairness carries the integrity-charter constants and the determinism
// and variance helpers that make a vectorbench number reproducible and honest.
// It is the code side of bench spec doc 07: the charter version every result
// stamps into its provenance (C15), the seed derivation that fans the plan's
// global seed out into per-stream sub-seeds (section 7.8), and the repetition
// statistics that report a spread instead of a hero number and decide when a
// difference is real beyond noise (section 9).
//
// The package holds no engine knowledge and branches on no engine name, so it
// stays neutral by construction (charter rule C9). Other packages depend on it
// for the charter version they record and for the noise band the regression gate
// compares deltas against, so the gate and this package agree on the one rule for
// "real beyond noise".
package fairness

import (
	"crypto/sha256"
	"encoding/binary"
	"math"
	"sort"
	"strconv"
)

// CharterVersion is the fairness-charter version every result records under
// (charter rule C15, doc 07 section 1 and the "How the charter is enforced in
// code" subsection). When a charter rule changes this string changes, and old
// results keep their old version so a reader can see which integrity contract a
// given number was held to. Provenance stamps this value; nothing reinterprets an
// old number under a new charter.
const CharterVersion = "1.0"

// The named seed streams the global seed fans out into (doc 07 sections 7.1
// through 7.4 and the worked derivation in 7.8). Each stream is a stable domain
// string, so adding a stream later does not perturb the existing sub-seeds.
const (
	// StreamQueryOrder seeds the order queries are issued in, shared across every
	// engine in a comparison so order never advantages one engine (doc 07 section
	// 7.2, charter rule C3).
	StreamQueryOrder = "query-order"
	// StreamWorkloadScript seeds the streaming and concurrent-mixed workload
	// scripts: the insert order, the delete set, the query interleaving (doc 07
	// section 7.3).
	StreamWorkloadScript = "workload-script"
	// StreamTuningGrid seeds the grid search where it samples rather than
	// exhausting the grid, so the tuned profile is reproducible (doc 07 section
	// 7.4).
	StreamTuningGrid = "tuning-grid"
	// StreamBuild is the prefix for the per-engine build seed. The engine name is
	// the second part, so each engine builds against its own seed and changing one
	// engine's adapter does not shift another's build (doc 07 section 7.8).
	StreamBuild = "build"
)

// DeriveSeed derives a per-stream sub-seed from the plan's global seed and a
// stream label, by the fixed derivation doc 07 section 7.8 walks through:
// hash(global_seed, parts...). The hash is sha256 over the master seed and the
// joined parts, and the low 8 bytes of the digest are read back as a signed
// int64. This matches the house hashing convention (the repo content-addresses
// everything with crypto/sha256) and gives a stable, version-independent
// derivation: the same master seed and the same parts always produce the same
// sub-seed, on any machine, in any release.
//
// Every sub-seed is a pure function of the master seed, so the same plan replays
// every subsystem identically (section 7.1). The build seed is namespaced by
// engine through its parts ("build", engineName), so each engine's build is
// independent. The query-order seed is shared across engines in a comparison
// because the query order must be the same for every engine (charter rule C3),
// which falls out of every engine deriving it from the same master seed and the
// same StreamQueryOrder label.
func DeriveSeed(master int64, parts ...string) int64 {
	h := sha256.New()
	var buf [8]byte
	binary.BigEndian.PutUint64(buf[:], uint64(master))
	h.Write(buf[:])
	for _, p := range parts {
		// The NUL separator keeps part boundaries unambiguous so ("a","bc") and
		// ("ab","c") cannot collide.
		h.Write([]byte{0})
		h.Write([]byte(p))
	}
	sum := h.Sum(nil)
	return int64(binary.BigEndian.Uint64(sum[:8]))
}

// QueryOrderSeed derives the shared query-order seed from the global seed (doc 07
// section 7.2).
func QueryOrderSeed(master int64) int64 { return DeriveSeed(master, StreamQueryOrder) }

// WorkloadSeed derives the workload-script seed from the global seed (doc 07
// section 7.3).
func WorkloadSeed(master int64) int64 { return DeriveSeed(master, StreamWorkloadScript) }

// TuningGridSeed derives the tuning-grid seed from the global seed (doc 07 section
// 7.4).
func TuningGridSeed(master int64) int64 { return DeriveSeed(master, StreamTuningGrid) }

// BuildSeed derives the per-engine build seed from the global seed and the engine
// name (doc 07 section 7.8). The name namespaces the seed so each engine builds
// deterministically against its own value.
func BuildSeed(master int64, engineName string) int64 {
	return DeriveSeed(master, StreamBuild, engineName)
}

// Median returns the middle of the sample after sorting, the center the spec says
// to report for QPS and latency because it is robust to the outlier an outlier
// policy must keep rather than drop (doc 07 sections 9.1, 9.2, 9.5). For an
// even-length sample it averages the two middle values. An empty sample returns
// NaN, since there is no center to report.
func Median(xs []float64) float64 {
	if len(xs) == 0 {
		return math.NaN()
	}
	s := append([]float64(nil), xs...)
	sort.Float64s(s)
	n := len(s)
	if n%2 == 1 {
		return s[n/2]
	}
	return (s[n/2-1] + s[n/2]) / 2
}

// Spread is the min and max across repetitions, the spread the spec reports
// alongside the center so a reader sees how noisy a cell is rather than a single
// hero number (doc 07 section 9.2). An empty sample returns NaN for both.
type Spread struct {
	Min float64
	Max float64
}

// SpreadOf returns the min and max of the sample (doc 07 section 9.2).
func SpreadOf(xs []float64) Spread {
	if len(xs) == 0 {
		return Spread{Min: math.NaN(), Max: math.NaN()}
	}
	mn, mx := xs[0], xs[0]
	for _, x := range xs[1:] {
		if x < mn {
			mn = x
		}
		if x > mx {
			mx = x
		}
	}
	return Spread{Min: mn, Max: mx}
}

// NoiseBand returns the measured run-to-run noise width of a repetition sample,
// as a percent of the median, which the regression gate compares deltas against
// (doc 07 section 9.3, and gate.NoiseBands). It is the largest deviation of any
// repetition from the median, expressed as a percent of the median, so a tight
// cluster gives a small band and a spread sample gives a wide one. This is the
// width a difference must clear to count as real beyond noise: the gate fails a
// move only when the move exceeds this band, so a metric whose own repetitions
// scatter by this much cannot have a smaller move read as a regression.
//
// A sample with fewer than two values has no measured spread and returns 0, which
// the gate reads as "no band, any move past tolerance counts". A non-positive
// median returns 0 for the same reason, since a percent of zero is not meaningful.
func NoiseBand(xs []float64) float64 {
	if len(xs) < 2 {
		return 0
	}
	med := Median(xs)
	if med <= 0 {
		return 0
	}
	var maxDev float64
	for _, x := range xs {
		dev := math.Abs(x-med) / med * 100
		if dev > maxDev {
			maxDev = dev
		}
	}
	return maxDev
}

// RealBeyondNoise reports whether a percent delta between two measurements is a
// real difference or sits inside the measured noise band (doc 07 section 9.3).
// The rule is the one the gate applies: a difference is real only when its
// magnitude exceeds the band, so an automatically produced "A beats B" claim is
// emitted only when the bands clear each other and otherwise the honest statement
// is "within noise". deltaPct and bandPct are both percents; the sign of deltaPct
// does not matter here, only its magnitude against the band. This is the same
// boundary gate.Evaluate uses (delta > band fails), kept in one place so the gate
// and this package never disagree on where noise ends.
func RealBeyondNoise(deltaPct, bandPct float64) bool {
	return math.Abs(deltaPct) > bandPct
}

// Outlier names one repetition the flaky-run check flagged and why (doc 07
// sections 9.4, 9.5). It carries the index into the original sample and the
// repetition's value, so the caller can record the flag without losing the run.
type Outlier struct {
	Index int
	Value float64
}

// OutlierReport is the result of the flaky-run check: the flagged repetitions, a
// human-readable message naming them, and the full sample untouched (doc 07
// sections 9.4, 9.5). The sample is returned as given, in its original order,
// because the outlier policy is report-never-drop: a flagged repetition stays in
// the record and is marked, never silently discarded.
type OutlierReport struct {
	Outliers []Outlier
	Message  string
	Sample   []float64
}

// IQRFlakyMultiple is the multiple of the inter-quartile range a repetition must
// sit outside, beyond the quartiles, to be flagged a candidate flake (doc 07
// section 9.4, "a documented multiple of the inter-quartile range"). 1.5 is the
// standard Tukey fence, documented here so the rule is fixed and the same for
// every engine rather than tuned per cell.
const IQRFlakyMultiple = 1.5

// FlaggedOutliers runs the flaky-run check over a repetition sample and returns
// the flagged repetitions, never dropping any (doc 07 sections 9.4, 9.5). A
// repetition is flagged when its value sits outside [Q1 - k*IQR, Q3 + k*IQR] with
// k = IQRFlakyMultiple, the documented multiple-of-the-IQR rule. The full sample
// comes back in the report in its original order, so the caller records the
// outlier and keeps the raw repetition: the banned move is throwing the slow runs
// out and reporting the fast ones, so this never discards, it only marks. A
// sample with fewer than four values has too few points for a stable quartile
// estimate and is returned with no flags.
func FlaggedOutliers(xs []float64) OutlierReport {
	rep := OutlierReport{Sample: xs}
	if len(xs) < 4 {
		return rep
	}
	q1, q3 := quartiles(xs)
	iqr := q3 - q1
	lo := q1 - IQRFlakyMultiple*iqr
	hi := q3 + IQRFlakyMultiple*iqr
	for i, x := range xs {
		if x < lo || x > hi {
			rep.Outliers = append(rep.Outliers, Outlier{Index: i, Value: x})
		}
	}
	rep.Message = outlierMessage(rep.Outliers, lo, hi)
	return rep
}

// quartiles returns Q1 and Q3 of the sample by the linear-interpolation method,
// the same one a median-of-halves split approximates, on a sorted copy so the
// caller's order is preserved.
func quartiles(xs []float64) (q1, q3 float64) {
	s := append([]float64(nil), xs...)
	sort.Float64s(s)
	return percentile(s, 25), percentile(s, 75)
}

// percentile returns the p-th percentile of an already-sorted sample by linear
// interpolation between the two nearest ranks.
func percentile(sorted []float64, p float64) float64 {
	if len(sorted) == 1 {
		return sorted[0]
	}
	rank := p / 100 * float64(len(sorted)-1)
	lo := int(math.Floor(rank))
	hi := int(math.Ceil(rank))
	if lo == hi {
		return sorted[lo]
	}
	frac := rank - float64(lo)
	return sorted[lo] + frac*(sorted[hi]-sorted[lo])
}

// outlierMessage builds the report's human-readable note. With no outliers it
// says so plainly; with outliers it names each flagged index and value and the
// fence they fell outside, so the record carries why the flag fired.
func outlierMessage(outliers []Outlier, lo, hi float64) string {
	if len(outliers) == 0 {
		return "no flaky repetitions: every value inside the IQR fence"
	}
	msg := "flagged repetitions outside the IQR fence "
	msg += "[" + ftoa(lo) + ", " + ftoa(hi) + "], kept in the record:"
	for _, o := range outliers {
		msg += " rep " + strconv.Itoa(o.Index) + "=" + ftoa(o.Value)
	}
	return msg
}

// ftoa formats a float for the outlier message with a few significant digits, no
// trailing-zero noise.
func ftoa(x float64) string { return strconv.FormatFloat(x, 'g', 4, 64) }
