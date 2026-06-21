// Package metrics holds the measurement stack: a high-dynamic-range latency
// histogram, recall against ground truth, QPS for the closed and open loop, and
// the rolled-up summary. The histogram is a compact log-linear HDR so p50
// through max are all available without keeping every sample. See bench spec
// doc 06.
package metrics

import (
	"math"
	"sort"
)

// Histogram is a high-dynamic-range histogram over positive values (latencies in
// nanoseconds). It keeps a fixed relative error across the whole range by using
// a power-of-two bucket exponent and a fixed number of linear sub-buckets per
// power, the same idea as HdrHistogram. It records counts only, never the raw
// samples, so a billion queries cost a fixed amount of memory.
type Histogram struct {
	subBits  uint     // sub-buckets per power of two = 1<<subBits
	subCount int      // 1<<subBits
	counts   []uint64 // flat bucket counts
	total    uint64
	min      uint64
	max      uint64
	sum      float64
	sumSq    float64

	// HDR configuration, recorded so the output can state the histogram's
	// trackable range and precision. Zero values mean the histogram was built
	// with the raw NewHistogram constructor and carries no declared range.
	lowest    uint64
	highest   uint64
	sigDigits int
}

// HDRConfig is the trackable range and precision a histogram was configured
// with, surfaced into the result so a reader knows the bound on every reported
// percentile. See bench spec doc 06 section 3.4.
type HDRConfig struct {
	LowestNs          uint64 `json:"lowest_ns"`
	HighestNs         uint64 `json:"highest_ns"`
	SignificantDigits int    `json:"significant_digits"`
}

// NewHDR returns a histogram configured the way doc 06 section 3.4 pins the
// latency histogram: a lowest and highest trackable value in nanoseconds and a
// number of significant digits. The significant-digit count fixes the relative
// error, so three digits keeps every recorded value within 0.1% of its true
// value across the whole range. The default latency histogram is
// NewHDR(1_000, 60_000_000_000, 3): 1µs to 60s at 3 significant digits.
func NewHDR(lowestNs, highestNs uint64, sigDigits int) *Histogram {
	if sigDigits < 1 {
		sigDigits = 3
	}
	h := NewHistogram(subBitsForSigDigits(sigDigits))
	h.lowest = lowestNs
	h.highest = highestNs
	h.sigDigits = sigDigits
	return h
}

// subBitsForSigDigits picks the sub-bucket bit count that guarantees the
// requested significant-digit precision. HdrHistogram needs 2*10^digits
// sub-buckets per power of two; the next power of two at or above that is
// 1<<subBits, so the relative error is at most 2^-subBits, finer than 10^-digits.
func subBitsForSigDigits(digits int) uint {
	want := uint64(2)
	for i := 0; i < digits; i++ {
		want *= 10
	}
	var bits uint = 1
	for (uint64(1) << bits) < want {
		bits++
	}
	return bits
}

// Config reports the HDR configuration, or false when the histogram was built
// without a declared range.
func (h *Histogram) Config() (HDRConfig, bool) {
	if h.highest == 0 && h.sigDigits == 0 {
		return HDRConfig{}, false
	}
	return HDRConfig{LowestNs: h.lowest, HighestNs: h.highest, SignificantDigits: h.sigDigits}, true
}

// NewHistogram returns a histogram whose relative value error is at most
// 2^-subBits. subBits of 6 gives ~1.5% error, plenty for latency reporting, at a
// few thousand buckets across the nanosecond-to-minute range.
func NewHistogram(subBits uint) *Histogram {
	if subBits == 0 {
		subBits = 6
	}
	return &Histogram{
		subBits:  subBits,
		subCount: 1 << subBits,
		min:      math.MaxUint64,
	}
}

// bucket maps a value to its flat bucket index. The exponent is the position of
// the highest set bit; the sub-bucket is the next subBits bits below it. Small
// values below 2^subBits land in the linear floor.
func (h *Histogram) bucket(v uint64) int {
	if v < uint64(h.subCount) {
		return int(v)
	}
	exp := bits63 - leadingZeros64(v)
	shift := uint(exp) - h.subBits
	sub := int((v>>shift)&uint64(h.subCount-1)) + h.subCount
	base := (int(shift) + 1) * h.subCount
	return base + sub - h.subCount
}

// value returns the representative value at the low edge of a bucket index, the
// inverse of bucket, used to read a percentile back out.
func (h *Histogram) value(idx int) uint64 {
	if idx < h.subCount {
		return uint64(idx)
	}
	shift := uint(idx/h.subCount) - 1
	sub := idx%h.subCount + h.subCount
	return uint64(sub) << shift
}

// Record adds one observation in nanoseconds.
func (h *Histogram) Record(ns uint64) {
	b := h.bucket(ns)
	for b >= len(h.counts) {
		h.counts = append(h.counts, make([]uint64, len(h.counts)+h.subCount)...)
	}
	h.counts[b]++
	h.total++
	h.sum += float64(ns)
	h.sumSq += float64(ns) * float64(ns)
	if ns < h.min {
		h.min = ns
	}
	if ns > h.max {
		h.max = ns
	}
}

// RecordCorrected adds one observation together with the expected interval
// between scheduled samples, and back-fills the synthetic samples a stall
// swallowed. When an observed latency runs to several intervals, the slots that
// could not start during the stall are reconstructed at L-T, L-2T, ... down to
// T, so the tail reflects the load the engine actually faced rather than only
// the few requests that happened to be in flight. This is the HdrHistogram
// coordinated-omission record path from doc 06 section 4.4; the open-loop runner
// measures intended-time latency directly, and this path is the equivalent
// back-fill that validates it. With expectedIntervalNs of 0 it is a plain
// Record.
func (h *Histogram) RecordCorrected(ns, expectedIntervalNs uint64) {
	h.Record(ns)
	if expectedIntervalNs == 0 || ns <= expectedIntervalNs {
		return
	}
	for v := ns - expectedIntervalNs; v >= expectedIntervalNs; v -= expectedIntervalNs {
		b := h.bucket(v)
		for b >= len(h.counts) {
			h.counts = append(h.counts, make([]uint64, len(h.counts)+h.subCount)...)
		}
		h.counts[b]++
		h.total++
		h.sum += float64(v)
		h.sumSq += float64(v) * float64(v)
		if v < h.min {
			h.min = v
		}
	}
}

// Count is the number of recorded observations.
func (h *Histogram) Count() uint64 { return h.total }

// Quantile returns the value at the given quantile in [0,1] in nanoseconds.
func (h *Histogram) Quantile(q float64) uint64 {
	if h.total == 0 {
		return 0
	}
	target := uint64(math.Ceil(q * float64(h.total)))
	if target == 0 {
		target = 1
	}
	var cum uint64
	for i, c := range h.counts {
		cum += c
		if cum >= target {
			return h.value(i)
		}
	}
	return h.max
}

// Mean returns the arithmetic mean in nanoseconds.
func (h *Histogram) Mean() float64 {
	if h.total == 0 {
		return 0
	}
	return h.sum / float64(h.total)
}

// Min returns the smallest recorded value, or 0 when empty.
func (h *Histogram) Min() uint64 {
	if h.total == 0 {
		return 0
	}
	return h.min
}

// Max returns the largest recorded value.
func (h *Histogram) Max() uint64 { return h.max }

// Merge folds another histogram into this one. The two must share subBits.
func (h *Histogram) Merge(o *Histogram) {
	for i, c := range o.counts {
		if c == 0 {
			continue
		}
		for i >= len(h.counts) {
			h.counts = append(h.counts, make([]uint64, len(h.counts)+h.subCount)...)
		}
		h.counts[i] += c
	}
	h.total += o.total
	h.sum += o.sum
	h.sumSq += o.sumSq
	if o.min < h.min {
		h.min = o.min
	}
	if o.max > h.max {
		h.max = o.max
	}
}

// Stddev returns the standard deviation of the recorded values in nanoseconds,
// from the running sum and sum of squares, so it costs no extra pass over the
// buckets.
func (h *Histogram) Stddev() float64 {
	if h.total == 0 {
		return 0
	}
	n := float64(h.total)
	mean := h.sum / n
	variance := h.sumSq/n - mean*mean
	if variance < 0 {
		variance = 0 // guard against a tiny negative from float rounding
	}
	return math.Sqrt(variance)
}

// ForEachBucket calls fn for every non-empty bucket with the bucket's
// representative value (its low edge, in nanoseconds) and its count, in ascending
// value order. It is how the HDR serializer re-emits a counts-only histogram into
// an HdrHistogram without having kept the raw samples. fn returning an error
// stops the walk and returns that error.
func (h *Histogram) ForEachBucket(fn func(value, count uint64) error) error {
	for i, c := range h.counts {
		if c == 0 {
			continue
		}
		if err := fn(h.value(i), c); err != nil {
			return err
		}
	}
	return nil
}

const bits63 = 63

func leadingZeros64(x uint64) int {
	n := 0
	for i := 63; i >= 0; i-- {
		if x&(1<<uint(i)) != 0 {
			break
		}
		n++
	}
	return n
}

// quantilesFromSamples is a brute-force percentile over raw samples, used by the
// tests to check the histogram stays within its error bound.
func quantilesFromSamples(samples []uint64, q float64) uint64 {
	if len(samples) == 0 {
		return 0
	}
	cp := append([]uint64(nil), samples...)
	sort.Slice(cp, func(i, j int) bool { return cp[i] < cp[j] })
	idx := int(math.Ceil(q*float64(len(cp)))) - 1
	if idx < 0 {
		idx = 0
	}
	if idx >= len(cp) {
		idx = len(cp) - 1
	}
	return cp[idx]
}
