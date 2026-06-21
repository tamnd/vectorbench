package result

import (
	"fmt"
	"strings"

	hdrhistogram "github.com/HdrHistogram/hdrhistogram-go"
	"github.com/tamnd/vectorbench/metrics"
)

// hdrEncoding is the on-the-wire encoding name for the HDR payload: the
// HdrHistogram V2 compressed format, base64-encoded. The V2 compressed format is
// byte-compatible across the Java, C, Go, and Python HdrHistogram
// implementations, so a vectorbench latency histogram loads into Gil Tene's
// online plotter or any HdrHistogram log tool without conversion. See bench spec
// doc 08 section 3.3.
const hdrEncoding = "hdrhistogram-v2-compressed-base64"

// EncodeHDR serializes a metrics histogram to the V2 compressed base64 payload
// used in HDRBlob.Payload. The metrics histogram keeps counts per bucket, not raw
// samples; this re-records each bucket's representative value into an
// HdrHistogram configured with the same trackable range and precision, which is
// lossless at HDR bucket precision (the precision the suite already keeps). The
// V2 compressed cookie produces a base64 output that begins with the literal
// HIST, which the validator uses as a format sniff.
func EncodeHDR(h *metrics.Histogram) (HDRBlob, error) {
	cfg, ok := h.Config()
	if !ok {
		return HDRBlob{}, fmt.Errorf("histogram has no declared HDR range; build it with metrics.NewHDR")
	}
	lowest := int64(cfg.LowestNs)
	if lowest < 1 {
		lowest = 1
	}
	hh := hdrhistogram.New(lowest, int64(cfg.HighestNs), cfg.SignificantDigits)
	if err := h.ForEachBucket(func(value, count uint64) error {
		if count == 0 {
			return nil
		}
		v := int64(value)
		if v < lowest {
			v = lowest
		}
		return hh.RecordValues(v, int64(count))
	}); err != nil {
		return HDRBlob{}, err
	}
	// hdrhistogram-go's Encode returns the V2 compressed payload already
	// base64-encoded as text bytes, beginning with the literal HIST cookie prefix;
	// it is stored verbatim, not base64-encoded again.
	raw, err := hh.Encode(hdrhistogram.V2CompressedEncodingCookieBase)
	if err != nil {
		return HDRBlob{}, err
	}
	return HDRBlob{
		Encoding:           hdrEncoding,
		SignificantDigits:  cfg.SignificantDigits,
		LowestTrackableNS:  int64(cfg.LowestNs),
		HighestTrackableNS: int64(cfg.HighestNs),
		Payload:            string(raw),
	}, nil
}

// DecodeHDR reverses EncodeHDR back to an HdrHistogram, rejecting any payload not
// starting with the HIST V2-cookie prefix. The decoded histogram is the source of
// truth for any percentile a consumer wants to recompute.
func DecodeHDR(b HDRBlob) (*hdrhistogram.Histogram, error) {
	if !strings.HasPrefix(b.Payload, "HIST") {
		return nil, fmt.Errorf("hdr payload missing HIST prefix: not V2 compressed")
	}
	return hdrhistogram.Decode([]byte(b.Payload))
}

// LatencyFrom builds a LatencyDistribution from a metrics histogram: the scalar
// percentile fields are recomputed from the histogram and the HDR blob is the
// serialized source of truth, so the scalars can never drift from the histogram
// they claim to summarize. The conversion from the histogram's nanosecond unit to
// the millisecond percentile fields is a divide by 1e6 at write time. p9999 is
// emitted only when the sample count is large enough to support it (a 99.99th
// percentile off fewer than 10,000 samples is a single sample masquerading as a
// distribution). coCorrected and intendedRate carry the open-loop accounting from
// doc 06; intendedRate is nil when the run was not rate-controlled.
func LatencyFrom(h *metrics.Histogram, coCorrected bool, intendedRate *float64) (LatencyDistribution, error) {
	const msPerNs = 1.0 / 1e6
	blob, err := EncodeHDR(h)
	if err != nil {
		return LatencyDistribution{}, err
	}
	ld := LatencyDistribution{
		Unit:                         "nanoseconds",
		MeanMS:                       h.Mean() * msPerNs,
		P50MS:                        float64(h.Quantile(0.50)) * msPerNs,
		P95MS:                        float64(h.Quantile(0.95)) * msPerNs,
		P99MS:                        float64(h.Quantile(0.99)) * msPerNs,
		P999MS:                       float64(h.Quantile(0.999)) * msPerNs,
		MaxMS:                        float64(h.Max()) * msPerNs,
		MinMS:                        float64(h.Min()) * msPerNs,
		StddevMS:                     h.Stddev() * msPerNs,
		TotalCount:                   int64(h.Count()),
		CoordinatedOmissionCorrected: coCorrected,
		IntendedRatePerS:             intendedRate,
		HDR:                          blob,
	}
	if h.Count() >= 10000 {
		p := float64(h.Quantile(0.9999)) * msPerNs
		ld.P9999MS = &p
	}
	return ld, nil
}
