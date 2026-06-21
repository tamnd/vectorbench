package result

import (
	"math"
	"testing"

	"github.com/tamnd/vectorbench/metrics"
)

func TestCanonicalJSONStableAcrossKeyOrderAndNumberForm(t *testing.T) {
	// int 16 and float64 16.0 must canonicalize identically so a build param hashes
	// the same however it arrived.
	a := map[string]any{"M": 16, "efConstruction": 200}
	b := map[string]any{"efConstruction": 200.0, "M": float64(16)}
	if canonicalJSON(a) != canonicalJSON(b) {
		t.Errorf("canonical forms differ:\n%s\n%s", canonicalJSON(a), canonicalJSON(b))
	}
	// Keys are sorted regardless of insertion order.
	want := `{"M":16,"efConstruction":200}`
	if got := canonicalJSON(a); got != want {
		t.Errorf("canonicalJSON = %s, want %s", got, want)
	}
}

func TestBuildAndRecordIDsAreStableAndDistinct(t *testing.T) {
	bp := map[string]any{"M": 16, "efConstruction": 200}
	b1 := BuildID("vec", "0.3.1", "sift-128-euclidean", "sha256:abc", bp, "static-ann")
	b2 := BuildID("vec", "0.3.1", "sift-128-euclidean", "sha256:abc", bp, "static-ann")
	if b1 != b2 {
		t.Errorf("same inputs gave different build ids: %s %s", b1, b2)
	}
	if len(b1) != 16 {
		t.Errorf("build id length = %d, want 16", len(b1))
	}
	b3 := BuildID("vec", "0.3.1", "sift-128-euclidean", "sha256:different", bp, "static-ann")
	if b1 == b3 {
		t.Error("a different dataset checksum must change the build id")
	}
	// The run id is in the record hash so re-running the same point in a new run is
	// a distinct record.
	ek := map[string]any{"ef_search": 64}
	r1 := RecordID(b1, ek, "run-A")
	r2 := RecordID(b1, ek, "run-B")
	if r1 == r2 {
		t.Error("the same point in two runs must produce distinct record ids")
	}
}

func TestNewRunIDIsUUIDv7(t *testing.T) {
	id, err := NewRunID()
	if err != nil {
		t.Fatal(err)
	}
	if len(id) != 36 || id[14] != '7' {
		t.Errorf("run id %q is not a hyphenated UUIDv7", id)
	}
}

func TestHDRRoundTripPreservesPercentiles(t *testing.T) {
	h := metrics.NewHDR(1_000, 60_000_000_000, 3)
	for i := 0; i < 10000; i++ {
		h.Record(uint64(1_000_000 + i*100)) // 1ms..2ms spread
	}
	blob, err := EncodeHDR(h)
	if err != nil {
		t.Fatal(err)
	}
	if blob.Payload[:4] != "HIST" {
		t.Errorf("payload prefix = %q, want HIST", blob.Payload[:4])
	}
	dec, err := DecodeHDR(blob)
	if err != nil {
		t.Fatal(err)
	}
	// The decoded HdrHistogram p99 must be within HDR precision of the source.
	srcP99 := float64(h.Quantile(0.99))
	decP99 := float64(dec.ValueAtQuantile(99))
	if rel := math.Abs(srcP99-decP99) / srcP99; rel > 0.01 {
		t.Errorf("p99 drifted across HDR roundtrip: src %v dec %v (%.3f%%)", srcP99, decP99, rel*100)
	}
}

func TestDecodeHDRRejectsNonHIST(t *testing.T) {
	if _, err := DecodeHDR(HDRBlob{Payload: "bm90SElTVA=="}); err == nil {
		t.Error("a payload without the HIST prefix must be rejected")
	}
}

func TestLatencyFromRecomputesScalars(t *testing.T) {
	h := metrics.NewHDR(1_000, 60_000_000_000, 3)
	for i := 0; i < 10000; i++ {
		h.Record(2_000_000) // every sample exactly 2ms
	}
	ld, err := LatencyFrom(h, true, ptr(14000.0))
	if err != nil {
		t.Fatal(err)
	}
	if ld.Unit != "nanoseconds" {
		t.Errorf("unit = %q", ld.Unit)
	}
	if math.Abs(ld.P50MS-2.0) > 0.02 {
		t.Errorf("p50 = %v ms, want ~2", ld.P50MS)
	}
	if !ld.CoordinatedOmissionCorrected {
		t.Error("CO flag should be carried through")
	}
	if ld.P9999MS == nil {
		t.Error("p9999 should be emitted at 10k samples")
	}
	if ld.TotalCount != 10000 {
		t.Errorf("total_count = %d, want 10000", ld.TotalCount)
	}
}

func ptr(f float64) *float64 { return &f }
