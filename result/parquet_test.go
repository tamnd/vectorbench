package result

import (
	"math"
	"path/filepath"
	"testing"
	"time"

	"github.com/tamnd/vectorbench/metrics"
)

func parquetRecord(t *testing.T) MeasurementRecord {
	t.Helper()
	h := metrics.NewHDR(1_000, 60_000_000_000, 3)
	for i := 0; i < 500; i++ {
		h.Record(uint64(600_000 + i*3_000))
	}
	ld, err := LatencyFrom(h, false, nil)
	if err != nil {
		t.Fatalf("latency: %v", err)
	}
	ndcg := 0.91
	return MeasurementRecord{
		SchemaVersion:    SchemaVersion,
		RecordID:         "rec-7",
		RunID:            "run-7",
		BuildID:          "build-7",
		Timestamp:        time.Unix(1_700_000_000, 123_456_789).UTC(),
		EngineID:         "vec",
		EngineDisplay:    "vec (HNSW)",
		DatasetID:        "sift-128-euclidean",
		Distance:         "euclidean",
		WorkloadID:       "static-ann",
		K:                10,
		BuildParams:      map[string]any{"M": float64(16), "efConstruction": float64(200)},
		EffortKnob:       map[string]any{"ef_search": float64(128)},
		RecallAtK:        0.987,
		RecallDefinition: "knn",
		NDCGAtK:          &ndcg,
		QPS:              3300.25,
		NQueries:         500,
		ClientCount:      4,
		Latency:          ld,
		BuildTimeS:       8.75,
		IndexSizeBytes:   262144,
		QueryPeakRSSBytes: 1 << 30,
		Provenance:       Provenance{ReproduceCmd: "vectorbench run --engine vec --dataset sift-128-euclidean --k 10 --effort ef_search=128"},
		Flags:            []Flag{NewFlag("gpu_used", "ran on GPU")},
	}
}

func TestParquetRoundTripLossless(t *testing.T) {
	rec := parquetRecord(t)
	dir := t.TempDir()
	path := filepath.Join(dir, "records.parquet")

	if err := WriteParquet(path, []MeasurementRecord{rec}); err != nil {
		t.Fatalf("write: %v", err)
	}
	got, err := ReadParquet(path)
	if err != nil {
		t.Fatalf("read: %v", err)
	}
	if len(got) != 1 {
		t.Fatalf("expected one record, got %d", len(got))
	}
	r := got[0]

	// The embedded record_json round-trips the whole record, including fields with
	// no typed column of their own.
	if r.EngineDisplay != rec.EngineDisplay {
		t.Errorf("engine_display = %q, want %q", r.EngineDisplay, rec.EngineDisplay)
	}
	if r.RecallDefinition != rec.RecallDefinition {
		t.Errorf("recall_definition = %q, want %q", r.RecallDefinition, rec.RecallDefinition)
	}
	if r.NDCGAtK == nil || math.Abs(*r.NDCGAtK-*rec.NDCGAtK) > 1e-12 {
		t.Errorf("ndcg_at_k = %v, want %v", r.NDCGAtK, *rec.NDCGAtK)
	}
	if r.Provenance.ReproduceCmd != rec.Provenance.ReproduceCmd {
		t.Errorf("reproduce_cmd not preserved")
	}
	if len(r.Flags) != 1 || r.Flags[0].Code != "gpu_used" {
		t.Errorf("flags = %+v, want one gpu_used flag", r.Flags)
	}
	if !r.Timestamp.Equal(rec.Timestamp) {
		t.Errorf("timestamp = %v, want %v", r.Timestamp, rec.Timestamp)
	}

	// The typed columns are preserved exactly so columnar queries see the same
	// numbers the JSON does.
	if math.Abs(r.QPS-rec.QPS) > 1e-9 {
		t.Errorf("qps = %v, want %v", r.QPS, rec.QPS)
	}
	if math.Abs(r.RecallAtK-rec.RecallAtK) > 1e-12 {
		t.Errorf("recall_at_k = %v, want %v", r.RecallAtK, rec.RecallAtK)
	}
	if r.IndexSizeBytes != rec.IndexSizeBytes {
		t.Errorf("index_size_bytes = %d, want %d", r.IndexSizeBytes, rec.IndexSizeBytes)
	}

	// The HDR payload survives so latency percentiles stay recomputable after a
	// Parquet round-trip.
	if r.Latency.HDR.Payload != rec.Latency.HDR.Payload {
		t.Errorf("hdr payload not preserved")
	}
	if math.Abs(r.Latency.P99MS-rec.Latency.P99MS) > 1e-9 {
		t.Errorf("p99_ms = %v, want %v", r.Latency.P99MS, rec.Latency.P99MS)
	}
}

func TestToParquetRecordTypedColumns(t *testing.T) {
	rec := parquetRecord(t)
	pr, err := ToParquetRecord(&rec)
	if err != nil {
		t.Fatalf("flatten: %v", err)
	}
	// The disqualified column is the resolved verdict over the flags, not a raw
	// flag, so a downstream query can filter on it directly.
	if pr.Disqualified {
		t.Error("a gpu_used (info) record is not disqualified")
	}
	if pr.P50MS != rec.Latency.P50MS {
		t.Errorf("p50 column = %v, want %v", pr.P50MS, rec.Latency.P50MS)
	}
	if pr.EngineID != "vec" {
		t.Errorf("engine_id column = %q, want vec", pr.EngineID)
	}
}
