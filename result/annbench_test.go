package result

import (
	"math"
	"path/filepath"
	"strings"
	"testing"

	"github.com/tamnd/vectorbench/metrics"
)

// annRecord builds a record with a real HDR histogram so the latency round-trip
// exercises genuine percentiles, not a placeholder.
func annRecord(t *testing.T) MeasurementRecord {
	t.Helper()
	h := metrics.NewHDR(1_000, 60_000_000_000, 3)
	// 1000 queries spread from ~0.5ms to ~5ms.
	for i := 0; i < 1000; i++ {
		ns := uint64(500_000 + i*4_500)
		h.Record(ns)
	}
	ld, err := LatencyFrom(h, false, nil)
	if err != nil {
		t.Fatalf("latency: %v", err)
	}
	return MeasurementRecord{
		SchemaVersion:    SchemaVersion,
		RecordID:         "rec-1",
		RunID:            "run-1",
		BuildID:          "build-1",
		EngineID:         "vec",
		EngineDisplay:    "vec (HNSW)",
		DatasetID:        "glove-100-angular",
		Distance:         "angular",
		WorkloadID:       "static-ann",
		K:                10,
		BuildParams:      map[string]any{"M": 16, "efConstruction": 200},
		EffortKnob:       map[string]any{"ef_search": 64},
		RecallAtK:        0.973,
		RecallDefinition: "knn",
		QPS:              4200.5,
		NQueries:         1000,
		ClientCount:      1,
		Latency:          ld,
		BuildTimeS:       12.5,
		IndexSizeBytes:   131072,
		Extra:            map[string]any{"run_count": 3, "distcomps": 1850.0},
	}
}

func TestANNBenchmarksRoundTrip(t *testing.T) {
	rec := annRecord(t)
	dir := t.TempDir()

	path, err := WriteANNBenchmarksHDF5(dir, []MeasurementRecord{rec})
	if err != nil {
		t.Fatalf("write: %v", err)
	}

	// Path follows results/{dataset}/{k}/{algo}{suffix}.hdf5.
	wantPrefix := filepath.Join(dir, "results", "glove-100-angular", "10", "vec_")
	if !strings.HasPrefix(path, wantPrefix) {
		t.Errorf("path = %q, want prefix %q", path, wantPrefix)
	}
	if !strings.HasSuffix(path, ".hdf5") {
		t.Errorf("path = %q, want .hdf5 suffix", path)
	}

	got, err := ReadANNBenchmarksHDF5(path, nil)
	if err != nil {
		t.Fatalf("read: %v", err)
	}

	if got.EngineID != "vec" {
		t.Errorf("engine_id = %q, want vec", got.EngineID)
	}
	if got.DatasetID != "glove-100-angular" {
		t.Errorf("dataset_id = %q, want glove-100-angular", got.DatasetID)
	}
	if got.Distance != "angular" {
		t.Errorf("distance = %q, want angular", got.Distance)
	}
	if got.K != 10 {
		t.Errorf("k = %d, want 10", got.K)
	}
	// best_search_time is 1/qps, so qps recomputes back to the original within
	// float rounding.
	if math.Abs(got.QPS-rec.QPS)/rec.QPS > 1e-6 {
		t.Errorf("qps = %v, want ~%v", got.QPS, rec.QPS)
	}
	if math.Abs(got.BuildTimeS-rec.BuildTimeS) > 1e-6 {
		t.Errorf("build_time_s = %v, want %v", got.BuildTimeS, rec.BuildTimeS)
	}
	if got.IndexSizeBytes != rec.IndexSizeBytes {
		t.Errorf("index_size_bytes = %d, want %d", got.IndexSizeBytes, rec.IndexSizeBytes)
	}
	// Recall has no neighbors dataset to recompute from, so it comes back from the
	// vectorbench_recall attr.
	if math.Abs(got.RecallAtK-rec.RecallAtK) > 1e-6 {
		t.Errorf("recall_at_k = %v, want %v", got.RecallAtK, rec.RecallAtK)
	}
	if got.NQueries != rec.NQueries {
		t.Errorf("n_queries = %d, want %d", got.NQueries, rec.NQueries)
	}

	// The ingest is marked so it can never pass as a local measurement.
	if got.Provenance.Source != "annbenchmarks" {
		t.Errorf("provenance.source = %q, want annbenchmarks", got.Provenance.Source)
	}
	if got.Provenance.SourceChecksum == "" {
		t.Error("provenance.source_checksum is empty")
	}
	if !hasFlag(got.Flags, "ingested_annbenchmarks") {
		t.Error("missing ingested_annbenchmarks flag")
	}

	// The synthesized times reproduce the percentile distribution: p50 of the
	// rebuilt latency is within HDR precision of the original.
	wantP50 := rec.Latency.P50MS
	if rel := math.Abs(got.Latency.P50MS-wantP50) / wantP50; rel > 0.02 {
		t.Errorf("p50 round-trip = %v ms, want ~%v ms (rel %v)", got.Latency.P50MS, wantP50, rel)
	}
	wantP99 := rec.Latency.P99MS
	if rel := math.Abs(got.Latency.P99MS-wantP99) / wantP99; rel > 0.02 {
		t.Errorf("p99 round-trip = %v ms, want ~%v ms (rel %v)", got.Latency.P99MS, wantP99, rel)
	}
}

func TestANNBenchmarksRecallFromNeighbors(t *testing.T) {
	// Two queries, k=2. Returned lists hit one of two true neighbors each, so
	// recall is 0.5.
	returned := [][]int32{{1, 9}, {3, 8}}
	truth := [][]int32{{1, 2}, {3, 4}}
	if got := recallFromNeighbors(returned, truth, 2); math.Abs(got-0.5) > 1e-9 {
		t.Errorf("recall = %v, want 0.5", got)
	}
	// Padding (-1) in truth shrinks the denominator to the real neighbor count.
	returned2 := [][]int32{{5, -1}}
	truth2 := [][]int32{{5, -1}}
	if got := recallFromNeighbors(returned2, truth2, 2); math.Abs(got-1.0) > 1e-9 {
		t.Errorf("recall with padding = %v, want 1.0", got)
	}
}

func hasFlag(flags []Flag, code string) bool {
	for _, f := range flags {
		if f.Code == code {
			return true
		}
	}
	return false
}
