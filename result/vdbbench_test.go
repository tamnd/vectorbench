package result

import (
	"math"
	"path/filepath"
	"testing"
)

// vdbRecord builds one concurrency-level record with the given client count and
// latencies in milliseconds.
func vdbRecord(clientCount int, qps, p99ms, meanms float64) MeasurementRecord {
	return MeasurementRecord{
		SchemaVersion: SchemaVersion,
		BuildID:       "build-1",
		EngineID:      "milvus",
		EngineDisplay: "Milvus",
		DatasetID:     "glove-100-angular",
		DatasetN:      1183514,
		Distance:      "angular",
		WorkloadID:    "static-ann",
		K:             10,
		BuildParams:   map[string]any{"M": 16},
		EffortKnob:    map[string]any{"ef": 64},
		ClientCount:   clientCount,
		QPS:           qps,
		RecallAtK:     0.94,
		Latency:       LatencyDistribution{Unit: "nanoseconds", P99MS: p99ms, MeanMS: meanms},
	}
}

func TestToVDBBenchUnitsAreSeconds(t *testing.T) {
	recs := []MeasurementRecord{
		vdbRecord(1, 95.8, 15.4, 10.3),
		vdbRecord(10, 410.2, 31.0, 21.0),
		vdbRecord(50, 902.7, 72.0, 48.0),
	}
	tr := ToVDBBench(recs, "run-xyz")
	if len(tr.Results) != 1 {
		t.Fatalf("expected one case, got %d", len(tr.Results))
	}
	m := tr.Results[0].Metrics
	// vectorbench keeps milliseconds; VDBBench wants seconds, so p99 15.4 ms must
	// land as 0.0154 s. This is the assertion that guards the unit conversion.
	if math.Abs(m.ConcLatencyP99List[0]-0.0154) > 1e-9 {
		t.Errorf("conc p99[0] = %v s, want 0.0154 s", m.ConcLatencyP99List[0])
	}
	if math.Abs(m.SerialLatencyP99-0.0154) > 1e-9 {
		t.Errorf("serial p99 = %v s, want 0.0154 s", m.SerialLatencyP99)
	}
	if math.Abs(m.ConcLatencyAvgList[2]-0.048) > 1e-9 {
		t.Errorf("conc avg[2] = %v s, want 0.048 s", m.ConcLatencyAvgList[2])
	}
	// Headline QPS is the best sustained level.
	if math.Abs(m.QPS-902.7) > 1e-9 {
		t.Errorf("headline qps = %v, want 902.7", m.QPS)
	}
	// The concurrency levels carry through in ascending order.
	want := []int{1, 10, 50}
	for i := range want {
		if m.ConcNumList[i] != want[i] {
			t.Errorf("conc_num[%d] = %d, want %d", i, m.ConcNumList[i], want[i])
		}
	}
	if m.MaxLoadCount != 1183514 {
		t.Errorf("max_load_count = %d, want 1183514", m.MaxLoadCount)
	}
	if tr.Results[0].TaskConfig.DBCaseConfig["metric_type"] != "COSINE" {
		t.Errorf("metric_type = %v, want COSINE", tr.Results[0].TaskConfig.DBCaseConfig["metric_type"])
	}
}

func TestVDBBenchRoundTripUnits(t *testing.T) {
	recs := []MeasurementRecord{
		vdbRecord(1, 95.8, 15.4, 10.3),
		vdbRecord(10, 410.2, 31.0, 21.0),
	}
	tr := ToVDBBench(recs, "run-xyz")
	dir := t.TempDir()
	path := filepath.Join(dir, "result_123_runxyz.json")
	if err := WriteVDBBench(path, tr); err != nil {
		t.Fatalf("write: %v", err)
	}

	got, err := FromVDBBench(path)
	if err != nil {
		t.Fatalf("read: %v", err)
	}
	if len(got) != 2 {
		t.Fatalf("expected two records (one per concurrency level), got %d", len(got))
	}

	byConc := map[int]MeasurementRecord{}
	for _, r := range got {
		byConc[r.ClientCount] = r
	}
	// 15.4 ms -> 0.0154 s on write -> 15.4 ms on read: the multiply/divide by 1000
	// is symmetric.
	if r := byConc[1]; math.Abs(r.Latency.P99MS-15.4) > 1e-6 {
		t.Errorf("read p99_ms = %v, want 15.4", r.Latency.P99MS)
	}
	if r := byConc[10]; math.Abs(r.Latency.MeanMS-21.0) > 1e-6 {
		t.Errorf("read mean_ms = %v, want 21.0", r.Latency.MeanMS)
	}
	if r := byConc[1]; math.Abs(r.QPS-95.8) > 1e-6 {
		t.Errorf("read qps = %v, want 95.8", r.QPS)
	}

	// The import is marked partial and non-frontier-defining, and tagged with its
	// source so it can never pass as a native measurement.
	r := byConc[1]
	if !hasFlag(r.Flags, "latency_partial_vdbbench") {
		t.Error("missing latency_partial_vdbbench flag")
	}
	if !hasFlag(r.Flags, "nonstandard_groundtruth") {
		t.Error("missing nonstandard_groundtruth flag")
	}
	if !Disqualifies(r.Flags) {
		t.Error("a VDBBench import must not define the frontier")
	}
	if r.Provenance.Source != "vdbbench" {
		t.Errorf("provenance.source = %q, want vdbbench", r.Provenance.Source)
	}
	if r.Distance != "angular" {
		t.Errorf("distance = %q, want angular", r.Distance)
	}
	if hq, ok := r.Extra["vdbbench_headline_qps"].(float64); !ok || math.Abs(hq-410.2) > 1e-6 {
		t.Errorf("extra vdbbench_headline_qps = %v, want 410.2", r.Extra["vdbbench_headline_qps"])
	}
}
