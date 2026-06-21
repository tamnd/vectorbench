package result

import (
	"path/filepath"
	"testing"
	"time"

	"github.com/tamnd/vectorbench/metrics"
)

// validRecord builds a schema-valid record for the writer and validator tests.
func validRecord(t *testing.T) *MeasurementRecord {
	t.Helper()
	h := metrics.NewHDR(1_000, 60_000_000_000, 3)
	for i := 0; i < 500; i++ {
		h.Record(1_000_000)
	}
	ld, err := LatencyFrom(h, false, nil)
	if err != nil {
		t.Fatal(err)
	}
	runID, _ := NewRunID()
	bp := map[string]any{"M": 16, "efConstruction": 200}
	bid := BuildID("vec", "0.3.1", "sift-128-euclidean", "sha256:abc", bp, "static-ann")
	ek := map[string]any{"ef_search": 64}
	return &MeasurementRecord{
		SchemaVersion:    SchemaVersion,
		RecordID:         RecordID(bid, ek, runID),
		RunID:            runID,
		BuildID:          bid,
		Timestamp:        time.Date(2026, 6, 21, 9, 14, 55, 0, time.UTC),
		VectorbenchSHA:   "3f9c1ab47e02d9c6a51b0f8e7d4c2a1b6e5f0d3c",
		EngineID:         "vec",
		EngineDisplay:    "vec (HNSW)",
		DatasetID:        "sift-128-euclidean",
		DatasetChecksum:  "sha256:abc",
		DatasetN:         1000000,
		DatasetDim:       128,
		Distance:         "euclidean",
		WorkloadID:       "static-ann",
		K:                10,
		BuildParams:      bp,
		EffortKnob:       ek,
		RecallAtK:        0.9612,
		RecallDefinition: "knn",
		QPS:              13840.5,
		NQueries:         500,
		ClientCount:      16,
		Latency:          ld,
		Provenance:       Provenance{ReproduceCmd: "vectorbench run --only ef_search=64"},
	}
}

func TestValidateAcceptsGoodRecord(t *testing.T) {
	if err := validRecord(t).Validate(); err != nil {
		t.Fatalf("a well-formed record should validate: %v", err)
	}
}

func TestValidateRejectsBadDistanceAndRecall(t *testing.T) {
	r := validRecord(t)
	r.Distance = "manhattan" // not in the enum
	if err := r.Validate(); err == nil {
		t.Error("an out-of-enum distance must fail validation")
	}
	r = validRecord(t)
	r.RecallAtK = 1.5 // above 1.0
	if err := r.Validate(); err == nil {
		t.Error("recall above 1.0 must fail validation")
	}
}

func TestValidateRejectsBadRecordID(t *testing.T) {
	r := validRecord(t)
	r.RecordID = "not-16-hex"
	if err := r.Validate(); err == nil {
		t.Error("a record id that is not 16 hex chars must fail")
	}
}

func TestValidateEnforcesFailureFlagAgreement(t *testing.T) {
	r := validRecord(t)
	r.Failure = &FailureRecord{Phase: "build", Kind: "oom", Message: "killed"}
	if err := r.Validate(); err == nil {
		t.Error("a failure without a disqualify flag must be rejected")
	}
	r.Flags = []Flag{NewFlag("oom_killed", "killed")}
	if err := r.Validate(); err != nil {
		t.Errorf("a failure with its disqualify flag should validate: %v", err)
	}
}

func TestWriterRoundTrip(t *testing.T) {
	dir := t.TempDir()
	path := filepath.Join(dir, "records.jsonl")
	w, err := NewRecordWriter(path, 1)
	if err != nil {
		t.Fatal(err)
	}
	r1 := validRecord(t)
	r2 := validRecord(t)
	r2.EffortKnob = map[string]any{"ef_search": 128}
	r2.RecordID = RecordID(r2.BuildID, r2.EffortKnob, r2.RunID)
	for _, r := range []*MeasurementRecord{r1, r2} {
		if err := w.Append(r); err != nil {
			t.Fatal(err)
		}
	}
	if err := w.Close(); err != nil {
		t.Fatal(err)
	}
	got, err := ReadRecords(path)
	if err != nil {
		t.Fatal(err)
	}
	if len(got) != 2 {
		t.Fatalf("read %d records, want 2", len(got))
	}
	if got[0].RecordID != r1.RecordID || got[1].EffortKnob["ef_search"].(float64) != 128 {
		t.Errorf("round-trip mismatch: %+v", got)
	}
	// The HDR payload survives the round-trip and still decodes.
	if _, err := DecodeHDR(got[0].Latency.HDR); err != nil {
		t.Errorf("HDR payload did not survive round-trip: %v", err)
	}
}

func TestWriterRejectsInvalidRecord(t *testing.T) {
	dir := t.TempDir()
	w, err := NewRecordWriter(filepath.Join(dir, "r.jsonl"), 1)
	if err != nil {
		t.Fatal(err)
	}
	defer w.Close()
	bad := validRecord(t)
	bad.Distance = "manhattan"
	if err := w.Append(bad); err == nil {
		t.Error("the writer must refuse an invalid record before it reaches disk")
	}
}
