package result

import (
	"encoding/json"
	"fmt"
	"io"
	"os"

	"github.com/parquet-go/parquet-go"
)

// ParquetRecord is the flattened, columnar shape of a MeasurementRecord. The
// scalar metrics get native typed columns so an analyst can run a columnar query
// (select engine_id, max(qps) where recall_at_k >= 0.95 group by engine_id) over a
// whole leaderboard without parsing JSON. The open-ended nested objects
// (build_params, effort_knob, latency, provenance) stay as JSON strings because
// Parquet handles wide schemas poorly when every effort-knob shape differs across
// engines. RecordJSON carries the entire record so the round-trip back to
// JSON-lines is lossless; the typed columns are denormalizations of it, never an
// independent source of truth. See bench spec doc 08 section 3.5.
type ParquetRecord struct {
	SchemaVersion string `parquet:"schema_version,dict"`
	RecordID      string `parquet:"record_id"`
	RunID         string `parquet:"run_id,dict"`
	BuildID       string `parquet:"build_id,dict"`
	Timestamp     int64  `parquet:"timestamp,timestamp(nanosecond)"`
	EngineID      string `parquet:"engine_id,dict"`
	DatasetID     string `parquet:"dataset_id,dict"`
	WorkloadID    string `parquet:"workload_id,dict"`

	K           int32 `parquet:"k"`
	ClientCount int32 `parquet:"client_count"`

	EffortJSON     string `parquet:"effort_json"`
	BuildJSON      string `parquet:"build_json"`
	LatencyJSON    string `parquet:"latency_json"`
	ProvenanceJSON string `parquet:"provenance_json"`

	RecallAtK  float64 `parquet:"recall_at_k"`
	QPS        float64 `parquet:"qps"`
	P50MS      float64 `parquet:"p50_ms"`
	P99MS      float64 `parquet:"p99_ms"`
	P999MS     float64 `parquet:"p999_ms"`
	MaxMS      float64 `parquet:"max_ms"`
	BuildTimeS float64 `parquet:"build_time_s"`
	IndexSizeB int64   `parquet:"index_size_bytes"`
	PeakRSSB   int64   `parquet:"query_peak_rss_bytes"`

	HDRPayload   string `parquet:"hdr_payload"`
	Disqualified bool   `parquet:"disqualified"`

	// RecordJSON is the full MeasurementRecord, the field that makes the round-trip
	// lossless. It is not meant for columnar queries; the typed columns above are.
	RecordJSON string `parquet:"record_json"`
}

// ToParquetRecord flattens a MeasurementRecord, denormalizing its scalar metrics
// into typed columns and stashing the nested objects and the whole record as JSON
// strings.
func ToParquetRecord(r *MeasurementRecord) (ParquetRecord, error) {
	full, err := json.Marshal(r)
	if err != nil {
		return ParquetRecord{}, err
	}
	effort, err := json.Marshal(r.EffortKnob)
	if err != nil {
		return ParquetRecord{}, err
	}
	build, err := json.Marshal(r.BuildParams)
	if err != nil {
		return ParquetRecord{}, err
	}
	latency, err := json.Marshal(r.Latency)
	if err != nil {
		return ParquetRecord{}, err
	}
	prov, err := json.Marshal(r.Provenance)
	if err != nil {
		return ParquetRecord{}, err
	}
	return ParquetRecord{
		SchemaVersion:  r.SchemaVersion,
		RecordID:       r.RecordID,
		RunID:          r.RunID,
		BuildID:        r.BuildID,
		Timestamp:      r.Timestamp.UnixNano(),
		EngineID:       r.EngineID,
		DatasetID:      r.DatasetID,
		WorkloadID:     r.WorkloadID,
		K:              int32(r.K),
		ClientCount:    int32(r.ClientCount),
		EffortJSON:     string(effort),
		BuildJSON:      string(build),
		LatencyJSON:    string(latency),
		ProvenanceJSON: string(prov),
		RecallAtK:      r.RecallAtK,
		QPS:            r.QPS,
		P50MS:          r.Latency.P50MS,
		P99MS:          r.Latency.P99MS,
		P999MS:         r.Latency.P999MS,
		MaxMS:          r.Latency.MaxMS,
		BuildTimeS:     r.BuildTimeS,
		IndexSizeB:     r.IndexSizeBytes,
		PeakRSSB:       r.QueryPeakRSSBytes,
		HDRPayload:     r.Latency.HDR.Payload,
		Disqualified:   Disqualifies(r.Flags),
		RecordJSON:     string(full),
	}, nil
}

// FromParquetRecord rebuilds the full MeasurementRecord from the embedded
// record_json, the lossless inverse of ToParquetRecord. The typed columns are not
// consulted: they are denormalizations and the JSON is the source of truth.
func FromParquetRecord(pr ParquetRecord) (*MeasurementRecord, error) {
	var r MeasurementRecord
	if err := json.Unmarshal([]byte(pr.RecordJSON), &r); err != nil {
		return nil, fmt.Errorf("parquet: decode record_json for %s: %w", pr.RecordID, err)
	}
	return &r, nil
}

// WriteParquet writes records to a Parquet file at path, one row per record. The
// JSON-lines file stays the canonical durable format; Parquet is the opt-in
// columnar convenience for large sweeps, derived from it.
func WriteParquet(path string, recs []MeasurementRecord) error {
	f, err := os.Create(path)
	if err != nil {
		return err
	}
	defer f.Close()
	w := parquet.NewGenericWriter[ParquetRecord](f)
	rows := make([]ParquetRecord, 0, len(recs))
	for i := range recs {
		pr, err := ToParquetRecord(&recs[i])
		if err != nil {
			return err
		}
		rows = append(rows, pr)
	}
	if _, err := w.Write(rows); err != nil {
		return err
	}
	return w.Close()
}

// ReadParquet reads a Parquet file written by WriteParquet back into full
// records.
func ReadParquet(path string) ([]MeasurementRecord, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	defer f.Close()
	r := parquet.NewGenericReader[ParquetRecord](f)
	defer r.Close()
	total := r.NumRows()
	rows := make([]ParquetRecord, total)
	read := 0
	for read < len(rows) {
		n, err := r.Read(rows[read:])
		read += n
		if err == io.EOF {
			break
		}
		if err != nil {
			return nil, err
		}
		if n == 0 {
			break
		}
	}
	out := make([]MeasurementRecord, 0, read)
	for i := 0; i < read; i++ {
		rec, err := FromParquetRecord(rows[i])
		if err != nil {
			return nil, err
		}
		out = append(out, *rec)
	}
	return out, nil
}
