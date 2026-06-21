package result

import (
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"sort"
	"strings"
)

// VDBBench result JSON shape, the subset vectorbench maps to and from. The field
// names match vectordb_bench/models.py so a file written here is read by
// VectorDBBench tooling and a file VectorDBBench wrote is read here. See bench
// spec doc 08 section 5.1.
type VDBBenchResult struct {
	RunID     string             `json:"run_id"`
	TaskLabel string             `json:"task_label"`
	Results   []VDBBenchCaseResult `json:"results"`
}

// VDBBenchCaseResult is one case: its metric block and the task configuration
// that produced it.
type VDBBenchCaseResult struct {
	Metrics    VDBBenchMetrics    `json:"metrics"`
	TaskConfig VDBBenchTaskConfig `json:"task_config"`
}

// VDBBenchMetrics is the point-first metric block. Latencies are in SECONDS here,
// while vectorbench percentile fields are in milliseconds; the converter
// multiplies and divides by 1000 and the unit gap is asserted in the tests
// because it is the single most likely place to introduce a bug.
type VDBBenchMetrics struct {
	MaxLoadCount       int       `json:"max_load_count"`
	LoadDuration       float64   `json:"load_duration"`
	QPS                float64   `json:"qps"`
	SerialLatencyP99   float64   `json:"serial_latency_p99"`
	Recall             float64   `json:"recall"`
	NDCG               float64   `json:"ndcg"`
	ConcNumList        []int     `json:"conc_num_list"`
	ConcQPSList        []float64 `json:"conc_qps_list"`
	ConcLatencyP99List []float64 `json:"conc_latency_p99_list"`
	ConcLatencyAvgList []float64 `json:"conc_latency_avg_list"`
}

// VDBBenchTaskConfig is the database and case configuration for one case.
type VDBBenchTaskConfig struct {
	DB           string             `json:"db"`
	DBCaseConfig map[string]any     `json:"db_case_config"`
	CaseConfig   VDBBenchCaseConfig `json:"case_config"`
	Stages       []string           `json:"stages,omitempty"`
}

// VDBBenchCaseConfig carries the case id, k, and the concurrency sweep.
type VDBBenchCaseConfig struct {
	CaseID                  int                 `json:"case_id"`
	K                       int                 `json:"k"`
	ConcurrencySearchConfig VDBBenchConcurrency `json:"concurrency_search_config"`
}

// VDBBenchConcurrency is the concurrency sweep: the client levels and the
// per-level time window.
type VDBBenchConcurrency struct {
	NumConcurrency      []int `json:"num_concurrency"`
	ConcurrencyDuration int   `json:"concurrency_duration"`
}

// secPerMS converts a millisecond figure to seconds, the VDBBench unit.
const secPerMS = 1.0 / 1000.0

// ToVDBBench maps a set of vectorbench records to a VDBBench result, one case per
// index configuration (build plus effort knob). The per-client-count records in a
// group fill the concurrency lists; the client_count == 1 record supplies the
// serial recall, p99, and nDCG; the headline qps is the best sustained level, the
// way current VDBBench reports it. The mapping is lossy by design: VDBBench has no
// field for the HDR histogram, so everything but p99 and mean is dropped, and the
// vectorbench record stays the lossless original. See bench spec doc 08 section
// 5.2.
func ToVDBBench(recs []MeasurementRecord, runID string) *VDBBenchResult {
	type group struct {
		key   string
		recs  []MeasurementRecord
	}
	var order []string
	byKey := map[string]*group{}
	for _, r := range recs {
		if r.Failure != nil {
			continue // a failed case is a FailureRecord, never a synthetic VDBBench score
		}
		key := r.BuildID + "\x00" + canonicalJSON(r.EffortKnob)
		g, ok := byKey[key]
		if !ok {
			g = &group{key: key}
			byKey[key] = g
			order = append(order, key)
		}
		g.recs = append(g.recs, r)
	}

	tr := &VDBBenchResult{RunID: runID, TaskLabel: runID}
	for _, key := range order {
		g := byKey[key]
		sort.Slice(g.recs, func(i, j int) bool { return g.recs[i].ClientCount < g.recs[j].ClientCount })

		var m VDBBenchMetrics
		var bestQPS float64
		for _, r := range g.recs {
			m.ConcNumList = append(m.ConcNumList, r.ClientCount)
			m.ConcQPSList = append(m.ConcQPSList, r.QPS)
			m.ConcLatencyP99List = append(m.ConcLatencyP99List, r.Latency.P99MS*secPerMS)
			m.ConcLatencyAvgList = append(m.ConcLatencyAvgList, r.Latency.MeanMS*secPerMS)
			if r.QPS > bestQPS {
				bestQPS = r.QPS
			}
		}
		serial := serialRecord(g.recs)
		m.QPS = bestQPS
		m.Recall = serial.RecallAtK
		if serial.NDCGAtK != nil {
			m.NDCG = *serial.NDCGAtK
		}
		m.SerialLatencyP99 = serial.Latency.P99MS * secPerMS
		m.LoadDuration = serial.BuildTimeS
		m.MaxLoadCount = int(serial.DatasetN)

		db := serial.EngineDisplay
		if db == "" {
			db = serial.EngineID
		}
		tr.Results = append(tr.Results, VDBBenchCaseResult{
			Metrics: m,
			TaskConfig: VDBBenchTaskConfig{
				DB:           db,
				DBCaseConfig: mergeParams(serial.BuildParams, serial.EffortKnob, serial.Distance),
				CaseConfig: VDBBenchCaseConfig{
					K: serial.K,
					ConcurrencySearchConfig: VDBBenchConcurrency{
						NumConcurrency: m.ConcNumList,
					},
				},
			},
		})
	}
	return tr
}

// serialRecord returns the client_count == 1 record in a group, or the lowest
// client_count record if no serial record exists, the natural source for the
// single-client headline figures.
func serialRecord(recs []MeasurementRecord) MeasurementRecord {
	best := recs[0]
	for _, r := range recs {
		if r.ClientCount == 1 {
			return r
		}
		if r.ClientCount < best.ClientCount {
			best = r
		}
	}
	return best
}

// mergeParams folds build params, effort knob, and the metric type into the one
// db_case_config map VDBBench keeps, the inverse of how FromVDBBench reads it.
func mergeParams(build, effort map[string]any, distance string) map[string]any {
	out := map[string]any{}
	for k, v := range build {
		out[k] = v
	}
	for k, v := range effort {
		out[k] = v
	}
	if mt := vdbbenchMetricType(distance); mt != "" {
		out["metric_type"] = mt
	}
	return out
}

// WriteVDBBench marshals a VDBBench result to path, indented for readability.
func WriteVDBBench(path string, tr *VDBBenchResult) error {
	if err := os.MkdirAll(filepath.Dir(path), 0o755); err != nil {
		return err
	}
	b, err := json.MarshalIndent(tr, "", "  ")
	if err != nil {
		return err
	}
	b = append(b, '\n')
	return os.WriteFile(path, b, 0o644)
}

// FromVDBBench reconstructs partial records from a VDBBench result_*.json file,
// one record per concurrency level. Because VDBBench ships no histogram, each
// record's HDR is empty and carries latency_partial_vdbbench, and because its
// recall is against the source's own ground truth with no returned ids to
// recompute from, the record carries nonstandard_groundtruth so the imported
// recall is context, never frontier-defining. The headline qps and the window are
// kept in extra. See bench spec doc 08 section 5.3.
func FromVDBBench(path string) ([]MeasurementRecord, error) {
	raw, err := os.ReadFile(path)
	if err != nil {
		return nil, err
	}
	sum := sha256.Sum256(raw)
	checksum := hex.EncodeToString(sum[:])

	var tr VDBBenchResult
	if err := json.Unmarshal(raw, &tr); err != nil {
		return nil, fmt.Errorf("vdbbench: parse %s: %w", path, err)
	}

	var out []MeasurementRecord
	for _, cr := range tr.Results {
		m := cr.Metrics
		distance := distanceFromVDBBench(metricType(cr.TaskConfig.DBCaseConfig))
		for i, conc := range m.ConcNumList {
			rec := MeasurementRecord{
				SchemaVersion:    SchemaVersion,
				RunID:            tr.RunID,
				EngineID:         slug(cr.TaskConfig.DB),
				EngineDisplay:    cr.TaskConfig.DB,
				DatasetID:        "",
				Distance:         distance,
				WorkloadID:       "static-ann",
				K:                cr.TaskConfig.CaseConfig.K,
				BuildParams:      cr.TaskConfig.DBCaseConfig,
				ClientCount:      conc,
				QPS:              at(m.ConcQPSList, i),
				RecallAtK:        m.Recall,
				RecallDefinition: "knn",
				BuildTimeS:       m.LoadDuration,
				Latency: LatencyDistribution{
					Unit:   "nanoseconds",
					P99MS:  at(m.ConcLatencyP99List, i) * 1000.0,
					MeanMS: at(m.ConcLatencyAvgList, i) * 1000.0,
				},
				Provenance: Provenance{
					Source:         "vdbbench",
					SourcePath:     path,
					SourceChecksum: checksum,
				},
				Extra: map[string]any{
					"vdbbench_headline_qps": m.QPS,
					"vdbbench_window_s":     cr.TaskConfig.CaseConfig.ConcurrencySearchConfig.ConcurrencyDuration,
				},
			}
			if m.NDCG != 0 {
				n := m.NDCG
				rec.NDCGAtK = &n
			}
			rec.Flags = append(rec.Flags,
				NewFlag("latency_partial_vdbbench", "only p99 and mean available from VDBBench source"),
				NewFlag("nonstandard_groundtruth", "recall is the source's own; no returned ids to recompute, so it is advisory"),
			)
			out = append(out, rec)
		}
	}
	return out, nil
}

func at(s []float64, i int) float64 {
	if i < len(s) {
		return s[i]
	}
	return 0
}

// metricType pulls the metric_type string out of a db_case_config map.
func metricType(cfg map[string]any) string {
	if v, ok := cfg["metric_type"]; ok {
		if s, ok := v.(string); ok {
			return s
		}
	}
	return ""
}

// distanceFromVDBBench maps a VDBBench metric_type onto the vectorbench distance
// vocabulary.
func distanceFromVDBBench(metricType string) string {
	switch strings.ToUpper(metricType) {
	case "COSINE":
		return "angular"
	case "L2", "EUCLIDEAN":
		return "euclidean"
	case "IP", "INNER_PRODUCT", "DOT":
		return "dot"
	case "HAMMING":
		return "hamming"
	case "":
		return ""
	default:
		return strings.ToLower(metricType)
	}
}

// vdbbenchMetricType is the inverse of distanceFromVDBBench for the export path.
func vdbbenchMetricType(distance string) string {
	switch distance {
	case "angular", "cosine":
		return "COSINE"
	case "euclidean", "l2":
		return "L2"
	case "dot", "ip":
		return "IP"
	case "hamming":
		return "HAMMING"
	default:
		return ""
	}
}

// slug lowercases a display name and turns spaces into hyphens for use as an
// engine id.
func slug(s string) string {
	return strings.ReplaceAll(strings.ToLower(strings.TrimSpace(s)), " ", "-")
}
