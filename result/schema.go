// The V1 result schema. A run does not produce "a result"; it produces a set of
// measurement records, each one observation of one engine, configured one way,
// on one dataset, under one workload, at one point on the effort knob. The
// smallest thing the harness writes is one MeasurementRecord; everything larger
// (a curve, a comparison, a leaderboard page) is a deterministic function of a
// set of records plus the metadata that ties them together. See bench spec doc
// 08 sections 1 and 3.
package result

import "time"

// SchemaVersion is the semver of the on-disk V1 result schema. It is bumped per
// the evolution rules in doc 08 section 9: patch for validation-only changes,
// minor for additive fields, major for any removal, rename, retype, or unit
// change.
const SchemaVersion = "1.0.0"

// MeasurementRecord is one observation: one engine, one build, one effort-knob
// value, on one dataset under one workload. It is the line in a records.jsonl
// file and is immutable once written. json tags are the wire names; omitempty is
// used only on genuinely optional fields, never on a measured metric, because an
// omitted metric and a zero metric must stay distinguishable (a missing
// recall_at_k is "not measured", a present 0.0 is "measured zero recall"). For
// nullable numeric metrics the type is a pointer so the zero/absent distinction
// survives marshaling.
type MeasurementRecord struct {
	SchemaVersion string `json:"schema_version"`
	RecordID      string `json:"record_id"`
	RunID         string `json:"run_id"`
	BuildID       string `json:"build_id"`

	Timestamp          time.Time `json:"timestamp"`
	VectorbenchSHA     string    `json:"vectorbench_sha"`
	VectorbenchVersion string    `json:"vectorbench_version"`
	PlanID             string    `json:"plan_id"`
	PlanPath           string    `json:"plan_path"`

	EngineID       string `json:"engine_id"`
	EngineDisplay  string `json:"engine_display"`
	AdapterVersion string `json:"adapter_version"`
	EngineVersion  string `json:"engine_version"`
	EngineDigest   string `json:"engine_digest"`

	DatasetID       string `json:"dataset_id"`
	DatasetChecksum string `json:"dataset_checksum"`
	DatasetN        int64  `json:"dataset_n"`
	DatasetDim      int    `json:"dataset_dim"`
	Distance        string `json:"distance"`

	WorkloadID     string         `json:"workload_id"`
	WorkloadParams map[string]any `json:"workload_params"`

	K           int            `json:"k"`
	BuildParams map[string]any `json:"build_params"`
	EffortKnob  map[string]any `json:"effort_knob"`

	RecallAtK        float64  `json:"recall_at_k"`
	RecallDefinition string   `json:"recall_definition"`
	APAtK            *float64 `json:"ap_at_k,omitempty"`
	NDCGAtK          *float64 `json:"ndcg_at_k,omitempty"`

	QPS         float64 `json:"qps"`
	NQueries    int     `json:"n_queries"`
	ClientCount int     `json:"client_count"`

	Latency LatencyDistribution `json:"latency"`

	BuildTimeS        float64 `json:"build_time_s"`
	IndexSizeBytes    int64   `json:"index_size_bytes"`
	BuildPeakRSSBytes int64   `json:"build_peak_rss_bytes"`
	QueryPeakRSSBytes int64   `json:"query_peak_rss_bytes"`

	RecallOverTime  []RecallSample `json:"recall_over_time,omitempty"`
	CostPerQueryUSD *float64       `json:"cost_per_query_usd,omitempty"`
	CostModelID     string         `json:"cost_model_id,omitempty"`

	Provenance Provenance     `json:"provenance"`
	Flags      []Flag         `json:"flags,omitempty"`
	Failure    *FailureRecord `json:"failure,omitempty"`
	Extra      map[string]any `json:"extra,omitempty"`
}

// LatencyDistribution carries the percentile set the README requires plus the
// serialized HDR histogram that is the source of truth for any percentile. The
// scalar percentile fields are a convenience denormalization recomputed from the
// histogram immediately before serialization, never carried independently, so
// they can never drift from the histogram they summarize. This is the Gil Tene
// discipline: you cannot average percentiles, so you keep the histogram.
type LatencyDistribution struct {
	Unit                         string   `json:"unit"`
	MeanMS                       float64  `json:"mean_ms"`
	P50MS                        float64  `json:"p50_ms"`
	P95MS                        float64  `json:"p95_ms"`
	P99MS                        float64  `json:"p99_ms"`
	P999MS                       float64  `json:"p999_ms"`
	P9999MS                      *float64 `json:"p9999_ms,omitempty"`
	MaxMS                        float64  `json:"max_ms"`
	MinMS                        float64  `json:"min_ms"`
	StddevMS                     float64  `json:"stddev_ms"`
	TotalCount                   int64    `json:"total_count"`
	CoordinatedOmissionCorrected bool     `json:"coordinated_omission_corrected"`
	IntendedRatePerS             *float64 `json:"intended_rate_per_s,omitempty"`
	HDR                          HDRBlob  `json:"hdr"`
}

// HDRBlob is the serialized HdrHistogram (doc 08 section 3.3). The payload starts
// with the literal characters HIST, the base64 prefix the HdrHistogram V2
// compressed cookie produces, which doubles as a cheap format sniff.
type HDRBlob struct {
	Encoding           string `json:"encoding"`
	SignificantDigits  int    `json:"significant_digits"`
	LowestTrackableNS  int64  `json:"lowest_trackable_ns"`
	HighestTrackableNS int64  `json:"highest_trackable_ns"`
	Payload            string `json:"payload"`
}

// RecallSample is one point of a recall-over-time series for streaming
// workloads, where recall is a time series rather than a single number because
// the index mutates under continuous insert/delete while queries run.
type RecallSample struct {
	ElapsedS   float64 `json:"elapsed_s"`
	RecallAtK  float64 `json:"recall_at_k"`
	QPS        float64 `json:"qps"`
	IndexCount int64   `json:"index_count"`
}

// FailureRecord captures a build or query phase that did not complete cleanly. A
// run that crashes is data, not a gap: the harness still writes a record with the
// measured fields null and a populated Failure, so "engine X cannot do workload Y
// at scale Z" is a first-class citable result rather than a silent omission. A
// record with a Failure always also carries a disqualify Flag with a matching
// code, so the two paths never disagree about whether a number counts.
type FailureRecord struct {
	Phase                    string         `json:"phase"` // fetch | build | query | groundtruth
	Kind                     string         `json:"kind"`  // oom | timeout | crash | wrong_result | setup | unsupported
	ExitCode                 int            `json:"exit_code"`
	Signal                   string         `json:"signal,omitempty"`
	Message                  string         `json:"message"`
	WallSecondsBeforeFailure float64        `json:"wall_seconds_before_failure"`
	LogsRef                  string         `json:"logs_ref"`
	PartialProgress          map[string]any `json:"partial_progress,omitempty"`
}

// BuildResult is one index construction, referenced by many records. The build
// cost is shared across the records that came from the same index, so the build
// fields are denormalized onto every record but the build is physically executed
// once.
type BuildResult struct {
	BuildID           string         `json:"build_id"`
	EngineID          string         `json:"engine_id"`
	DatasetID         string         `json:"dataset_id"`
	WorkloadID        string         `json:"workload_id"`
	BuildParams       map[string]any `json:"build_params"`
	BuildTimeS        float64        `json:"build_time_s"`
	IndexSizeBytes    int64          `json:"index_size_bytes"`
	BuildPeakRSSBytes int64          `json:"build_peak_rss_bytes"`
	StartedAt         time.Time      `json:"started_at"`
	FinishedAt        time.Time      `json:"finished_at"`
	Failure           *FailureRecord `json:"failure,omitempty"`
}

// RunResult is the rolled-up summary of one vectorbench run invocation: the plan,
// the environment, the lockfile reference, the git SHA, and the set of builds and
// derived curves. One run is one records.jsonl file plus one summary.json. The
// summary holds the run-level metadata once (not denormalized per record) and
// references the jsonl for the full records.
type RunResult struct {
	SchemaVersion string `json:"schema_version"`
	RunID         string `json:"run_id"`

	StartedAt  time.Time `json:"started_at"`
	FinishedAt time.Time `json:"finished_at"`

	VectorbenchSHA     string `json:"vectorbench_sha"`
	VectorbenchVersion string `json:"vectorbench_version"`
	PlanID             string `json:"plan_id"`
	PlanPath           string `json:"plan_path"`
	PlanInline         any    `json:"plan_inline"`
	LockfileDigest     string `json:"lockfile_digest"`
	LockfilePath       string `json:"lockfile_path"`

	Environment EnvironmentBlock `json:"environment"`

	Builds []BuildResult `json:"builds"`
	Curves []ParetoCurve `json:"curves"`

	RecordsRef   string `json:"records_ref"`
	RecordCount  int    `json:"record_count"`
	FailureCount int    `json:"failure_count"`

	Flags []Flag `json:"flags,omitempty"`
}
