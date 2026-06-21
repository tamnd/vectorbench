package result

import (
	"crypto/sha256"
	"encoding/hex"
	"fmt"
	"os"
	"path/filepath"
	"regexp"
	"strconv"

	"github.com/tamnd/vectorbench/dataset"
	"github.com/tamnd/vectorbench/interop/annh5"
	"github.com/tamnd/vectorbench/metrics"
)

// WriteANNBenchmarksHDF5 exports one measurement to an ann-benchmarks-shaped HDF5
// result file at results/{dataset}/{k}/{algo}{suffix}.hdf5 under dir, so the
// published ann-benchmarks plotting and website code can render a vectorbench
// number unchanged. recs[0] supplies the scalar attributes and the latency
// distribution; the remaining records are reserved for the case where raw
// per-query neighbors were retained (not yet, so they are ignored here). It
// returns the written path. See bench spec doc 08 section 4.4.
//
// Two honesty markers are written into the file. best_search_time is QPS-derived
// (1/qps), so a consumer that recomputes 1/best_search_time gets the vectorbench
// QPS exactly, but that QPS is the aggregate, not literally ann-benchmarks's
// single fastest repeat; the attr vectorbench_qps_definition records this. The
// times dataset is synthesized from the HDR histogram (vectorbench keeps the
// histogram, not every per-query time), which plots an identical percentile
// distribution but not the original per-query ordering; the attr
// vectorbench_times_synthesized records this.
func WriteANNBenchmarksHDF5(dir string, recs []MeasurementRecord) (string, error) {
	if len(recs) == 0 {
		return "", fmt.Errorf("annbench: no records to export")
	}
	r0 := recs[0]
	if r0.QPS <= 0 {
		return "", fmt.Errorf("annbench: record %s has non-positive qps %v", r0.RecordID, r0.QPS)
	}

	times, err := synthesizeTimes(r0)
	if err != nil {
		return "", err
	}

	attrs := map[string]any{
		"algo":                          r0.EngineID,
		"name":                          annName(r0),
		"dataset":                       r0.DatasetID,
		"distance":                      annDistance(r0.Distance),
		"count":                         int64(r0.K),
		"build_time":                    r0.BuildTimeS,
		"index_size":                    float64(r0.IndexSizeBytes) / 1024.0,
		"best_search_time":              1.0 / r0.QPS,
		"candidates":                    annCandidates(r0),
		"run_count":                     int64(annRunCount(r0)),
		"batch_mode":                    r0.WorkloadID == "batch",
		"expect_extra":                  false,
		"vectorbench_qps_definition":    "aggregate_qps_not_single_best",
		"vectorbench_times_synthesized": true,
		"vectorbench_recall":            r0.RecallAtK,
		"vectorbench_schema_version":    r0.SchemaVersion,
	}

	datasets := []annh5.Dataset{
		{Name: "times", Shape: []int{len(times)}, Kind: annh5.F32, F32: times},
	}

	path := annPath(dir, r0.DatasetID, r0.K, r0.EngineID, r0.EffortKnob, r0.WorkloadID == "batch")
	if err := annh5.Write(path, attrs, datasets); err != nil {
		return "", err
	}
	return path, nil
}

// synthesizeTimes reconstructs an n_queries-long per-query time series in seconds
// from the record's HDR histogram by sampling it at evenly spaced quantiles. The
// result reproduces the recorded percentile distribution (so every order-
// independent ann-benchmarks aggregate plots identically) without claiming to be
// the original per-query ordering.
func synthesizeTimes(r MeasurementRecord) ([]float32, error) {
	n := r.NQueries
	if n <= 0 {
		n = int(r.Latency.TotalCount)
	}
	if n <= 0 {
		return nil, fmt.Errorf("annbench: record %s has no query count to size the times dataset", r.RecordID)
	}
	hh, err := DecodeHDR(r.Latency.HDR)
	if err != nil {
		return nil, fmt.Errorf("annbench: decode hdr for %s: %w", r.RecordID, err)
	}
	const nsPerS = 1.0 / 1e9
	out := make([]float32, n)
	for i := 0; i < n; i++ {
		q := (float64(i) + 0.5) / float64(n) * 100.0
		out[i] = float32(float64(hh.ValueAtQuantile(q)) * nsPerS)
	}
	return out, nil
}

// annName renders the algorithm-instance label ann-benchmarks shows in legends:
// the engine display name plus a canonical render of the build params and effort
// knob, so two points from the same engine at different settings read apart.
func annName(r MeasurementRecord) string {
	display := r.EngineDisplay
	if display == "" {
		display = r.EngineID
	}
	return fmt.Sprintf("%s(build=%s,query=%s)", display, canonicalJSON(r.BuildParams), canonicalJSON(r.EffortKnob))
}

// annDistance maps a vectorbench distance onto the ann-benchmarks vocabulary.
// vectorbench already reports cosine as angular to stay drop-in, so this is
// mostly identity, with cosine folded to angular defensively.
func annDistance(distance string) string {
	switch distance {
	case "cosine":
		return "angular"
	default:
		return distance
	}
}

// annCandidates reads the average distance-computation count from the record's
// extension map when the adapter reported it, else 0, matching the ann-benchmarks
// candidates attr.
func annCandidates(r MeasurementRecord) float64 {
	for _, key := range []string{"distcomps", "candidates"} {
		if v, ok := r.Extra[key]; ok {
			if f, ok := toFloat(v); ok {
				return f
			}
		}
	}
	return 0
}

// annRunCount reads the query-repeat count from the record's extension map, else
// 1, matching the ann-benchmarks run_count attr.
func annRunCount(r MeasurementRecord) int {
	if v, ok := r.Extra["run_count"]; ok {
		if f, ok := toFloat(v); ok && f >= 1 {
			return int(f)
		}
	}
	return 1
}

func toFloat(v any) (float64, bool) {
	switch n := v.(type) {
	case float64:
		return n, true
	case float32:
		return float64(n), true
	case int:
		return float64(n), true
	case int32:
		return float64(n), true
	case int64:
		return float64(n), true
	default:
		return 0, false
	}
}

// annNonWord collapses each run of non-word characters into a single underscore,
// matching ann-benchmarks's re.sub(r"\W+", "_", ...) on the query-param signature.
var annNonWord = regexp.MustCompile(`[^A-Za-z0-9_]+`)

// annPath builds the ann-benchmarks result path results/{dataset}/{k}/{algo}{suffix}.hdf5.
// The suffix encodes the query params (effort knob) into the filename the same
// way ann-benchmarks does, plus -batch for batch runs.
func annPath(dir, datasetID string, k int, algo string, effort map[string]any, batch bool) string {
	suffix := annNonWord.ReplaceAllString(canonicalJSON(effort), "_")
	name := algo + "_" + suffix
	if batch {
		name += "-batch"
	}
	return filepath.Join(dir, "results", datasetID, strconv.Itoa(k), name+".hdf5")
}

// ReadANNBenchmarksHDF5 ingests one published ann-benchmarks result file into a
// partial MeasurementRecord so a competitor's official numbers can be plotted
// next to a fresh local run. qps is 1/best_search_time, the latency distribution
// is rebuilt by feeding the times dataset into a fresh HDR histogram (the source
// kept the raw times, so the tail is real), and the record is marked
// ingested_annbenchmarks with provenance.source = "annbenchmarks" plus the source
// path and checksum so an ingested number is never mistaken for a local one.
//
// recall_at_k is recomputed from the neighbors dataset against truth when truth is
// supplied (the same recall definition vectorbench uses, so the ingested recall is
// on vectorbench's footing). When the file carries no neighbors dataset (a
// vectorbench-written file omits it) or truth is nil, the vectorbench_recall attr
// is used if present, else recall is left zero and a flag records that it was not
// recomputed. See bench spec doc 08 section 4.5.
func ReadANNBenchmarksHDF5(path string, truth [][]int32) (*MeasurementRecord, error) {
	raw, err := os.ReadFile(path)
	if err != nil {
		return nil, err
	}
	sum := sha256.Sum256(raw)
	checksum := hex.EncodeToString(sum[:])

	f, err := dataset.OpenResultHDF5(path)
	if err != nil {
		return nil, err
	}

	rec := &MeasurementRecord{
		SchemaVersion:    SchemaVersion,
		RecallDefinition: "knn",
		Provenance: Provenance{
			Source:         "annbenchmarks",
			SourcePath:     path,
			SourceChecksum: checksum,
		},
	}
	rec.Flags = append(rec.Flags, NewFlag("ingested_annbenchmarks", "imported from an ann-benchmarks result file on the source's hardware; not a local measurement"))

	if s, ok := f.StringAttr("algo"); ok {
		rec.EngineID = s
	}
	if s, ok := f.StringAttr("name"); ok {
		rec.EngineDisplay = s
	}
	if s, ok := f.StringAttr("dataset"); ok {
		rec.DatasetID = s
	}
	if s, ok := f.StringAttr("distance"); ok {
		rec.Distance = s
	}
	if v, ok := f.NumberAttr("count"); ok {
		rec.K = int(v)
	}
	if v, ok := f.NumberAttr("build_time"); ok {
		rec.BuildTimeS = v
	}
	if v, ok := f.NumberAttr("index_size"); ok {
		rec.IndexSizeBytes = int64(v * 1024.0)
	}
	if v, ok := f.NumberAttr("best_search_time"); ok && v > 0 {
		rec.QPS = 1.0 / v
	}

	times, err := f.Float32Vector("times")
	if err != nil {
		return nil, fmt.Errorf("annbench: read times from %s: %w", path, err)
	}
	rec.NQueries = len(times)
	ld, err := latencyFromTimes(times)
	if err != nil {
		return nil, err
	}
	rec.Latency = ld

	switch {
	case truth != nil && f.HasDataset("neighbors"):
		neighbors, err := f.Int32Matrix("neighbors")
		if err != nil {
			return nil, fmt.Errorf("annbench: read neighbors from %s: %w", path, err)
		}
		rec.RecallAtK = recallFromNeighbors(neighbors, truth, rec.K)
	default:
		if v, ok := f.NumberAttr("vectorbench_recall"); ok {
			rec.RecallAtK = v
		} else {
			rec.Flags = append(rec.Flags, NewFlag("recall_below_floor", "recall not recomputed: source file has no neighbors and no vectorbench_recall attr"))
		}
	}

	if s, ok := f.StringAttr("vectorbench_schema_version"); ok && s != "" {
		rec.Extra = map[string]any{"source_schema_version": s}
	}
	return rec, nil
}

// latencyFromTimes builds a LatencyDistribution from a per-query time series in
// seconds by recording each into a fresh default-range HDR histogram, the inverse
// of synthesizeTimes. The histogram is the source of truth; the scalar
// percentiles are recomputed from it.
func latencyFromTimes(timesS []float32) (LatencyDistribution, error) {
	h := metrics.NewHDR(1_000, 60_000_000_000, 3)
	for _, t := range timesS {
		ns := uint64(float64(t) * 1e9)
		if ns < 1 {
			ns = 1
		}
		h.Record(ns)
	}
	return LatencyFrom(h, false, nil)
}

// recallFromNeighbors recomputes recall@k as the mean over queries of the
// fraction of the k true neighbors the returned list contains, treating -1 as
// padding on both sides. This is the ann-benchmarks recall definition applied on
// vectorbench's own footing.
func recallFromNeighbors(returned, truth [][]int32, k int) float64 {
	n := len(returned)
	if len(truth) < n {
		n = len(truth)
	}
	if n == 0 || k <= 0 {
		return 0
	}
	var sum float64
	for i := 0; i < n; i++ {
		want := map[int32]struct{}{}
		for j := 0; j < k && j < len(truth[i]); j++ {
			if truth[i][j] >= 0 {
				want[truth[i][j]] = struct{}{}
			}
		}
		if len(want) == 0 {
			continue
		}
		hits := 0
		for j := 0; j < k && j < len(returned[i]); j++ {
			if _, ok := want[returned[i][j]]; ok {
				hits++
			}
		}
		sum += float64(hits) / float64(len(want))
	}
	return sum / float64(n)
}
