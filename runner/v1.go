package runner

import (
	"fmt"
	"strings"
	"time"

	"github.com/tamnd/vectorbench/dataset"
	"github.com/tamnd/vectorbench/groundtruth"
	"github.com/tamnd/vectorbench/metrics"
	"github.com/tamnd/vectorbench/result"
	"github.com/tamnd/vectorbench/spi"
)

// v1Workload is the workload id the static-ANN sweep writes into V1 records. The
// V0 record calls the same workload "static"; the V1 schema wants a stable
// workload_id that is part of the build hash, and "static-ann" is the name doc 08
// uses for the recall-vs-QPS sweep on a fixed index.
const v1Workload = "static-ann"

// distanceForV1 maps a dataset metric name onto the V1 distance enum
// (euclidean | angular | dot | hamming). The V1 schema uses the ann-benchmarks
// vocabulary, so cosine is reported as angular and inner product as dot. An
// unknown metric is reported verbatim so schema validation rejects it loudly
// rather than the runner guessing.
func distanceForV1(metric string) string {
	switch metric {
	case "l2", "euclidean":
		return "euclidean"
	case "cosine", "angular":
		return "angular"
	case "ip", "inner", "dot":
		return "dot"
	case "hamming":
		return "hamming"
	default:
		return metric
	}
}

// cellV1 carries the per-run facts the V1 record builder needs that are not on
// the Cell: the timed build cost, the index footprint, the peak RSS, and the
// stamping clock. It keeps buildV1Records from taking a dozen positional args.
type cellV1 struct {
	buildMs   float64
	indexBytes int64
	peakRSSMB float64
	stampedAt time.Time
}

// buildV1Records lifts one cell's sweep into the V1 MeasurementRecord set: one
// record per effort level, each carrying the full HDR latency distribution from
// that level's histogram rather than only the scalar percentiles the V0 Point
// keeps. The build id is computed once (it does not vary across effort), and each
// record's id folds in the effort knob and the run id so re-running a point in a
// new run is a new observation, not an overwrite. Records that cannot serialize
// their histogram are dropped with a returned error rather than written half
// formed.
func buildV1Records(eng spi.Engine, d *dataset.Data, _ *groundtruth.Truth, cell Cell, hists []*metrics.Histogram, sums []metrics.Summary, runID string, tool result.ToolInfo, meta cellV1) ([]result.MeasurementRecord, error) {
	buildParams := map[string]any(cell.BuildParams)
	buildID := result.BuildID(eng.Name(), "", d.Name, d.Checksum, buildParams, v1Workload)
	distance := distanceForV1(d.Metric)
	clientCount := cell.Concurrency
	if clientCount < 1 {
		clientCount = 1
	}
	indexBytes := meta.indexBytes
	peakRSSBytes := int64(meta.peakRSSMB * 1024 * 1024)

	out := make([]result.MeasurementRecord, 0, len(hists))
	for level := range hists {
		effort := map[string]any(cell.EffortGrid[level])
		ld, err := result.LatencyFrom(hists[level], false, nil)
		if err != nil {
			return nil, fmt.Errorf("v1 latency for effort level %d: %w", level, err)
		}
		sum := sums[level]
		rec := result.MeasurementRecord{
			SchemaVersion:  result.SchemaVersion,
			RecordID:       result.RecordID(buildID, effort, runID),
			RunID:          runID,
			BuildID:        buildID,
			Timestamp:      meta.stampedAt,
			VectorbenchSHA: tool.Commit,
			VectorbenchVersion: tool.Version,
			EngineID:       eng.Name(),
			EngineDisplay:  eng.Name(),
			DatasetID:      d.Name,
			DatasetChecksum: d.Checksum,
			DatasetN:       int64(d.Count),
			DatasetDim:     d.Dim,
			Distance:       distance,
			WorkloadID:     v1Workload,
			K:              cell.K,
			BuildParams:    buildParams,
			EffortKnob:     effort,
			RecallAtK:      sum.Recall,
			RecallDefinition: "knn",
			QPS:            sum.QPS,
			NQueries:       sum.Queries,
			ClientCount:    clientCount,
			Latency:        ld,
			BuildTimeS:     meta.buildMs / 1000.0,
			IndexSizeBytes: indexBytes,
			QueryPeakRSSBytes: peakRSSBytes,
			Provenance: result.Provenance{
				ReproduceCmd: reproduceCmd(eng.Name(), d.Name, cell.K, effort),
			},
		}
		if d.Synthetic {
			// Synthetic ground truth is exact, so this is a comparability caveat, not a
			// disqualification: the curve is real, it just cannot be lined up against
			// published numbers on a named dataset.
			rec.Flags = append(rec.Flags, result.NewFlag("synthetic_dataset", "dataset is synthetic; numbers are not comparable to published runs on named datasets"))
		}
		out = append(out, rec)
	}
	return out, nil
}

// reproduceCmd renders the literal invocation that regenerates one record: the
// engine, the dataset, k, and the effort knob narrowed to the single swept point.
// It is a best-effort string for the provenance block, not a parsed contract.
func reproduceCmd(engine, datasetName string, k int, effort map[string]any) string {
	var b strings.Builder
	fmt.Fprintf(&b, "vectorbench run --engine %s --dataset %s --k %d", engine, datasetName, k)
	keys := make([]string, 0, len(effort))
	for key := range effort {
		keys = append(keys, key)
	}
	sortStrings(keys)
	for _, key := range keys {
		fmt.Fprintf(&b, " --effort %s=%v", key, effort[key])
	}
	return b.String()
}

// sortStrings sorts in place; pulled out so reproduceCmd reads straight without a
// sort import shadowing the package's other uses.
func sortStrings(s []string) {
	for i := 1; i < len(s); i++ {
		for j := i; j > 0 && s[j-1] > s[j]; j-- {
			s[j-1], s[j] = s[j], s[j-1]
		}
	}
}
