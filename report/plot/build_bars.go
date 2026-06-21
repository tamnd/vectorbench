package plot

import "github.com/tamnd/vectorbench/result"

// BuildTime builds the build-time bar chart (doc 08 section 6.5) from a set of
// builds: one bar per engine, y is build_time_s on a log scale because build times
// span seconds to hours across engines and scales. Each build is one series with a
// single point so the renderer draws one bar per engine, grouped by build
// configuration. datasetID and workloadID label the plot; pass them from the run
// since a BuildResult already carries its own.
func BuildTime(builds []result.BuildResult) PlotData {
	pd := PlotData{
		Plot:          KindBuildTime,
		SchemaVersion: result.SchemaVersion,
		XAxis:         Axis{Metric: "engine", Scale: ScaleLinear, Label: "Engine"},
		YAxis:         Axis{Metric: "build_time_s", Scale: ScaleLog, Label: "Build time (s)"},
	}
	if len(builds) > 0 {
		pd.DatasetID = builds[0].DatasetID
		pd.WorkloadID = builds[0].WorkloadID
	}
	for i, b := range builds {
		pd.Series = append(pd.Series, Series{
			EngineID:      b.EngineID,
			EngineDisplay: b.EngineID,
			Points:        []Point{{X: float64(i), Y: b.BuildTimeS, OnFrontier: true}},
		})
	}
	return pd
}

// MemoryInput pairs an engine's build with the query-phase peak RSS measured for
// it, since query_peak_rss lives on the record, not the build. EngineDisplay is
// the legend label.
type MemoryInput struct {
	EngineID       string
	EngineDisplay  string
	IndexSizeBytes int64
	BuildPeakRSS   int64
	QueryPeakRSS   int64
}

// Memory builds the memory bar chart (doc 08 section 6.5): index_size_bytes,
// build_peak_rss_bytes, and query_peak_rss_bytes as grouped bars per engine, log
// y, with the dataset raw size drawn as a reference line so the reader sees the
// index's overhead factor over the raw vectors. datasetRawSizeBytes of zero omits
// the reference line. Each engine is one series with three points, x 0/1/2 keying
// the three bars in a group.
func Memory(inputs []MemoryInput, datasetID, workloadID string, datasetRawSizeBytes int64) PlotData {
	pd := PlotData{
		Plot:          KindMemory,
		SchemaVersion: result.SchemaVersion,
		DatasetID:     datasetID,
		WorkloadID:    workloadID,
		XAxis:         Axis{Metric: "engine", Scale: ScaleLinear, Label: "Engine"},
		YAxis:         Axis{Metric: "bytes", Scale: ScaleLog, Label: "Bytes"},
	}
	for _, in := range inputs {
		pd.Series = append(pd.Series, Series{
			EngineID:      in.EngineID,
			EngineDisplay: label(in.EngineDisplay, in.EngineID),
			Points: []Point{
				{X: 0, Y: float64(in.IndexSizeBytes), Effort: map[string]any{"bar": "index_size_bytes"}, OnFrontier: true},
				{X: 1, Y: float64(in.BuildPeakRSS), Effort: map[string]any{"bar": "build_peak_rss_bytes"}, OnFrontier: true},
				{X: 2, Y: float64(in.QueryPeakRSS), Effort: map[string]any{"bar": "query_peak_rss_bytes"}, OnFrontier: true},
			},
		})
	}
	if datasetRawSizeBytes > 0 {
		pd.ReferenceLines = []ReferenceLine{
			{Axis: "y", Value: float64(datasetRawSizeBytes), Label: "dataset raw size"},
		}
	}
	return pd
}
