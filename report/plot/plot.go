// Package plot turns V1 result objects into the plot data model from bench spec
// doc 08 section 6: the recall-vs-QPS Pareto chart, the Gil Tene latency CDF, the
// build-time and memory bars, the streaming recall-over-time series, and the
// filtered-search and cost-per-query views. Each plot carries a PlotData object
// that backs it, and WriteAll emits the SVG next to its JSON and CSV so the
// picture is never the only artifact. The renderer is pure-Go SVG; no browser, no
// JavaScript chart library, no plotting dependency.
package plot

import "github.com/tamnd/vectorbench/result"

// Axis describes one plot axis: the metric it carries, the scale it draws on, and
// the human label printed beside it. scale is one of "linear", "log", or
// "percentile_log" (the 1/(1-p) latency axis from section 6.2).
type Axis struct {
	Metric string `json:"metric"`
	Scale  string `json:"scale"`
	Label  string `json:"label"`
}

// Point is one plotted observation. Effort is the search-effort knob that
// produced it (e.g. {"ef_search": 64}), nil when the plot kind has no effort
// sweep. OnFrontier marks a point that sits on the Pareto frontier; a dominated
// or disqualified point is still carried but drawn faintly and never connected to
// the frontier line.
type Point struct {
	X          float64        `json:"x"`
	Y          float64        `json:"y"`
	Effort     map[string]any `json:"effort,omitempty"`
	OnFrontier bool           `json:"on_frontier"`
}

// Series is one engine's line or bar group on a plot. Flags are the fairness
// asterisks carried up from the records, so the renderer can mark a warn line in
// the legend and strike a disqualified one.
type Series struct {
	EngineID      string        `json:"engine_id"`
	EngineDisplay string        `json:"engine_display"`
	Flags         []result.Flag `json:"flags,omitempty"`
	Points        []Point       `json:"points"`
}

// ReferenceLine is a horizontal or vertical guide drawn across the plot, such as
// the 10k QPS SLO line or the p99 latency target. Axis is "x" or "y".
type ReferenceLine struct {
	Axis  string  `json:"axis"`
	Value float64 `json:"value"`
	Label string  `json:"label"`
}

// PlotData is the sibling data file behind every plot (doc 08 section 6.7). It is
// the contract that makes a picture reproducible: the field names match the
// section 6.7 example exactly, and the rule is that no plot is published without
// it.
type PlotData struct {
	Plot           string          `json:"plot"`
	SchemaVersion  string          `json:"schema_version"`
	DatasetID      string          `json:"dataset_id"`
	WorkloadID     string          `json:"workload_id"`
	K              int             `json:"k"`
	XAxis          Axis            `json:"x_axis"`
	YAxis          Axis            `json:"y_axis"`
	Series         []Series        `json:"series"`
	ReferenceLines []ReferenceLine `json:"reference_lines,omitempty"`
	SourceRunID    string          `json:"source_run_id"`

	// recallFloor is the x-axis lower bound for the recall_qps render, a view
	// choice rather than a measured number, so it is not serialized. It is zero on
	// every plot kind that does not use it.
	recallFloor float64
}

// Plot kind names. These are the value of PlotData.Plot and the base file name
// WriteAll uses, so they double as the on-disk plot identifier.
const (
	KindRecallQPS         = "recall_qps"
	KindLatencyCDF        = "latency_cdf"
	KindBuildTime         = "build_time"
	KindMemory            = "memory"
	KindRecallOverTime    = "recall_over_time"
	KindSelectivityRecall = "selectivity_recall"
	KindSelectivityQPS    = "selectivity_qps"
	KindCostPerQuery      = "cost_per_query"
)

// Axis scales.
const (
	ScaleLinear        = "linear"
	ScaleLog           = "log"
	ScalePercentileLog = "percentile_log"
)

// hasWarn reports whether a flag set carries a warn-severity asterisk, which the
// renderer marks with a superscript in the legend.
func hasWarn(flags []result.Flag) bool {
	for _, f := range flags {
		if f.Severity == result.SeverityWarn {
			return true
		}
	}
	return false
}
