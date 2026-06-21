package plot

import (
	"github.com/tamnd/vectorbench/result"
)

// nsPerMS converts the histogram's nanosecond internal unit to the millisecond y
// axis used by every latency plot.
const nsPerMS = 1e6

// LatencyCDFInput names one record to draw on the latency CDF, with the label the
// legend should show for it (e.g. "vec ef_search=64").
type LatencyCDFInput struct {
	Label  string
	Record result.MeasurementRecord
}

// LatencyTicks is the per-half-distance tick count handed to
// CumulativeDistributionWithTicks. Five gives a readable spectrum out to the deep
// tail without flooding the data file.
const LatencyTicks = 5

// LatencyCDF builds the Gil Tene latency-by-percentile plot (doc 08 section 6.2)
// from one or a few records. Each record's HDR blob is decoded and read out as a
// cumulative distribution; x is the percentile fraction (0..1) drawn on the
// 1/(1-p) logarithmic scale, y is latency in milliseconds. The p50 and p99
// reference lines are drawn so the README SLO (p50 < 1 ms, p99 < 5 ms) is read off
// the chart. A record whose HDR fails to decode is skipped rather than aborting
// the whole plot, because one bad blob should not take down the others.
func LatencyCDF(inputs []LatencyCDFInput) (PlotData, error) {
	pd := PlotData{
		Plot:          KindLatencyCDF,
		SchemaVersion: result.SchemaVersion,
		XAxis:         Axis{Metric: "percentile", Scale: ScalePercentileLog, Label: "Percentile"},
		YAxis:         Axis{Metric: "latency_ms", Scale: ScaleLinear, Label: "Latency (ms)"},
	}
	if len(inputs) > 0 {
		r0 := inputs[0].Record
		pd.DatasetID = r0.DatasetID
		pd.WorkloadID = r0.WorkloadID
		pd.K = r0.K
		pd.SourceRunID = r0.RunID
	}
	for _, in := range inputs {
		hist, err := result.DecodeHDR(in.Record.Latency.HDR)
		if err != nil {
			return PlotData{}, err
		}
		s := Series{
			EngineID:      in.Record.EngineID,
			EngineDisplay: label(in.Label, in.Record.EngineDisplay),
			Flags:         in.Record.Flags,
		}
		for _, br := range hist.CumulativeDistributionWithTicks(LatencyTicks) {
			// Bracket.Quantile is a percentage in 0..100; store the fraction so the
			// renderer's 1/(1-p) mapping reads it directly.
			frac := br.Quantile / 100.0
			s.Points = append(s.Points, Point{
				X: frac,
				Y: float64(br.ValueAt) / nsPerMS,
			})
		}
		pd.Series = append(pd.Series, s)
	}
	// The p50 and p99 SLO gridlines, drawn as vertical reference lines on the
	// percentile axis. Value is the percentile fraction.
	pd.ReferenceLines = []ReferenceLine{
		{Axis: "x", Value: 0.50, Label: "p50"},
		{Axis: "x", Value: 0.99, Label: "p99"},
	}
	return pd, nil
}

// label returns explicit when set, else the fallback, so a caller can name a
// series without losing the engine display default.
func label(explicit, fallback string) string {
	if explicit != "" {
		return explicit
	}
	return fallback
}
