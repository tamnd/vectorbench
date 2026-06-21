package plot

import "github.com/tamnd/vectorbench/result"

// RecallOverTime builds the streaming recall-over-time plot (doc 08 section 6.3)
// from a record's RecallSample slice: x is elapsed wall seconds linear, y is
// recall@k linear in [0,1], one series for the record. This reads from the
// recall_over_time array a streaming record carries; static workloads leave it
// empty and produce an empty series. QPS and live index size travel in the samples
// too, but recall over time is the primary line, so they are left for a right-axis
// the renderer can add later.
func RecallOverTime(rec result.MeasurementRecord) PlotData {
	pd := PlotData{
		Plot:          KindRecallOverTime,
		SchemaVersion: result.SchemaVersion,
		DatasetID:     rec.DatasetID,
		WorkloadID:    rec.WorkloadID,
		K:             rec.K,
		SourceRunID:   rec.RunID,
		XAxis:         Axis{Metric: "elapsed_s", Scale: ScaleLinear, Label: "Elapsed (s)"},
		YAxis:         Axis{Metric: "recall_at_k", Scale: ScaleLinear, Label: recallLabel(rec.K)},
	}
	s := Series{
		EngineID:      rec.EngineID,
		EngineDisplay: label(rec.EngineDisplay, rec.EngineID),
		Flags:         rec.Flags,
	}
	for _, sample := range rec.RecallOverTime {
		s.Points = append(s.Points, Point{
			X:          sample.ElapsedS,
			Y:          sample.RecallAtK,
			OnFrontier: true,
		})
	}
	pd.Series = append(pd.Series, s)
	return pd
}
