package plot

import "github.com/tamnd/vectorbench/result"

// DefaultRecallFloor is the default x-axis floor for the recall-vs-QPS plot. The
// interesting region is the high end, so the chart starts at 0.80 by default, with
// a configurable floor for an SLO view (e.g. 0.95 for the vec recall@10 SLO).
const DefaultRecallFloor = 0.80

// RecallQPSOptions configures the recall-vs-QPS Pareto plot. Floor is the x-axis
// start; zero uses DefaultRecallFloor. References are optional guide lines such as
// a QPS SLO.
type RecallQPSOptions struct {
	Floor      float64
	References []ReferenceLine
}

// RecallQPS builds the canonical recall-vs-QPS Pareto plot (doc 08 section 6.1)
// from a set of Pareto curves: x is recall@k linear, y is QPS log, one series per
// curve. Frontier points carry on_frontier true and are connected into the
// frontier line by the renderer; dominated points stay in the series marked false
// so the non-monotone knob is visible without polluting the line. A series whose
// points are all disqualified contributes no frontier. The curves are expected to
// share a dataset, workload, and k; the first curve sets those fields.
func RecallQPS(curves []result.ParetoCurve, opts RecallQPSOptions) PlotData {
	floor := opts.Floor
	if floor == 0 {
		floor = DefaultRecallFloor
	}
	pd := PlotData{
		Plot:           KindRecallQPS,
		SchemaVersion:  result.SchemaVersion,
		XAxis:          Axis{Metric: "recall_at_k", Scale: ScaleLinear, Label: "Recall@k"},
		YAxis:          Axis{Metric: "qps", Scale: ScaleLog, Label: "Queries per second"},
		ReferenceLines: opts.References,
	}
	if len(curves) > 0 {
		c0 := curves[0]
		pd.DatasetID = c0.DatasetID
		pd.WorkloadID = c0.WorkloadID
		pd.K = c0.K
		pd.SourceRunID = c0.RunID
		pd.XAxis.Label = recallLabel(c0.K)
	}
	for _, c := range curves {
		s := Series{
			EngineID:      c.EngineID,
			EngineDisplay: c.EngineDisplay,
			Flags:         c.Flags,
		}
		for _, p := range c.Points {
			// Below the floor is off the left edge of the default view, but the point
			// stays in the data file so the CSV and a wider view keep every measurement.
			s.Points = append(s.Points, Point{
				X:          p.RecallAtK,
				Y:          p.QPS,
				Effort:     p.Effort,
				OnFrontier: p.OnFrontier,
			})
		}
		pd.Series = append(pd.Series, s)
	}
	pd.recallFloor = floor
	return pd
}

// recallLabel returns the x-axis label for a given k, e.g. "Recall@10".
func recallLabel(k int) string {
	if k <= 0 {
		return "Recall@k"
	}
	return "Recall@" + itoa(k)
}
