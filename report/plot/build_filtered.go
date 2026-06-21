package plot

import "github.com/tamnd/vectorbench/result"

// The selectivity sweep (doc 08 section 6.4) and cost-per-query bars (section 6.6)
// depend on workload fields that are not in the V1 schema yet: the filtered-search
// generator and the cost model land later. These builders take explicit point
// inputs so the plot kinds, the data files, and the renderer paths exist and are
// tested now; the workload generators feed them once those workloads ship. No
// schema field is invented here.

// SelectivityPoint is one engine's measurement at one filter selectivity. Strategy
// names the filtering strategy (pre-filter, post-filter, single-stage) where an
// engine exposes the choice; it is folded into the series key so each strategy is
// its own line.
type SelectivityPoint struct {
	EngineID      string
	EngineDisplay string
	Strategy      string
	Selectivity   float64
	RecallAtK     float64
	QPS           float64
	Flags         []result.Flag
}

// SelectivityRecall builds the selectivity-vs-recall panel (doc 08 section 6.4):
// x is selectivity logarithmic, y is recall@k linear, one line per engine and
// filtering strategy. The hard cases live at the small selectivities, which is why
// x is log.
func SelectivityRecall(datasetID, workloadID string, k int, pts []SelectivityPoint) PlotData {
	return selectivityPlot(KindSelectivityRecall, datasetID, workloadID, k, pts,
		Axis{Metric: "selectivity", Scale: ScaleLog, Label: "Selectivity"},
		Axis{Metric: "recall_at_k", Scale: ScaleLinear, Label: recallLabel(k)},
		func(p SelectivityPoint) float64 { return p.RecallAtK })
}

// SelectivityQPS builds the selectivity-vs-QPS panel (doc 08 section 6.4): x is
// selectivity logarithmic, y is QPS logarithmic, one line per engine and strategy.
func SelectivityQPS(datasetID, workloadID string, k int, pts []SelectivityPoint) PlotData {
	return selectivityPlot(KindSelectivityQPS, datasetID, workloadID, k, pts,
		Axis{Metric: "selectivity", Scale: ScaleLog, Label: "Selectivity"},
		Axis{Metric: "qps", Scale: ScaleLog, Label: "Queries per second"},
		func(p SelectivityPoint) float64 { return p.QPS })
}

// selectivityPlot groups selectivity points into one series per engine plus
// strategy, sorted within a series by selectivity ascending, and reads the y value
// through yOf so the recall and QPS panels share one path.
func selectivityPlot(kind, datasetID, workloadID string, k int, pts []SelectivityPoint, x, y Axis, yOf func(SelectivityPoint) float64) PlotData {
	pd := PlotData{
		Plot:          kind,
		SchemaVersion: result.SchemaVersion,
		DatasetID:     datasetID,
		WorkloadID:    workloadID,
		K:             k,
		XAxis:         x,
		YAxis:         y,
	}
	type key struct{ engine, strategy string }
	idx := map[key]int{}
	for _, p := range pts {
		ky := key{p.EngineID, p.Strategy}
		i, ok := idx[ky]
		if !ok {
			i = len(pd.Series)
			idx[ky] = i
			pd.Series = append(pd.Series, Series{
				EngineID:      p.EngineID,
				EngineDisplay: seriesLabel(p.EngineDisplay, p.EngineID, p.Strategy),
				Flags:         p.Flags,
			})
		}
		pd.Series[i].Points = append(pd.Series[i].Points, Point{
			X:          p.Selectivity,
			Y:          yOf(p),
			OnFrontier: true,
		})
	}
	for i := range pd.Series {
		sortBySelectivity(pd.Series[i].Points)
	}
	return pd
}

// CostPoint is one engine's modeled cost per query for the cost bar chart.
type CostPoint struct {
	EngineID      string
	EngineDisplay string
	CostPerQuery  float64
	CostModelID   string
	Flags         []result.Flag
}

// CostPerQuery builds the cost-per-query bar chart (doc 08 section 6.6) from
// explicit modeled costs: one bar per engine, y is USD per query. Cost is always
// labeled modeled, never a headline, never a gate; the cost_model_id rides in the
// point effort so the caption can name it.
func CostPerQuery(datasetID, workloadID string, k int, pts []CostPoint) PlotData {
	pd := PlotData{
		Plot:          KindCostPerQuery,
		SchemaVersion: result.SchemaVersion,
		DatasetID:     datasetID,
		WorkloadID:    workloadID,
		K:             k,
		XAxis:         Axis{Metric: "engine", Scale: ScaleLinear, Label: "Engine"},
		YAxis:         Axis{Metric: "cost_per_query_usd", Scale: ScaleLog, Label: "Cost per query (USD, modeled)"},
	}
	for i, p := range pts {
		pd.Series = append(pd.Series, Series{
			EngineID:      p.EngineID,
			EngineDisplay: label(p.EngineDisplay, p.EngineID),
			Flags:         p.Flags,
			Points: []Point{{
				X:          float64(i),
				Y:          p.CostPerQuery,
				Effort:     map[string]any{"cost_model_id": p.CostModelID},
				OnFrontier: true,
			}},
		})
	}
	return pd
}

// seriesLabel joins an engine label with its filtering strategy when one is set,
// so each strategy reads as its own line in the legend.
func seriesLabel(display, engineID, strategy string) string {
	base := label(display, engineID)
	if strategy == "" {
		return base
	}
	return base + " (" + strategy + ")"
}
