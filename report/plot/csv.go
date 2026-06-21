package plot

import (
	"encoding/csv"
	"strconv"
	"strings"
)

// CSV flattens a PlotData to rows for spreadsheet and pandas users who do not want
// to parse JSON. The recall_qps shape is series,x,y,effort,on_frontier exactly as
// doc 08 section 6.7 names it; every other plot kind uses the same flat shape, with
// effort holding the per-point detail (the bar name, the cost model id) when one
// is present. The header row names the columns.
func (pd PlotData) CSV() string {
	var sb strings.Builder
	w := csv.NewWriter(&sb)
	_ = w.Write([]string{"series", "x", "y", "effort", "on_frontier"})
	for _, s := range pd.Series {
		name := s.EngineDisplay
		if name == "" {
			name = s.EngineID
		}
		for _, p := range s.Points {
			_ = w.Write([]string{
				name,
				strconv.FormatFloat(p.X, 'g', -1, 64),
				strconv.FormatFloat(p.Y, 'g', -1, 64),
				effortString(p.Effort),
				strconv.FormatBool(p.OnFrontier),
			})
		}
	}
	w.Flush()
	return sb.String()
}

// effortString renders an effort map as a stable key=value list (keys sorted) so
// the CSV cell is deterministic across runs. An empty map yields an empty cell.
func effortString(effort map[string]any) string {
	if len(effort) == 0 {
		return ""
	}
	keys := make([]string, 0, len(effort))
	for k := range effort {
		keys = append(keys, k)
	}
	sortStrings(keys)
	parts := make([]string, 0, len(keys))
	for _, k := range keys {
		parts = append(parts, k+"="+scalarString(effort[k]))
	}
	return strings.Join(parts, ";")
}

// scalarString renders an effort value as text without quoting, matching the way a
// human reads "ef_search=64" off the chart.
func scalarString(v any) string {
	switch t := v.(type) {
	case string:
		return t
	case int:
		return strconv.Itoa(t)
	case int64:
		return strconv.FormatInt(t, 10)
	case float64:
		return strconv.FormatFloat(t, 'g', -1, 64)
	case bool:
		return strconv.FormatBool(t)
	default:
		return formatAny(v)
	}
}
