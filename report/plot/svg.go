package plot

import (
	"fmt"
	"math"
	"strings"

	"github.com/tamnd/vectorbench/result"
)

// palette is a small fixed color set so engines get stable, distinct lines across
// plots.
var palette = []string{"#2563eb", "#dc2626", "#16a34a", "#9333ea", "#ea580c", "#0891b2"}

// SVG renders a PlotData to a standalone SVG string. It dispatches on the plot
// kind: recall_qps and recall_over_time and the selectivity panels draw as line
// plots, latency_cdf draws on the 1/(1-p) percentile x-axis, and the bar kinds
// (build_time, memory, cost_per_query) draw grouped bars. An unknown kind falls
// back to the line renderer so a new plot still produces an image.
func (pd PlotData) SVG(title string) string {
	switch pd.Plot {
	case KindLatencyCDF:
		return pd.svgLatencyCDF(title)
	case KindBuildTime, KindMemory, KindCostPerQuery:
		return pd.svgBars(title)
	default:
		return pd.svgLines(title)
	}
}

// canvas holds the plot geometry shared by the renderers.
type canvas struct {
	w, h           int
	ml, mr, mt, mb int
	pw, ph         int
	pwf, phf       float64
}

func newCanvas() canvas {
	const w, h = 760, 480
	const ml, mr, mt, mb = 70, 170, 50, 56
	return canvas{
		w: w, h: h, ml: ml, mr: mr, mt: mt, mb: mb,
		pw: w - ml - mr, ph: h - mt - mb,
		pwf: float64(w - ml - mr), phf: float64(h - mt - mb),
	}
}

// header writes the svg open tag, white background, and title.
func (c canvas) header(b *strings.Builder, title string) {
	fmt.Fprintf(b, `<svg xmlns="http://www.w3.org/2000/svg" width="%d" height="%d" font-family="sans-serif" font-size="12">`, c.w, c.h)
	fmt.Fprintf(b, `<rect width="%d" height="%d" fill="white"/>`, c.w, c.h)
	fmt.Fprintf(b, `<text x="%d" y="24" font-size="15" font-weight="bold">%s</text>`, c.ml, escapeXML(title))
}

// axes draws the left and bottom axis lines.
func (c canvas) axes(b *strings.Builder) {
	fmt.Fprintf(b, `<line x1="%d" y1="%d" x2="%d" y2="%d" stroke="#333"/>`, c.ml, c.mt, c.ml, c.mt+c.ph)
	fmt.Fprintf(b, `<line x1="%d" y1="%d" x2="%d" y2="%d" stroke="#333"/>`, c.ml, c.mt+c.ph, c.ml+c.pw, c.mt+c.ph)
}

// axisTitles writes the x and y axis labels.
func (c canvas) axisTitles(b *strings.Builder, x, y string) {
	fmt.Fprintf(b, `<text x="%d" y="%d" text-anchor="middle">%s</text>`, c.ml+c.pw/2, c.h-14, escapeXML(x))
	fmt.Fprintf(b, `<text x="16" y="%d" text-anchor="middle" transform="rotate(-90 16 %d)">%s</text>`, c.mt+c.ph/2, c.mt+c.ph/2, escapeXML(y))
}

// legend draws one row per series with its color swatch, label, and a warn
// asterisk superscript when the series carries a warn flag.
func (c canvas) legend(b *strings.Builder, series []Series) {
	for i, s := range series {
		col := palette[i%len(palette)]
		ly := c.mt + 10 + i*18
		fmt.Fprintf(b, `<rect x="%d" y="%d" width="12" height="12" fill="%s"/>`, c.ml+c.pw+14, ly-10, col)
		name := s.EngineDisplay
		if name == "" {
			name = s.EngineID
		}
		fmt.Fprintf(b, `<text x="%d" y="%d">%s</text>`, c.ml+c.pw+30, ly, escapeXML(name))
		if hasWarn(s.Flags) {
			// A warn line gets a superscript asterisk in the legend, the on-the-chart
			// statement that this number wears a caveat.
			fmt.Fprintf(b, `<text x="%d" y="%d" font-size="10" fill="#b45309">*</text>`, c.ml+c.pw+30+textWidth(name), ly-6)
		}
	}
}

// textWidth is a rough monospace-ish estimate for placing the legend asterisk,
// good enough since it only nudges a superscript past the label.
func textWidth(s string) int { return len(s) * 6 }

// svgLines renders a line plot: linear x, log or linear y. Frontier points are
// connected; dominated points are faint unconnected dots; disqualified points are
// drawn struck through and never connected.
func (pd PlotData) svgLines(title string) string {
	c := newCanvas()
	minX, maxX, minY, maxY := pd.bounds()
	if pd.Plot == KindRecallQPS && pd.recallFloor > 0 {
		minX = pd.recallFloor
	}
	if maxX <= minX {
		maxX = minX + 1
	}
	logY := pd.YAxis.Scale == ScaleLog
	logX := pd.XAxis.Scale == ScaleLog
	yMap := newScale(minY, maxY, logY)
	xMap := newScale(minX, maxX, logX)

	xOf := func(v float64) float64 { return float64(c.ml) + xMap.frac(v)*c.pwf }
	yOf := func(v float64) float64 { return float64(c.mt) + c.phf - yMap.frac(v)*c.phf }

	var b strings.Builder
	c.header(&b, title)
	c.axes(&b)
	pd.xGrid(&b, c, minX, maxX, logX, xOf)
	pd.yGrid(&b, c, yMap, logY, yOf)
	pd.refLines(&b, c, xOf, yOf)
	c.axisTitles(&b, pd.XAxis.Label, pd.YAxis.Label)

	for i, s := range pd.Series {
		col := palette[i%len(palette)]
		// Connect the frontier points in order, skipping dominated and disqualified.
		var path strings.Builder
		started := false
		for _, p := range s.Points {
			if !p.OnFrontier {
				continue
			}
			cmd := "L"
			if !started {
				cmd = "M"
				started = true
			}
			fmt.Fprintf(&path, "%s%.1f %.1f ", cmd, xOf(p.X), yOf(p.Y))
		}
		if started {
			fmt.Fprintf(&b, `<path d="%s" fill="none" stroke="%s" stroke-width="2"/>`, strings.TrimSpace(path.String()), col)
		}
		for _, p := range s.Points {
			x, y := xOf(p.X), yOf(p.Y)
			switch {
			case result.Disqualifies(s.Flags):
				// A disqualified point is drawn struck through, never on the frontier line.
				fmt.Fprintf(&b, `<circle cx="%.1f" cy="%.1f" r="3" fill="none" stroke="%s"/>`, x, y, col)
				fmt.Fprintf(&b, `<line x1="%.1f" y1="%.1f" x2="%.1f" y2="%.1f" stroke="%s"/>`, x-4, y-4, x+4, y+4, col)
			case p.OnFrontier:
				fmt.Fprintf(&b, `<circle cx="%.1f" cy="%.1f" r="3" fill="%s"/>`, x, y, col)
			default:
				// Dominated: a faint unconnected dot so the non-monotone knob is visible.
				fmt.Fprintf(&b, `<circle cx="%.1f" cy="%.1f" r="2.5" fill="%s" fill-opacity="0.3"/>`, x, y, col)
			}
		}
	}
	c.legend(&b, pd.Series)
	b.WriteString(`</svg>`)
	return b.String()
}

// svgLatencyCDF renders the Gil Tene chart: the percentile x-axis on a 1/(1-p)
// log scale, latency ms on y. Each series is a connected line from the median out
// to the deep tail. The p50 and p99 reference lines are drawn vertically.
func (pd PlotData) svgLatencyCDF(title string) string {
	c := newCanvas()
	_, _, minY, maxY := pd.bounds()
	if minY < 0 {
		minY = 0
	}
	logY := pd.YAxis.Scale == ScaleLog
	yMap := newScale(minY, maxY, logY)

	// The percentile x-axis maps p (a fraction) to log10(1/(1-p)): p50 -> ~0.3,
	// p90 -> 1, p99 -> 2, p999 -> 3, each added nine one equal step right.
	maxPctl := 0.0
	for _, s := range pd.Series {
		for _, p := range s.Points {
			if v := pctlAxis(p.X); v > maxPctl {
				maxPctl = v
			}
		}
	}
	if maxPctl < 2 {
		maxPctl = 2 // always show out to p99
	}
	xOf := func(p float64) float64 { return float64(c.ml) + (pctlAxis(p)/maxPctl)*c.pwf }
	yOf := func(v float64) float64 { return float64(c.mt) + c.phf - yMap.frac(v)*c.phf }

	var b strings.Builder
	c.header(&b, title)
	c.axes(&b)

	// x gridlines at the named percentiles, labeled with the percentile, not the
	// raw 1/(1-p) number.
	for _, tick := range []struct {
		p     float64
		label string
	}{{0.50, "50%"}, {0.90, "90%"}, {0.99, "99%"}, {0.999, "99.9%"}, {0.9999, "99.99%"}} {
		if pctlAxis(tick.p) > maxPctl {
			continue
		}
		x := xOf(tick.p)
		fmt.Fprintf(&b, `<line x1="%.1f" y1="%d" x2="%.1f" y2="%d" stroke="#eee"/>`, x, c.mt, x, c.mt+c.ph)
		fmt.Fprintf(&b, `<text x="%.1f" y="%d" text-anchor="middle">%s</text>`, x, c.mt+c.ph+18, tick.label)
	}
	pd.yGrid(&b, c, yMap, logY, yOf)

	// p50 and p99 reference lines as vertical guides.
	for _, rl := range pd.ReferenceLines {
		if rl.Axis != "x" {
			continue
		}
		x := xOf(rl.Value)
		fmt.Fprintf(&b, `<line x1="%.1f" y1="%d" x2="%.1f" y2="%d" stroke="#999" stroke-dasharray="4 3"/>`, x, c.mt, x, c.mt+c.ph)
		fmt.Fprintf(&b, `<text x="%.1f" y="%d" text-anchor="middle" fill="#666">%s</text>`, x, c.mt-2, escapeXML(rl.Label))
	}
	c.axisTitles(&b, pd.XAxis.Label, pd.YAxis.Label)

	for i, s := range pd.Series {
		col := palette[i%len(palette)]
		var path strings.Builder
		for j, p := range s.Points {
			cmd := "L"
			if j == 0 {
				cmd = "M"
			}
			fmt.Fprintf(&path, "%s%.1f %.1f ", cmd, xOf(p.X), yOf(p.Y))
		}
		fmt.Fprintf(&b, `<path d="%s" fill="none" stroke="%s" stroke-width="2"/>`, strings.TrimSpace(path.String()), col)
	}
	c.legend(&b, pd.Series)
	b.WriteString(`</svg>`)
	return b.String()
}

// pctlAxis maps a percentile fraction p in [0,1) to the 1/(1-p) log axis position
// log10(1/(1-p)). p50 -> ~0.301, p90 -> 1, p99 -> 2. p at or above 1 is clamped
// just below 1 so the axis stays finite.
func pctlAxis(p float64) float64 {
	if p >= 1 {
		p = 0.999999
	}
	if p < 0 {
		p = 0
	}
	return math.Log10(1 / (1 - p))
}

// svgBars renders grouped bar charts (build_time, memory, cost_per_query): one bar
// group per engine, log y. The dataset raw size reference line on the memory chart
// is drawn as a horizontal guide.
func (pd PlotData) svgBars(title string) string {
	c := newCanvas()
	_, _, minY, maxY := pd.bounds()
	logY := pd.YAxis.Scale == ScaleLog
	yMap := newScale(minY, maxY, logY)
	yOf := func(v float64) float64 { return float64(c.mt) + c.phf - yMap.frac(v)*c.phf }

	var b strings.Builder
	c.header(&b, title)
	c.axes(&b)
	pd.yGrid(&b, c, yMap, logY, yOf)
	for _, rl := range pd.ReferenceLines {
		if rl.Axis != "y" {
			continue
		}
		y := yOf(rl.Value)
		fmt.Fprintf(&b, `<line x1="%d" y1="%.1f" x2="%d" y2="%.1f" stroke="#999" stroke-dasharray="4 3"/>`, c.ml, y, c.ml+c.pw, y)
		fmt.Fprintf(&b, `<text x="%d" y="%.1f" fill="#666">%s</text>`, c.ml+4, y-3, escapeXML(rl.Label))
	}
	c.axisTitles(&b, pd.XAxis.Label, pd.YAxis.Label)

	nGroups := len(pd.Series)
	if nGroups == 0 {
		c.legend(&b, pd.Series)
		b.WriteString(`</svg>`)
		return b.String()
	}
	groupW := c.pwf / float64(nGroups)
	baseY := float64(c.mt) + c.phf
	for gi, s := range pd.Series {
		col := palette[gi%len(palette)]
		nBars := len(s.Points)
		if nBars == 0 {
			continue
		}
		gx := float64(c.ml) + float64(gi)*groupW
		barW := groupW * 0.7 / float64(nBars)
		for bi, p := range s.Points {
			x := gx + groupW*0.15 + float64(bi)*barW
			y := yOf(p.Y)
			h := baseY - y
			if h < 0 {
				h = 0
			}
			opacity := 1.0 - float64(bi)*0.25
			if opacity < 0.4 {
				opacity = 0.4
			}
			struck := result.Disqualifies(s.Flags)
			fmt.Fprintf(&b, `<rect x="%.1f" y="%.1f" width="%.1f" height="%.1f" fill="%s" fill-opacity="%.2f"/>`, x, y, barW*0.9, h, col, opacity)
			if struck {
				fmt.Fprintf(&b, `<line x1="%.1f" y1="%.1f" x2="%.1f" y2="%.1f" stroke="#333"/>`, x, (y+baseY)/2, x+barW*0.9, (y+baseY)/2)
			}
		}
		// engine label under the group
		name := s.EngineDisplay
		if name == "" {
			name = s.EngineID
		}
		fmt.Fprintf(&b, `<text x="%.1f" y="%d" text-anchor="middle">%s</text>`, gx+groupW/2, c.mt+c.ph+18, escapeXML(name))
	}
	c.legend(&b, pd.Series)
	b.WriteString(`</svg>`)
	return b.String()
}

// xGrid draws five vertical gridlines with tick labels for a line plot's x-axis.
func (pd PlotData) xGrid(b *strings.Builder, c canvas, minX, maxX float64, logX bool, xOf func(float64) float64) {
	for i := 0; i <= 5; i++ {
		var v float64
		if logX {
			lo, hi := math.Log10(posOr(minX, 1)), math.Log10(posOr(maxX, 10))
			v = math.Pow(10, lo+(hi-lo)*float64(i)/5)
		} else {
			v = minX + (maxX-minX)*float64(i)/5
		}
		x := xOf(v)
		fmt.Fprintf(b, `<line x1="%.1f" y1="%d" x2="%.1f" y2="%d" stroke="#eee"/>`, x, c.mt, x, c.mt+c.ph)
		fmt.Fprintf(b, `<text x="%.1f" y="%d" text-anchor="middle">%s</text>`, x, c.mt+c.ph+18, tickLabel(v, logX))
	}
}

// yGrid draws horizontal gridlines: at each decade for a log axis, evenly spaced
// for a linear one.
func (pd PlotData) yGrid(b *strings.Builder, c canvas, yMap scale, logY bool, yOf func(float64) float64) {
	if logY {
		for dec := math.Ceil(math.Log10(yMap.lo)); dec <= math.Log10(yMap.hi); dec++ {
			v := math.Pow(10, dec)
			y := yOf(v)
			fmt.Fprintf(b, `<line x1="%d" y1="%.1f" x2="%d" y2="%.1f" stroke="#eee"/>`, c.ml, y, c.ml+c.pw, y)
			fmt.Fprintf(b, `<text x="%d" y="%.1f" text-anchor="end">%s</text>`, c.ml-6, y+4, siUnit(v))
		}
		return
	}
	for i := 0; i <= 5; i++ {
		v := yMap.lo + (yMap.hi-yMap.lo)*float64(i)/5
		y := yOf(v)
		fmt.Fprintf(b, `<line x1="%d" y1="%.1f" x2="%d" y2="%.1f" stroke="#eee"/>`, c.ml, y, c.ml+c.pw, y)
		fmt.Fprintf(b, `<text x="%d" y="%.1f" text-anchor="end">%s</text>`, c.ml-6, y+4, trim(v))
	}
}

// refLines draws the plot's reference lines for the line renderer: a y line spans
// the width, an x line spans the height.
func (pd PlotData) refLines(b *strings.Builder, c canvas, xOf, yOf func(float64) float64) {
	for _, rl := range pd.ReferenceLines {
		if rl.Axis == "y" {
			y := yOf(rl.Value)
			fmt.Fprintf(b, `<line x1="%d" y1="%.1f" x2="%d" y2="%.1f" stroke="#999" stroke-dasharray="4 3"/>`, c.ml, y, c.ml+c.pw, y)
			fmt.Fprintf(b, `<text x="%d" y="%.1f" fill="#666">%s</text>`, c.ml+4, y-3, escapeXML(rl.Label))
		} else if rl.Axis == "x" {
			x := xOf(rl.Value)
			fmt.Fprintf(b, `<line x1="%.1f" y1="%d" x2="%.1f" y2="%d" stroke="#999" stroke-dasharray="4 3"/>`, x, c.mt, x, c.mt+c.ph)
			fmt.Fprintf(b, `<text x="%.1f" y="%d" text-anchor="middle" fill="#666">%s</text>`, x, c.mt-2, escapeXML(rl.Label))
		}
	}
}

// bounds returns the min/max x and y across every plotted point.
func (pd PlotData) bounds() (minX, maxX, minY, maxY float64) {
	minX, minY = math.Inf(1), math.Inf(1)
	maxX, maxY = math.Inf(-1), math.Inf(-1)
	for _, s := range pd.Series {
		for _, p := range s.Points {
			minX, maxX = math.Min(minX, p.X), math.Max(maxX, p.X)
			minY, maxY = math.Min(minY, p.Y), math.Max(maxY, p.Y)
		}
	}
	if math.IsInf(minX, 1) {
		minX, maxX, minY, maxY = 0, 1, 1, 10
	}
	return minX, maxX, minY, maxY
}

// scale maps a value to a 0..1 fraction along an axis, linear or log10.
type scale struct {
	lo, hi  float64
	logLo   float64
	logSpan float64
	isLog   bool
}

// newScale builds a scale over [lo,hi]. For a log scale, lo is floored at a small
// positive number so zeros and the floor do not blow the log up, and an empty
// span is widened to one unit so the divisor is never zero.
func newScale(lo, hi float64, isLog bool) scale {
	if isLog {
		lo = posOr(lo, 1)
		hi = posOr(hi, lo*10)
		if hi <= lo {
			hi = lo * 10
		}
		return scale{lo: lo, hi: hi, logLo: math.Log10(lo), logSpan: math.Log10(hi) - math.Log10(lo), isLog: true}
	}
	if hi <= lo {
		hi = lo + 1
	}
	return scale{lo: lo, hi: hi}
}

// frac returns where v sits along the scale in 0..1.
func (s scale) frac(v float64) float64 {
	if s.isLog {
		if v <= 0 {
			v = s.lo
		}
		if s.logSpan == 0 {
			return 0
		}
		return (math.Log10(v) - s.logLo) / s.logSpan
	}
	return (v - s.lo) / (s.hi - s.lo)
}

// posOr returns v when positive, else the fallback, to keep a log axis finite.
func posOr(v, fallback float64) float64 {
	if v > 0 {
		return v
	}
	return fallback
}

// tickLabel formats an axis tick: a log tick uses SI units, a linear recall tick
// uses three decimals.
func tickLabel(v float64, logX bool) string {
	if logX {
		return siUnit(v)
	}
	return fmt.Sprintf("%.3f", v)
}

// siUnit renders a number with k/M suffixes for log axis ticks.
func siUnit(v float64) string {
	switch {
	case v >= 1e9:
		return fmt.Sprintf("%gG", v/1e9)
	case v >= 1e6:
		return fmt.Sprintf("%gM", v/1e6)
	case v >= 1e3:
		return fmt.Sprintf("%gk", v/1e3)
	default:
		return fmt.Sprintf("%g", v)
	}
}

// trim renders a linear tick value compactly.
func trim(v float64) string { return fmt.Sprintf("%.3g", v) }
