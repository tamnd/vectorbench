// Package report turns result records into the recall-vs-QPS Pareto curve, a
// text and markdown table, and a static SVG plot. The plot uses the
// ann-benchmarks orientation: recall on the x-axis, QPS on a log y-axis, one line
// per engine, so it is directly comparable to published SIFT curves. Pure-Go SVG,
// no heavy plotting dependency. See bench spec doc 08.
package report

import (
	"fmt"
	"math"
	"sort"
	"strings"

	"github.com/tamnd/vectorbench/result"
)

// CurvePoint is one (recall, QPS) pair on an engine's frontier, with the latency
// at that point so a table can show the operating cost.
type CurvePoint struct {
	Recall float64
	QPS    float64
	P50    float64
	P99    float64
}

// Curve is one engine's recall-vs-QPS frontier on one dataset.
type Curve struct {
	Engine  string
	Bridge  string
	Dataset string
	Profile string
	Points  []CurvePoint
}

// Curves groups records into per-engine curves, sorted by recall ascending so a
// line plot reads left to right.
func Curves(records []*result.Record) []Curve {
	var out []Curve
	for _, r := range records {
		c := Curve{Engine: r.Engine, Bridge: r.Bridge, Dataset: r.Dataset, Profile: r.Profile}
		for _, p := range r.Points {
			c.Points = append(c.Points, CurvePoint{
				Recall: p.Summary.Recall,
				QPS:    p.Summary.QPS,
				P50:    p.Summary.P50ms,
				P99:    p.Summary.P99ms,
			})
		}
		sort.Slice(c.Points, func(i, j int) bool { return c.Points[i].Recall < c.Points[j].Recall })
		out = append(out, c)
	}
	sort.Slice(out, func(i, j int) bool { return out[i].Engine < out[j].Engine })
	return out
}

// QPSAtRecall returns the highest QPS this curve reaches at or above the given
// recall, the standard projection for a leaderboard row. It returns 0 when the
// curve never reaches that recall.
func (c Curve) QPSAtRecall(recall float64) float64 {
	best := 0.0
	found := false
	for _, p := range c.Points {
		if p.Recall >= recall && p.QPS > best {
			best = p.QPS
			found = true
		}
	}
	if !found {
		return 0
	}
	return best
}

// Table renders the curves as an aligned text table: one block per engine with
// its swept points, then a summary of QPS at recall 0.90/0.95/0.99.
func Table(curves []Curve) string {
	var b strings.Builder
	for _, c := range curves {
		fmt.Fprintf(&b, "%s  [%s, %s, %s]\n", c.Engine, c.Bridge, c.Dataset, c.Profile)
		fmt.Fprintf(&b, "  %-10s %-12s %-10s %-10s\n", "recall", "qps", "p50_ms", "p99_ms")
		for _, p := range c.Points {
			fmt.Fprintf(&b, "  %-10.4f %-12.1f %-10.3f %-10.3f\n", p.Recall, p.QPS, p.P50, p.P99)
		}
		b.WriteString("\n")
	}
	fmt.Fprintf(&b, "QPS at fixed recall (higher is better)\n")
	fmt.Fprintf(&b, "  %-14s %-12s %-12s %-12s\n", "engine", "r>=0.90", "r>=0.95", "r>=0.99")
	for _, c := range curves {
		fmt.Fprintf(&b, "  %-14s %-12.1f %-12.1f %-12.1f\n",
			c.Engine, c.QPSAtRecall(0.90), c.QPSAtRecall(0.95), c.QPSAtRecall(0.99))
	}
	return b.String()
}

// Markdown renders the QPS-at-fixed-recall comparison as a markdown table for
// pasting into docs and PRs.
func Markdown(curves []Curve) string {
	var b strings.Builder
	b.WriteString("| engine | bridge | QPS@0.90 | QPS@0.95 | QPS@0.99 |\n")
	b.WriteString("|--------|--------|---------:|---------:|---------:|\n")
	for _, c := range curves {
		fmt.Fprintf(&b, "| %s | %s | %.0f | %.0f | %.0f |\n",
			c.Engine, c.Bridge, c.QPSAtRecall(0.90), c.QPSAtRecall(0.95), c.QPSAtRecall(0.99))
	}
	return b.String()
}

// palette is a small fixed color set so engines get stable, distinct lines.
var palette = []string{"#2563eb", "#dc2626", "#16a34a", "#9333ea", "#ea580c", "#0891b2"}

// SVG renders the recall-vs-QPS Pareto plot. Recall is linear on x in [minRecall,1],
// QPS is log-scaled on y. The output is a standalone SVG string.
func SVG(curves []Curve, title string) string {
	const w, h = 760, 480
	const ml, mr, mt, mb = 70, 150, 50, 50
	const pw, ph = w - ml - mr, h - mt - mb
	pwf, phf := float64(pw), float64(ph)

	minR, maxR := 1.0, 0.0
	minQ, maxQ := math.MaxFloat64, 0.0
	for _, c := range curves {
		for _, p := range c.Points {
			if p.Recall < minR {
				minR = p.Recall
			}
			if p.Recall > maxR {
				maxR = p.Recall
			}
			if p.QPS > 0 && p.QPS < minQ {
				minQ = p.QPS
			}
			if p.QPS > maxQ {
				maxQ = p.QPS
			}
		}
	}
	if maxR <= minR {
		minR, maxR = 0, 1
	}
	if minQ >= maxQ || minQ == math.MaxFloat64 {
		minQ, maxQ = 1, 10
	}
	// pad the recall axis a touch
	span := maxR - minR
	minR -= span * 0.05
	maxR += span * 0.02
	if maxR > 1 {
		maxR = 1.0
	}
	logMin, logMax := math.Log10(minQ), math.Log10(maxQ)
	if logMax <= logMin {
		logMax = logMin + 1
	}

	xOf := func(r float64) float64 { return ml + (r-minR)/(maxR-minR)*pwf }
	yOf := func(q float64) float64 {
		if q <= 0 {
			q = minQ
		}
		return mt + phf - (math.Log10(q)-logMin)/(logMax-logMin)*phf
	}

	var b strings.Builder
	fmt.Fprintf(&b, `<svg xmlns="http://www.w3.org/2000/svg" width="%d" height="%d" font-family="sans-serif" font-size="12">`, w, h)
	fmt.Fprintf(&b, `<rect width="%d" height="%d" fill="white"/>`, w, h)
	fmt.Fprintf(&b, `<text x="%d" y="24" font-size="15" font-weight="bold">%s</text>`, ml, escape(title))

	// axes
	fmt.Fprintf(&b, `<line x1="%d" y1="%d" x2="%d" y2="%d" stroke="#333"/>`, ml, mt, ml, mt+ph)
	fmt.Fprintf(&b, `<line x1="%d" y1="%d" x2="%d" y2="%d" stroke="#333"/>`, ml, mt+ph, ml+pw, mt+ph)

	// x gridlines (recall)
	for i := 0; i <= 5; i++ {
		r := minR + (maxR-minR)*float64(i)/5
		x := xOf(r)
		fmt.Fprintf(&b, `<line x1="%.1f" y1="%d" x2="%.1f" y2="%d" stroke="#eee"/>`, x, mt, x, mt+ph)
		fmt.Fprintf(&b, `<text x="%.1f" y="%d" text-anchor="middle">%.3f</text>`, x, mt+ph+18, r)
	}
	// y gridlines (log qps) at each decade
	for dec := math.Ceil(logMin); dec <= logMax; dec++ {
		q := math.Pow(10, dec)
		y := yOf(q)
		fmt.Fprintf(&b, `<line x1="%d" y1="%.1f" x2="%d" y2="%.1f" stroke="#eee"/>`, ml, y, ml+pw, y)
		fmt.Fprintf(&b, `<text x="%d" y="%.1f" text-anchor="end">%s</text>`, ml-6, y+4, siQPS(q))
	}
	fmt.Fprintf(&b, `<text x="%d" y="%d" text-anchor="middle">recall@k</text>`, ml+pw/2, h-12)
	fmt.Fprintf(&b, `<text x="16" y="%d" text-anchor="middle" transform="rotate(-90 16 %d)">QPS</text>`, mt+ph/2, mt+ph/2)

	// curves
	for i, c := range curves {
		col := palette[i%len(palette)]
		var path strings.Builder
		for j, p := range c.Points {
			cmd := "L"
			if j == 0 {
				cmd = "M"
			}
			fmt.Fprintf(&path, "%s%.1f %.1f ", cmd, xOf(p.Recall), yOf(p.QPS))
		}
		fmt.Fprintf(&b, `<path d="%s" fill="none" stroke="%s" stroke-width="2"/>`, strings.TrimSpace(path.String()), col)
		for _, p := range c.Points {
			fmt.Fprintf(&b, `<circle cx="%.1f" cy="%.1f" r="3" fill="%s"/>`, xOf(p.Recall), yOf(p.QPS), col)
		}
		ly := mt + 10 + i*18
		fmt.Fprintf(&b, `<rect x="%d" y="%d" width="12" height="12" fill="%s"/>`, ml+pw+14, ly-10, col)
		fmt.Fprintf(&b, `<text x="%d" y="%d">%s</text>`, ml+pw+30, ly, escape(c.Engine))
	}
	b.WriteString(`</svg>`)
	return b.String()
}

func siQPS(q float64) string {
	switch {
	case q >= 1e6:
		return fmt.Sprintf("%gM", q/1e6)
	case q >= 1e3:
		return fmt.Sprintf("%gk", q/1e3)
	default:
		return fmt.Sprintf("%g", q)
	}
}

func escape(s string) string {
	r := strings.NewReplacer("&", "&amp;", "<", "&lt;", ">", "&gt;")
	return r.Replace(s)
}
