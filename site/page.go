package site

import (
	"fmt"
	"os"
	"path/filepath"

	"github.com/tamnd/vectorbench/result"
)

// plotRef names an expected SVG plot for a (dataset, workload) page. The report
// and plot packages own the actual SVG bytes; the site references the expected
// file names next to the page so a static host serves them when present. See doc
// 08 section 7.1.
type plotRef struct {
	File  string // recall_qps.svg, latency_cdf.svg, build_memory.svg
	Title string
}

// page is one rendered (dataset, workload) leaderboard page: the plot references,
// the ranked entries, the flag legend, and the relative output path. validate
// enforces the rule that a flagged entry may never be rendered without its
// asterisk legend. See doc 08 section 7.3.
type page struct {
	Dataset  string
	Workload string
	Floor    float64

	Plots   []plotRef
	Entries []entry

	// LegendWarn holds the warn flags shown in the mandatory asterisk legend, in
	// asterisk order. LegendDisq holds the disqualify reasons listed below it.
	LegendWarn []legendItem
	LegendDisq []legendItem

	relDir string // OutDir-relative directory for this page
}

// legendItem is one line of the asterisk legend: the asterisk marker (or the
// engine for a disqualify), the flag code, and its message.
type legendItem struct {
	Marker  string
	Engine  string
	Code    string
	Message string
	Ref     string
}

// renderDatasetWorkloadPage assembles the page for one (dataset, workload) from
// its curves. Entries are ranked by the default rule at the page's recall floor,
// warn flags get an asterisk number, and the legend is built from every flag any
// rendered entry carries. The plot file names are fixed; the report package
// writes the SVG bytes next to the page. See doc 08 sections 7.1 and 7.3.
func renderDatasetWorkloadPage(key dwKey, group []curveWithRun, opts SiteOptions) page {
	p := page{
		Dataset:  key.Dataset,
		Workload: key.Workload,
		Floor:    opts.RecallFloor,
		relDir:   href("datasets", key.Dataset, key.Workload),
		Plots: []plotRef{
			{File: "recall_qps.svg", Title: "Recall vs QPS"},
			{File: "latency_cdf.svg", Title: "Latency CDF"},
			{File: "build_memory.svg", Title: "Build time and index size"},
		},
	}

	// Re-sort at this page's floor so the ranking matches the floor the page shows.
	sortEntries(group, opts.RecallFloor)

	asterisk := 0
	for _, cr := range group {
		e := newEntry(cr, opts.RecallFloor)
		if len(e.WarnFlags) > 0 {
			asterisk++
			e.AsteriskNo = asterisk
			for _, f := range e.WarnFlags {
				p.LegendWarn = append(p.LegendWarn, legendItem{
					Marker:  asterisks(asterisk),
					Engine:  e.EngineDisplay,
					Code:    f.Code,
					Message: f.Message,
					Ref:     f.Ref,
				})
			}
		}
		for _, f := range e.DisqFlags {
			p.LegendDisq = append(p.LegendDisq, legendItem{
				Engine:  e.EngineDisplay,
				Code:    f.Code,
				Message: f.Message,
				Ref:     f.Ref,
			})
		}
		p.Entries = append(p.Entries, e)
	}
	return p
}

// hasFlaggedEntry reports whether any rendered entry carries a warn or disqualify
// flag, the entries that make the asterisk legend mandatory.
func (p page) hasFlaggedEntry() bool {
	for _, e := range p.Entries {
		if len(e.WarnFlags) > 0 || len(e.DisqFlags) > 0 {
			return true
		}
	}
	return false
}

// hasLegend reports whether the page carries an asterisk legend block.
func (p page) hasLegend() bool {
	return len(p.LegendWarn) > 0 || len(p.LegendDisq) > 0
}

// validate fails the build when a flagged entry is rendered without its legend
// present. The whole reason the flags are first-class in the schema is so the
// site cannot show a fast number while hiding the caveat that makes it fast. See
// doc 08 section 7.3.
func (p page) validate() error {
	if p.hasFlaggedEntry() && !p.hasLegend() {
		return fmt.Errorf("site: page %s/%s renders a flagged entry without its asterisk legend",
			p.Dataset, p.Workload)
	}
	return nil
}

// writeHTML renders the page to datasets/{dataset}/{workload}/index.html under
// OutDir.
func (p page) writeHTML(outDir string) error {
	dir := filepath.Join(outDir, filepath.FromSlash(p.relDir))
	if err := os.MkdirAll(dir, 0o755); err != nil {
		return err
	}
	return renderTemplate(filepath.Join(dir, "index.html"), "dataset_workload", p.viewData())
}

// asterisks returns n asterisks, so the second flagged engine reads "**", the
// third "***", which keeps the legend markers distinct without numbers.
func asterisks(n int) string {
	s := make([]byte, n)
	for i := range s {
		s[i] = '*'
	}
	return string(s)
}

// shortDigest trims a long digest to a readable prefix for display, keeping the
// full value in the link target.
func shortDigest(d string) string {
	const max = 19 // "sha256:" + 12 hex
	if len(d) <= max {
		return d
	}
	return d[:max] + "..."
}

// rankString formats a rank QPS for the table: a NaN (engine never reached the
// floor, or disqualified) reads as a dash, not a zero, because zero is a measured
// value and a dash is "not on the board at this floor".
func rankString(q float64) string {
	if q != q { // NaN
		return "-"
	}
	return fmt.Sprintf("%.0f", q)
}

// flagBadges returns the info-flag badge labels for an entry, in flag order.
func flagBadges(e entry) []string {
	out := make([]string, 0, len(e.InfoFlags))
	for _, f := range e.InfoFlags {
		out = append(out, badgeLabel(f))
	}
	return out
}

// badgeLabel maps a flag code to a short badge label for the info badges. An
// unregistered code falls back to its raw code so nothing is hidden.
func badgeLabel(f result.Flag) string {
	switch f.Code {
	case "network_engine":
		return "network"
	case "gpu_used":
		return "GPU"
	case "default_params":
		return "default-params"
	case "single_thread_only":
		return "single-thread"
	case "quantization_lossy":
		return "quantized"
	case "synthetic_dataset":
		return "synthetic"
	case "recall_below_floor":
		return "below-floor"
	default:
		return f.Code
	}
}
