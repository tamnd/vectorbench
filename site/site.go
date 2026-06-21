// Package site generates the static leaderboard from a set of V1 RunResult
// summaries. The leaderboard is plain HTML and a reference to the SVG plots the
// report package owns, hostable on any static host with no backend and no
// database. Static is a trust property: the site is the rendering of checked-in
// result files, so anyone can regenerate it from the same inputs and get the
// same pages, and there is no live server that could be quietly editing numbers.
// See bench spec doc 08 section 7.
package site

import (
	"fmt"
	"os"
	"path/filepath"
	"sort"

	"github.com/tamnd/vectorbench/result"
)

// SiteOptions configures a leaderboard build. OutDir is where the site tree is
// written. RecallFloor is the recall@k threshold the default ranking projects
// QPS at, commonly 0.95 to match the vec SLO; it is applied per view at render
// time, never stored into a curve. Logger receives one line per dropped entry
// when set; when nil the dropped entries are still returned by BuildSite for the
// caller to inspect.
type SiteOptions struct {
	OutDir      string
	RecallFloor float64
	Logger      func(string)
}

// defaultRecallFloor is the floor used when SiteOptions leaves it at zero.
const defaultRecallFloor = 0.95

// Dropped records one curve left off the leaderboard because it could not be
// traced back to a plan, a lockfile, and an environment. The leaderboard never
// shows a number with no lineage, so a curve missing any of the three is dropped
// and reported rather than silently included. See doc 08 section 7.2.
type Dropped struct {
	RunID    string
	EngineID string
	Dataset  string
	Workload string
	Reason   string
}

// BuildSite generates the static leaderboard from a set of run summaries. It is a
// pure function of its inputs: the same summaries in produce the same bytes out,
// because every timestamp on a page comes from the run data and nothing reads the
// wall clock. The returned slice lists curves dropped for missing provenance.
// See doc 08 section 7.5.
func BuildSite(summaries []result.RunResult, opts SiteOptions) ([]Dropped, error) {
	if opts.RecallFloor == 0 {
		opts.RecallFloor = defaultRecallFloor
	}

	// Build the per-(dataset, workload) index and collect the entries dropped for
	// missing provenance along the way.
	idx, dropped := indexByDatasetWorkload(summaries)
	for _, d := range dropped {
		if opts.Logger != nil {
			opts.Logger(fmt.Sprintf("dropped run=%s engine=%s %s/%s: %s",
				d.RunID, d.EngineID, d.Dataset, d.Workload, d.Reason))
		}
	}

	if err := os.MkdirAll(opts.OutDir, 0o755); err != nil {
		return dropped, err
	}

	// Render and write one page per (dataset, workload). validate fails the build
	// if a flagged entry is rendered without its asterisk legend present.
	for _, key := range idx.keys() {
		page := renderDatasetWorkloadPage(key, idx.curves[key], opts)
		if err := page.validate(); err != nil {
			return dropped, err
		}
		if err := page.writeHTML(opts.OutDir); err != nil {
			return dropped, err
		}
	}

	if err := writeEnginePages(idx, opts); err != nil {
		return dropped, err
	}
	if err := writeRunPages(summaries, opts); err != nil {
		return dropped, err
	}
	if err := writeIndex(idx, opts); err != nil {
		return dropped, err
	}
	if err := writeMethodology(opts); err != nil {
		return dropped, err
	}
	if err := writeDataNote(opts); err != nil {
		return dropped, err
	}
	return dropped, nil
}

// dwKey names one (dataset, workload) page.
type dwKey struct {
	Dataset  string
	Workload string
}

// dwIndex holds the curves grouped by (dataset, workload), plus the source run
// for each curve so a page can link back to a run's records. The keys are kept
// sorted-on-demand so iteration order is stable and the output is deterministic.
type dwIndex struct {
	curves map[dwKey][]curveWithRun
}

// curveWithRun carries a curve together with the run it came from, so the page
// can reach the run's plan, lockfile, environment, and records reference.
type curveWithRun struct {
	Curve result.ParetoCurve
	Run   result.RunResult
}

// keys returns the (dataset, workload) keys in a stable order: dataset then
// workload, both ascending.
func (x dwIndex) keys() []dwKey {
	out := make([]dwKey, 0, len(x.curves))
	for k := range x.curves {
		out = append(out, k)
	}
	sort.Slice(out, func(i, j int) bool {
		if out[i].Dataset != out[j].Dataset {
			return out[i].Dataset < out[j].Dataset
		}
		return out[i].Workload < out[j].Workload
	})
	return out
}

// indexByDatasetWorkload groups every curve in every summary into its (dataset,
// workload) page. A curve whose run cannot be traced to a plan, a lockfile, and
// an environment is dropped and recorded, never grouped. The drop check looks at
// the run that owns the curve, since the plan, lockfile, and environment all live
// at run level. See doc 08 section 7.2.
func indexByDatasetWorkload(summaries []result.RunResult) (dwIndex, []Dropped) {
	idx := dwIndex{curves: map[dwKey][]curveWithRun{}}
	var dropped []Dropped
	for _, run := range summaries {
		for _, c := range run.Curves {
			if reason := missingProvenance(run); reason != "" {
				dropped = append(dropped, Dropped{
					RunID:    run.RunID,
					EngineID: c.EngineID,
					Dataset:  c.DatasetID,
					Workload: c.WorkloadID,
					Reason:   reason,
				})
				continue
			}
			key := dwKey{Dataset: c.DatasetID, Workload: c.WorkloadID}
			idx.curves[key] = append(idx.curves[key], curveWithRun{Curve: c, Run: run})
		}
	}
	// Sort each group deterministically by the default ranking rule so the rest of
	// the generator never has to re-sort and two builds agree byte for byte. The
	// page re-sorts at the view's floor later; this initial order only has to be
	// stable regardless of input order.
	for key := range idx.curves {
		group := idx.curves[key]
		sortEntries(group, defaultRecallFloor)
		idx.curves[key] = group
	}
	return idx, dropped
}

// missingProvenance reports the first missing reproducibility reference on a run,
// or empty when the run carries a plan, a lockfile, and an environment. A run
// carries its plan as PlanInline or PlanID, its lockfile as LockfileDigest, and
// its environment as the captured EnvironmentBlock (a zero CapturedAt means it
// was never captured).
func missingProvenance(run result.RunResult) string {
	if run.PlanInline == nil && run.PlanID == "" {
		return "no plan (plan_inline and plan_id both empty)"
	}
	if run.LockfileDigest == "" {
		return "no lockfile (lockfile_digest empty)"
	}
	if run.Environment.CapturedAt.IsZero() {
		return "no environment (environment block not captured)"
	}
	return ""
}

// href joins OutDir-relative path elements with forward slashes for use in
// hrefs, independent of the host filesystem separator.
func href(parts ...string) string {
	return filepath.ToSlash(filepath.Join(parts...))
}
