package site

import (
	"os"
	"path/filepath"
	"sort"

	"github.com/tamnd/vectorbench/result"
)

// engineView is the data the engine template renders: every curve the engine
// appears on across datasets and workloads.
type engineView struct {
	Title         string
	RootRel       string
	EngineID      string
	EngineDisplay string
	Floor         float64
	Appearances   []engineAppearance
}

// engineAppearance is one curve an engine appears on, on the engine page.
type engineAppearance struct {
	Dataset      string
	Workload     string
	RankQPS      string
	BestRecall   float64
	Badges       []string
	Asterisk     string
	Disqualified bool
	PageHref     string
}

// writeEnginePages writes one page per engine id, aggregating every curve that
// engine appears on. The engines are written in sorted id order and every
// appearance is sorted by (dataset, workload) so the output is deterministic. No
// engine id is treated specially here. See doc 08 sections 7.1 and 7.4.
func writeEnginePages(idx dwIndex, opts SiteOptions) error {
	byEngine := map[string][]engineAppearance{}
	display := map[string]string{}
	for _, key := range idx.keys() {
		for _, cr := range idx.curves[key] {
			e := newEntry(cr, opts.RecallFloor)
			display[e.EngineID] = e.EngineDisplay
			byEngine[e.EngineID] = append(byEngine[e.EngineID], engineAppearance{
				Dataset:      key.Dataset,
				Workload:     key.Workload,
				RankQPS:      rankString(e.RankQPS),
				BestRecall:   e.BestRecall,
				Badges:       flagBadges(e),
				Asterisk:     asteriskMarker(e),
				Disqualified: e.Disqualified,
				PageHref:     "../../" + href("datasets", key.Dataset, key.Workload, "index.html"),
			})
		}
	}
	ids := make([]string, 0, len(byEngine))
	for id := range byEngine {
		ids = append(ids, id)
	}
	sort.Strings(ids)
	for _, id := range ids {
		apps := byEngine[id]
		sort.SliceStable(apps, func(i, j int) bool {
			if apps[i].Dataset != apps[j].Dataset {
				return apps[i].Dataset < apps[j].Dataset
			}
			return apps[i].Workload < apps[j].Workload
		})
		v := engineView{
			Title:         id,
			RootRel:       "../../",
			EngineID:      id,
			EngineDisplay: display[id],
			Floor:         opts.RecallFloor,
			Appearances:   apps,
		}
		dir := filepath.Join(opts.OutDir, "engines", id)
		if err := os.MkdirAll(dir, 0o755); err != nil {
			return err
		}
		if err := renderTemplate(filepath.Join(dir, "index.html"), "engine", v); err != nil {
			return err
		}
	}
	return nil
}

// runView is the data the run template renders: the run identity and a link to
// its records.jsonl.
type runView struct {
	Title              string
	RootRel            string
	RunID              string
	StartedAt          string
	FinishedAt         string
	VectorbenchVersion string
	VectorbenchSHA     string
	PlanLabel          string
	LockfileDigest     string
	LockfileShort      string
	RecordsRef         string
	RecordsHref        string
	RecordCount        int
	FailureCount       int
}

// writeRunPages writes one page per run id, each linking to that run's
// records.jsonl. Runs are written in sorted id order so the output is
// deterministic. Timestamps come from the run data, never from generation time.
func writeRunPages(summaries []result.RunResult, opts SiteOptions) error {
	runs := append([]result.RunResult(nil), summaries...)
	sort.SliceStable(runs, func(i, j int) bool { return runs[i].RunID < runs[j].RunID })
	for _, run := range runs {
		plan := ""
		if run.PlanInline != nil {
			plan = "plan_inline"
		} else if run.PlanID != "" {
			plan = run.PlanID
		}
		recordsRef := run.RecordsRef
		if recordsRef == "" {
			recordsRef = "records.jsonl"
		}
		v := runView{
			Title:              "run " + run.RunID,
			RootRel:            "../../",
			RunID:              run.RunID,
			StartedAt:          run.StartedAt.UTC().Format("2006-01-02T15:04:05Z"),
			FinishedAt:         run.FinishedAt.UTC().Format("2006-01-02T15:04:05Z"),
			VectorbenchVersion: run.VectorbenchVersion,
			VectorbenchSHA:     run.VectorbenchSHA,
			PlanLabel:          plan,
			LockfileDigest:     run.LockfileDigest,
			LockfileShort:      shortDigest(run.LockfileDigest),
			RecordsRef:         recordsRef,
			RecordsHref:        "../../" + href("data", run.RunID, recordsRef),
			RecordCount:        run.RecordCount,
			FailureCount:       run.FailureCount,
		}
		dir := filepath.Join(opts.OutDir, "runs", run.RunID)
		if err := os.MkdirAll(dir, 0o755); err != nil {
			return err
		}
		if err := renderTemplate(filepath.Join(dir, "index.html"), "run", v); err != nil {
			return err
		}
	}
	return nil
}

// indexView is the landing page data: a dataset-by-workload matrix and the list
// of engines and links.
type indexView struct {
	Title     string
	Workloads []string
	Datasets  []datasetRow
	Engines   []engineLink
}

// datasetRow is one row of the landing matrix: a dataset and one cell per
// workload column.
type datasetRow struct {
	Name  string
	Cells []matrixCell
}

// matrixCell is one (dataset, workload) cell of the landing matrix.
type matrixCell struct {
	Present     bool
	Href        string
	EngineCount int
}

// engineLink is one entry in the engine list on the landing page.
type engineLink struct {
	Display string
	Href    string
}

// writeIndex writes the landing page: the dataset-by-workload matrix linking into
// every page, the engine list, and links to methodology and data. The workload
// columns and dataset rows are sorted so the matrix is deterministic.
func writeIndex(idx dwIndex, opts SiteOptions) error {
	datasetsSet := map[string]bool{}
	workloadsSet := map[string]bool{}
	enginesSet := map[string]string{}
	cell := map[dwKey]int{}
	for _, key := range idx.keys() {
		datasetsSet[key.Dataset] = true
		workloadsSet[key.Workload] = true
		cell[key] = len(idx.curves[key])
		for _, cr := range idx.curves[key] {
			enginesSet[cr.Curve.EngineID] = cr.Curve.EngineDisplay
		}
	}
	workloads := sortedKeys(workloadsSet)
	datasets := sortedKeys(datasetsSet)

	v := indexView{Title: "vectorbench leaderboard", Workloads: workloads}
	for _, ds := range datasets {
		row := datasetRow{Name: ds}
		for _, wl := range workloads {
			key := dwKey{Dataset: ds, Workload: wl}
			n, ok := cell[key]
			row.Cells = append(row.Cells, matrixCell{
				Present:     ok,
				Href:        href("datasets", ds, wl, "index.html"),
				EngineCount: n,
			})
		}
		v.Datasets = append(v.Datasets, row)
	}
	engineIDs := make([]string, 0, len(enginesSet))
	for id := range enginesSet {
		engineIDs = append(engineIDs, id)
	}
	sort.Strings(engineIDs)
	for _, id := range engineIDs {
		v.Engines = append(v.Engines, engineLink{
			Display: enginesSet[id],
			Href:    href("engines", id, "index.html"),
		})
	}
	return renderTemplate(filepath.Join(opts.OutDir, "index.html"), "index", v)
}

// writeMethodology writes the methodology page, the rules every number on the
// site was produced under.
func writeMethodology(opts SiteOptions) error {
	v := struct{ Title, RootRel string }{Title: "Methodology", RootRel: ""}
	return renderTemplate(filepath.Join(opts.OutDir, "methodology.html"), "methodology", v)
}

// writeDataNote drops a README into data/ explaining what the directory holds:
// the summary.json and records.jsonl files the site renders, downloadable. The
// generator references these files; the run writer is what populates them.
func writeDataNote(opts SiteOptions) error {
	dir := filepath.Join(opts.OutDir, "data")
	if err := os.MkdirAll(dir, 0o755); err != nil {
		return err
	}
	note := "This directory holds the summary.json and records.jsonl files the leaderboard renders.\n" +
		"Each run has its own subdirectory keyed by run id. The pages above are the rendering of these files;\n" +
		"regenerate the site from the same files and you get the same pages.\n"
	return os.WriteFile(filepath.Join(dir, "README.txt"), []byte(note), 0o644)
}

// sortedKeys returns the keys of a set in ascending order.
func sortedKeys(set map[string]bool) []string {
	out := make([]string, 0, len(set))
	for k := range set {
		out = append(out, k)
	}
	sort.Strings(out)
	return out
}
