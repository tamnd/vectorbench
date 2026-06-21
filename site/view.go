package site

// This file holds the view structs the templates render. Keeping the view shape
// separate from the page model lets the templates stay simple and lets the
// no-special-casing test compare rendered HTML against a relabeled run without
// reaching into template internals.

// pageView is the data the dataset_workload template renders.
type pageView struct {
	Title    string
	Dataset  string
	Workload string
	Floor    float64
	RootRel  string // relative path back to site root, e.g. "../../../"

	Plots []plotView
	Rows  []rowView

	LegendWarn []legendItem
	LegendDisq []legendItem
}

// plotView is one plot reference on a page.
type plotView struct {
	File  string
	Title string
}

// rowView is one rendered table row.
type rowView struct {
	EngineID      string
	EngineDisplay string
	Asterisk      string // "" or "*", "**", ...
	Badges        []string
	RankQPS       string
	BestRecall    float64
	P50MS         float64
	P99MS         float64
	BuildTimeS    float64
	IndexMB       float64
	Disqualified  bool

	RunHref        string
	PlanLabel      string
	LockfileDigest string
	LockfileShort  string
	EnvRef         string
	ReproduceCmd   string
}

// viewData turns a page into the pageView its template renders.
func (p page) viewData() pageView {
	v := pageView{
		Title:      p.Dataset + " / " + p.Workload,
		Dataset:    p.Dataset,
		Workload:   p.Workload,
		Floor:      p.Floor,
		RootRel:    "../../../",
		LegendWarn: p.LegendWarn,
		LegendDisq: p.LegendDisq,
	}
	for _, pl := range p.Plots {
		v.Plots = append(v.Plots, plotView{File: pl.File, Title: pl.Title})
	}
	for _, e := range p.Entries {
		v.Rows = append(v.Rows, rowView{
			EngineID:       e.EngineID,
			EngineDisplay:  e.EngineDisplay,
			Asterisk:       asteriskMarker(e),
			Badges:         flagBadges(e),
			RankQPS:        rankString(e.RankQPS),
			BestRecall:     e.BestRecall,
			P50MS:          e.BestP50MS,
			P99MS:          e.BestP99MS,
			BuildTimeS:     e.BuildTimeS,
			IndexMB:        float64(e.IndexSizeBytes) / 1e6,
			Disqualified:   e.Disqualified,
			RunHref:        p.RootRel() + href("runs", e.RunID, "index.html"),
			PlanLabel:      planLabel(e),
			LockfileDigest: e.LockfileDigest,
			LockfileShort:  shortDigest(e.LockfileDigest),
			EnvRef:         e.EnvRef,
			ReproduceCmd:   e.ReproduceCmd,
		})
	}
	return v
}

// RootRel returns the relative path from a dataset_workload page back to the site
// root. The page lives three directories deep under OutDir.
func (p page) RootRel() string { return "../../../" }

// asteriskMarker returns the asterisk run for an entry, or empty when it carries
// no warn flag.
func asteriskMarker(e entry) string {
	if e.AsteriskNo == 0 {
		return ""
	}
	return asterisks(e.AsteriskNo)
}

// planLabel describes how the entry's plan is available: inline in the run
// summary, by plan id, or absent. An entry with no plan would have been dropped,
// so this is always one of the first two.
func planLabel(e entry) string {
	if e.HasPlan {
		return "plan_inline"
	}
	return ""
}
