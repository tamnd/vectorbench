package site

import (
	"math"
	"sort"

	"github.com/tamnd/vectorbench/result"
)

// entry is one row of a leaderboard table and one engine's curve on a plot. It
// carries the rank projection (QPS at the page's recall floor), the flags that
// decorate it, and the run references that make it reproducible. The engine is
// just an engine_id string among many: nothing here treats one engine specially.
type entry struct {
	EngineID      string
	EngineDisplay string

	// RankQPS is the QPS the engine's frontier reaches at the page's recall floor,
	// the value the default sort orders on. It is NaN when the engine never reaches
	// the floor, which sorts last.
	RankQPS float64

	// Best operating point at or above the floor, for the table columns.
	BestRecall float64
	BestP50MS  float64
	BestP99MS  float64

	// BuildTimeS and IndexSizeBytes come from the build the curve queried.
	BuildTimeS     float64
	IndexSizeBytes int64
	BuildPeakRSS   int64

	// Disqualified is true when any flag on the curve is a disqualify: the entry is
	// kept on the page struck through but greyed out of the ranking and never on
	// the frontier line.
	Disqualified bool

	// WarnFlags decorate the engine name with a superscript asterisk and appear in
	// the mandatory per-page legend. InfoFlags render as small badges.
	WarnFlags  []result.Flag
	InfoFlags  []result.Flag
	DisqFlags  []result.Flag
	AsteriskNo int // 1-based asterisk index for warn flags, 0 when none

	RunID          string
	LockfileDigest string
	EnvRef         string
	ReproduceCmd   string
	HasPlan        bool
}

// curveFlags returns the flags carried on a curve plus the flags carried on any
// of its points, deduplicated by code. The reporter aggregates point flags up to
// the curve, but a curve assembled by hand may carry them only on points, so a
// page collects from both places.
func curveFlags(c result.ParetoCurve) []result.Flag {
	seen := map[string]bool{}
	var out []result.Flag
	add := func(fs []result.Flag) {
		for _, f := range fs {
			if seen[f.Code] {
				continue
			}
			seen[f.Code] = true
			out = append(out, f)
		}
	}
	add(c.Flags)
	for _, p := range c.Points {
		add(p.Flags)
	}
	return out
}

// newEntry reduces one curve to a table row at the given recall floor. The QPS at
// the floor is read from the curve's frontier by the same projection the report
// package uses, the highest QPS the curve reaches at or above the floor.
func newEntry(cr curveWithRun, floor float64) entry {
	c := cr.Curve
	e := entry{
		EngineID:       c.EngineID,
		EngineDisplay:  c.EngineDisplay,
		RunID:          cr.Run.RunID,
		LockfileDigest: cr.Run.LockfileDigest,
		EnvRef:         cr.Run.Environment.VectorbenchSHA,
		HasPlan:        cr.Run.PlanInline != nil || cr.Run.PlanID != "",
	}
	for _, f := range curveFlags(c) {
		switch f.Severity {
		case result.SeverityDisqualify:
			e.DisqFlags = append(e.DisqFlags, f)
		case result.SeverityWarn:
			e.WarnFlags = append(e.WarnFlags, f)
		default:
			e.InfoFlags = append(e.InfoFlags, f)
		}
	}
	e.Disqualified = len(e.DisqFlags) > 0

	e.RankQPS = qpsAtFloor(c, floor)
	e.BestRecall, e.BestP50MS, e.BestP99MS = bestPointAtFloor(c, floor)

	// Build cost from the curve's run, matched by build id.
	for _, b := range cr.Run.Builds {
		if b.BuildID == c.BuildID {
			e.BuildTimeS = b.BuildTimeS
			e.IndexSizeBytes = b.IndexSizeBytes
			e.BuildPeakRSS = b.BuildPeakRSSBytes
			break
		}
	}

	// Reproduce command and env ref come from the curve's first point record when
	// the run exposes them through the comparison shape; the run-level lockfile and
	// plan already gate inclusion, so the per-entry command is best-effort.
	e.ReproduceCmd = reproduceCmd(cr.Run, c)
	return e
}

// qpsAtFloor returns the highest QPS the curve reaches at or above the floor,
// counting only points that are not disqualified and not below the floor. A
// disqualified curve never contributes a rank number, so it returns NaN.
func qpsAtFloor(c result.ParetoCurve, floor float64) float64 {
	if result.Disqualifies(c.Flags) {
		return math.NaN()
	}
	best := math.NaN()
	for _, p := range c.Points {
		if result.Disqualifies(p.Flags) {
			continue
		}
		if p.RecallAtK < floor {
			continue
		}
		if math.IsNaN(best) || p.QPS > best {
			best = p.QPS
		}
	}
	return best
}

// bestPointAtFloor returns the recall and latency of the highest-QPS point at or
// above the floor, the operating point the rank number corresponds to.
func bestPointAtFloor(c result.ParetoCurve, floor float64) (recall, p50, p99 float64) {
	best := math.NaN()
	for _, p := range c.Points {
		if result.Disqualifies(p.Flags) || p.RecallAtK < floor {
			continue
		}
		if math.IsNaN(best) || p.QPS > best {
			best = p.QPS
			recall, p50, p99 = p.RecallAtK, p.P50MS, p.P99MS
		}
	}
	return recall, p50, p99
}

// reproduceCmd recovers the reproduce command for a curve. The run environment
// block does not carry it directly, so a hand-built fixture may leave it empty;
// the run's plan path and lockfile path are enough to reconstruct the canonical
// invocation when the literal command is absent.
func reproduceCmd(run result.RunResult, c result.ParetoCurve) string {
	if run.PlanPath == "" && run.LockfilePath == "" {
		return ""
	}
	cmd := "vectorbench run"
	if run.PlanPath != "" {
		cmd += " --plan " + run.PlanPath
	}
	cmd += " --engine " + c.EngineID
	if run.LockfilePath != "" {
		cmd += " --lockfile " + run.LockfilePath
	}
	return cmd
}

// sortEntries orders the curves of a page by the default rank rule: QPS at the
// recall floor descending, ties broken by engine_id alphabetically ascending.
// Disqualified curves and curves that never reach the floor have a NaN rank and
// sort to the bottom, still ordered among themselves by engine_id so the order is
// total and deterministic. This rule is the same for every engine_id string,
// which is the whole point: there is no home engine. See doc 08 section 7.4.
func sortEntries(group []curveWithRun, floor float64) {
	sort.SliceStable(group, func(i, j int) bool {
		qi := qpsAtFloor(group[i].Curve, floor)
		qj := qpsAtFloor(group[j].Curve, floor)
		// Curves that miss the floor sort after curves that make it.
		ni, nj := math.IsNaN(qi), math.IsNaN(qj)
		if ni != nj {
			return nj // i before j when j is the NaN one
		}
		if !ni && qi != qj {
			return qi > qj
		}
		return group[i].Curve.EngineID < group[j].Curve.EngineID
	})
}
