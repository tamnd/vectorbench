package site

import (
	"strings"
	"testing"

	"github.com/tamnd/vectorbench/result"
)

// TestRelabelInvariance is the mechanical proof that the generator has no
// home-field advantage. It takes a set of summaries, relabels every engine_id and
// engine_display by a bijection, regenerates the site, and asserts the rendered
// ranking page is byte-identical to the original once the labels are substituted
// back. If any branch treated the string "vec" differently from "qdrant", the two
// renderings would diverge by more than the labels and this test would fail. See
// doc 08 section 7.4.
func TestRelabelInvariance(t *testing.T) {
	// A bijection over the engine ids and display names in the fixture.
	idMap := map[string]string{
		"vec":   "zeta",
		"faiss": "alpha",
	}
	displayMap := map[string]string{
		"vec (HNSW)":     "Zeta (graph)",
		"FAISS (IVF-PQ)": "Alpha (coarse)",
	}

	orig := twoEngineSummaries()
	relabeled := relabelSummaries(orig, idMap, displayMap)

	origPage := buildRankingPage(t, orig)
	relabeledPage := buildRankingPage(t, relabeled)

	// Substitute the relabeled labels back to their originals in the relabeled
	// page. After that substitution the two pages must be byte-identical: the only
	// thing that changed was the labels, never the ranking, the order, the
	// asterisks, or the struck-through row.
	restored := relabeledPage
	for from, to := range invert(idMap) {
		restored = strings.ReplaceAll(restored, from, to)
	}
	for from, to := range invert(displayMap) {
		restored = strings.ReplaceAll(restored, from, to)
	}

	if restored != origPage {
		t.Fatalf("ranking page changed by more than the labels:\n--- original ---\n%s\n--- restored ---\n%s",
			origPage, restored)
	}
}

// buildRankingPage builds the site from summaries and returns the one
// (dataset, workload) ranking page as a string. The fixture has a single page.
func buildRankingPage(t *testing.T, sums []result.RunResult) string {
	t.Helper()
	dir := t.TempDir()
	if _, err := BuildSite(sums, SiteOptions{OutDir: dir, RecallFloor: 0.95}); err != nil {
		t.Fatalf("BuildSite: %v", err)
	}
	return readFile(t, dir+"/datasets/sift-128-euclidean/static-ann/index.html")
}

// relabelSummaries returns a copy of the summaries with every engine id and
// engine display rewritten through the given maps, including the build ids the
// fixture derives from the engine id, so the relabeled run is internally
// consistent.
func relabelSummaries(sums []result.RunResult, idMap, displayMap map[string]string) []result.RunResult {
	out := make([]result.RunResult, 0, len(sums))
	for _, run := range sums {
		r := run
		r.Builds = relabelBuilds(run.Builds, idMap)
		r.Curves = relabelCurves(run.Curves, idMap, displayMap)
		out = append(out, r)
	}
	return out
}

func relabelBuilds(builds []result.BuildResult, idMap map[string]string) []result.BuildResult {
	out := make([]result.BuildResult, 0, len(builds))
	for _, b := range builds {
		nb := b
		if id, ok := idMap[b.EngineID]; ok {
			nb.EngineID = id
		}
		nb.BuildID = relabelBuildID(b.BuildID, idMap)
		out = append(out, nb)
	}
	return out
}

func relabelCurves(curves []result.ParetoCurve, idMap, displayMap map[string]string) []result.ParetoCurve {
	out := make([]result.ParetoCurve, 0, len(curves))
	for _, c := range curves {
		nc := c
		if id, ok := idMap[c.EngineID]; ok {
			nc.EngineID = id
		}
		if d, ok := displayMap[c.EngineDisplay]; ok {
			nc.EngineDisplay = d
		}
		nc.BuildID = relabelBuildID(c.BuildID, idMap)
		out = append(out, nc)
	}
	return out
}

// relabelBuildID rewrites the engine part of a "build-<engine>" id so the build
// lookup still matches after the curve's engine id is rewritten.
func relabelBuildID(buildID string, idMap map[string]string) string {
	for from, to := range idMap {
		if buildID == "build-"+from {
			return "build-" + to
		}
	}
	return buildID
}

// invert returns the inverse of a bijection.
func invert(m map[string]string) map[string]string {
	out := make(map[string]string, len(m))
	for k, v := range m {
		out[v] = k
	}
	return out
}
