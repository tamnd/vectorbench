package site

import (
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"github.com/tamnd/vectorbench/result"
)

// fixtureTime is a fixed timestamp so the fixtures carry run data, not the wall
// clock. BuildSite must never read time.Now, so every page timestamp traces here.
var fixtureTime = time.Date(2026, 6, 21, 9, 14, 55, 0, time.UTC)

// point builds one curve point.
func point(recall, qps, p50, p99 float64, flags ...result.Flag) result.CurvePoint {
	return result.CurvePoint{
		Effort:    map[string]any{"ef_search": int(qps)},
		RecallAtK: recall,
		QPS:       qps,
		P50MS:     p50,
		P99MS:     p99,
		Flags:     flags,
	}
}

// curve builds a curve for one engine on one dataset/workload, marking frontier
// the same way the reporter does.
func curve(engineID, display, dataset, workload string, pts []result.CurvePoint, flags ...result.Flag) result.ParetoCurve {
	c := result.ParetoCurve{
		SchemaVersion: result.SchemaVersion,
		CurveID:       engineID + "-" + dataset + "-" + workload,
		EngineID:      engineID,
		EngineDisplay: display,
		DatasetID:     dataset,
		WorkloadID:    workload,
		K:             10,
		ClientCount:   1,
		BuildID:       "build-" + engineID,
		Points:        pts,
		Flags:         flags,
	}
	// Recompute frontier on the assembled curve so OnFrontier matches dominance.
	rebuilt := result.BuildCurves(pointsToRecords(c))
	if len(rebuilt) == 1 {
		c.Points = rebuilt[0].Points
	}
	return c
}

// pointsToRecords turns a hand-built curve back into records so BuildCurves can
// mark the frontier deterministically.
func pointsToRecords(c result.ParetoCurve) []result.MeasurementRecord {
	var recs []result.MeasurementRecord
	for i, p := range c.Points {
		recs = append(recs, result.MeasurementRecord{
			RecordID:    c.EngineID + "-pt-" + string(rune('a'+i)),
			RunID:       "run-" + c.EngineID,
			BuildID:     c.BuildID,
			EngineID:    c.EngineID,
			DatasetID:   c.DatasetID,
			WorkloadID:  c.WorkloadID,
			K:           c.K,
			ClientCount: c.ClientCount,
			EffortKnob:  p.Effort,
			RecallAtK:   p.RecallAtK,
			QPS:         p.QPS,
			Latency:     result.LatencyDistribution{P50MS: p.P50MS, P99MS: p.P99MS},
			Flags:       p.Flags,
		})
	}
	return recs
}

// goodRun wraps curves in a run with full provenance: a plan, a lockfile, and a
// captured environment, so it passes the drop check.
func goodRun(runID string, curves ...result.ParetoCurve) result.RunResult {
	return result.RunResult{
		SchemaVersion:      result.SchemaVersion,
		RunID:              runID,
		StartedAt:          fixtureTime,
		FinishedAt:         fixtureTime.Add(time.Minute),
		VectorbenchSHA:     "3f9c1ab47e02d9c6a51b0f8e7d4c2a1b6e5f0d3c",
		VectorbenchVersion: "v0.3.1",
		PlanID:             "plan-" + runID,
		PlanPath:           "plans/static-ann/sift-128.yaml",
		PlanInline:         map[string]any{"plan": runID},
		LockfileDigest:     "sha256:7c4d01af",
		LockfilePath:       "lockfiles/2026-06.lock",
		Environment: result.EnvironmentBlock{
			CapturedAt:     fixtureTime,
			CPUModel:       "test-cpu",
			VectorbenchSHA: "3f9c1ab47e02d9c6a51b0f8e7d4c2a1b6e5f0d3c",
		},
		Builds: []result.BuildResult{
			{BuildID: "build-vec", EngineID: "vec", BuildTimeS: 71.4, IndexSizeBytes: 612368384, BuildPeakRSSBytes: 1844674400},
			{BuildID: "build-faiss", EngineID: "faiss", BuildTimeS: 40.2, IndexSizeBytes: 412368384, BuildPeakRSSBytes: 1044674400},
			{BuildID: "build-qdrant", EngineID: "qdrant", BuildTimeS: 90.1, IndexSizeBytes: 712368384, BuildPeakRSSBytes: 2044674400},
		},
		Curves:      curves,
		RecordsRef:  "records.jsonl",
		RecordCount: 12,
	}
}

// twoEngineSummaries builds a small two-engine fixture on one (dataset,
// workload): vec with a warn flag, faiss with a disqualify flag. The warn forces
// an asterisk legend; the disqualify forces a struck-through, greyed-out row.
func twoEngineSummaries() []result.RunResult {
	warn := result.NewFlag("default_params", "Engine ran with library defaults, not tuned for this dataset.")
	disq := result.NewFlag("oom_killed", "Build was OOM-killed at this scale.")

	vec := curve("vec", "vec (HNSW)", "sift-128-euclidean", "static-ann", []result.CurvePoint{
		point(0.92, 18000, 0.7, 2.1),
		point(0.96, 14000, 0.9, 3.8),
		point(0.99, 9000, 1.4, 6.0),
	}, warn)

	faiss := curve("faiss", "FAISS (IVF-PQ)", "sift-128-euclidean", "static-ann", []result.CurvePoint{
		point(0.95, 22000, 0.6, 1.9, disq),
		point(0.98, 16000, 0.8, 3.1, disq),
	}, disq)

	return []result.RunResult{goodRun("run-1", vec, faiss)}
}

func TestBuildSiteFileTree(t *testing.T) {
	dir := t.TempDir()
	dropped, err := BuildSite(twoEngineSummaries(), SiteOptions{OutDir: dir, RecallFloor: 0.95})
	if err != nil {
		t.Fatalf("BuildSite: %v", err)
	}
	if len(dropped) != 0 {
		t.Fatalf("expected no drops, got %v", dropped)
	}
	want := []string{
		"index.html",
		"methodology.html",
		"data/README.txt",
		"datasets/sift-128-euclidean/static-ann/index.html",
		"engines/vec/index.html",
		"engines/faiss/index.html",
		"runs/run-1/index.html",
	}
	for _, rel := range want {
		if _, err := os.Stat(filepath.Join(dir, filepath.FromSlash(rel))); err != nil {
			t.Errorf("missing expected file %s: %v", rel, err)
		}
	}

	pageHTML := readFile(t, filepath.Join(dir, "datasets", "sift-128-euclidean", "static-ann", "index.html"))
	for _, plot := range []string{"recall_qps.svg", "latency_cdf.svg", "build_memory.svg"} {
		if !strings.Contains(pageHTML, plot) {
			t.Errorf("page missing plot reference %s", plot)
		}
	}
	if !strings.Contains(pageHTML, "Asterisk legend") {
		t.Error("page with a flagged entry is missing the asterisk legend")
	}
	if !strings.Contains(pageHTML, `class="disq"`) {
		t.Error("disqualified entry should render struck through (class disq)")
	}
}

func TestFlaggedEntryWithoutLegendFailsValidate(t *testing.T) {
	warn := result.NewFlag("default_params", "library defaults")
	p := page{
		Dataset:  "d",
		Workload: "w",
		Entries:  []entry{{EngineID: "vec", WarnFlags: []result.Flag{warn}}},
		// LegendWarn deliberately left empty.
	}
	if err := p.validate(); err == nil {
		t.Fatal("validate should fail when a flagged entry has no legend")
	}
	p.LegendWarn = []legendItem{{Marker: "*", Code: "default_params", Message: "library defaults"}}
	if err := p.validate(); err != nil {
		t.Fatalf("validate should pass once the legend is present: %v", err)
	}
}

func TestMissingProvenanceDropped(t *testing.T) {
	vec := curve("vec", "vec (HNSW)", "sift-128-euclidean", "static-ann", []result.CurvePoint{
		point(0.96, 14000, 0.9, 3.8),
	})
	cases := []struct {
		name   string
		mutate func(*result.RunResult)
		reason string
	}{
		{"no plan", func(r *result.RunResult) { r.PlanInline = nil; r.PlanID = "" }, "no plan"},
		{"no lockfile", func(r *result.RunResult) { r.LockfileDigest = "" }, "no lockfile"},
		{"no env", func(r *result.RunResult) { r.Environment.CapturedAt = time.Time{} }, "no environment"},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			run := goodRun("run-x", vec)
			tc.mutate(&run)
			dir := t.TempDir()
			dropped, err := BuildSite([]result.RunResult{run}, SiteOptions{OutDir: dir})
			if err != nil {
				t.Fatalf("BuildSite: %v", err)
			}
			if len(dropped) != 1 {
				t.Fatalf("expected exactly one drop, got %d", len(dropped))
			}
			if !strings.Contains(dropped[0].Reason, tc.reason) {
				t.Errorf("drop reason %q does not mention %q", dropped[0].Reason, tc.reason)
			}
			// The dropped curve must not have produced a dataset page.
			if _, err := os.Stat(filepath.Join(dir, "datasets")); err == nil {
				t.Error("dropped curve should not produce a dataset page")
			}
		})
	}
}

func TestDeterministicBytes(t *testing.T) {
	dirA := t.TempDir()
	dirB := t.TempDir()
	sums := twoEngineSummaries()
	if _, err := BuildSite(sums, SiteOptions{OutDir: dirA, RecallFloor: 0.95}); err != nil {
		t.Fatalf("build A: %v", err)
	}
	if _, err := BuildSite(sums, SiteOptions{OutDir: dirB, RecallFloor: 0.95}); err != nil {
		t.Fatalf("build B: %v", err)
	}
	a := treeBytes(t, dirA)
	b := treeBytes(t, dirB)
	if len(a) != len(b) {
		t.Fatalf("different file counts: %d vs %d", len(a), len(b))
	}
	for path, ab := range a {
		bb, ok := b[path]
		if !ok {
			t.Errorf("file %s only in run A", path)
			continue
		}
		if ab != bb {
			t.Errorf("file %s differs between two builds", path)
		}
	}
}

func readFile(t *testing.T, path string) string {
	t.Helper()
	b, err := os.ReadFile(path)
	if err != nil {
		t.Fatalf("read %s: %v", path, err)
	}
	return string(b)
}

// treeBytes reads every file under root into a map keyed by root-relative path.
func treeBytes(t *testing.T, root string) map[string]string {
	t.Helper()
	out := map[string]string{}
	err := filepath.Walk(root, func(p string, info os.FileInfo, err error) error {
		if err != nil {
			return err
		}
		if info.IsDir() {
			return nil
		}
		rel, _ := filepath.Rel(root, p)
		b, err := os.ReadFile(p)
		if err != nil {
			return err
		}
		out[filepath.ToSlash(rel)] = string(b)
		return nil
	})
	if err != nil {
		t.Fatalf("walk: %v", err)
	}
	return out
}
