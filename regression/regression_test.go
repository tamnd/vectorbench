package regression

import (
	"math"
	"testing"
	"time"

	"github.com/tamnd/vectorbench/result"
)

// curve builds a small frontier from (recall, qps, p50, p99) rows. Every point is
// marked on-frontier so the interpolation reads them; the fixtures here are hand
// built to be monotone, so that matches what BuildCurves would produce.
func curve(engineID, runID, dataset, workload string, k int, rows [][4]float64) result.ParetoCurve {
	var pts []result.CurvePoint
	for i, r := range rows {
		pts = append(pts, result.CurvePoint{
			RecordID:   string(rune('a'+i)) + runID,
			RecallAtK:  r[0],
			QPS:        r[1],
			P50MS:      r[2],
			P99MS:      r[3],
			OnFrontier: true,
		})
	}
	return result.ParetoCurve{
		EngineID:   engineID,
		RunID:      runID,
		DatasetID:  dataset,
		WorkloadID: workload,
		K:          k,
		Points:     pts,
	}
}

func TestKeyPathRoundTrip(t *testing.T) {
	key := Key{
		DatasetID:      "gist-960-euclidean",
		WorkloadID:     "static-ann",
		EngineID:       "vec",
		VectorbenchSHA: "3f9c1ab47e02d9c6a51b0f8e7d4c2a1b6e5f0d3c",
		EngineVersion:  "vec 0.8.0",
	}
	runID := "018f9b2a-7c41-7e2d-9a30-2b6c5e1f44aa"
	leaf := key.runDir(runID)

	// The leaf must split back into the three fields it was built from, even with
	// the space in the engine version.
	prefix := key.leafPrefix()
	base := leaf[len(key.dir())+1:]
	if base[:len(prefix)] != prefix {
		t.Fatalf("leaf %q missing prefix %q", base, prefix)
	}
	gotRun := dec(base[len(prefix):])
	if gotRun != runID {
		t.Fatalf("run id round trip: got %q want %q", gotRun, runID)
	}
	if dec(enc(key.EngineVersion)) != key.EngineVersion {
		t.Fatalf("engine version round trip failed for %q", key.EngineVersion)
	}
}

func TestPutBaselineRetrieves(t *testing.T) {
	dir := t.TempDir()
	s := Open(dir)

	r := &result.RunResult{
		RunID:          "018f9b2a-7c41-7e2d-9a30-2b6c5e1f44aa",
		VectorbenchSHA: "deadbeef",
		FinishedAt:     time.Unix(100, 0).UTC(),
		Builds: []result.BuildResult{
			{EngineID: "vec", DatasetID: "gist-960-euclidean", WorkloadID: "static-ann", BuildTimeS: 71.4},
		},
		Curves: []result.ParetoCurve{
			curve("vec", "018f9b2a-7c41-7e2d-9a30-2b6c5e1f44aa", "gist-960-euclidean", "static-ann", 10,
				[][4]float64{{0.90, 14000, 0.8, 3.0}, {0.95, 12000, 0.9, 3.8}}),
		},
	}
	if err := s.Put(r, "vec", "vec 0.8.0", ""); err != nil {
		t.Fatalf("Put: %v", err)
	}

	key := Key{
		DatasetID:      "gist-960-euclidean",
		WorkloadID:     "static-ann",
		EngineID:       "vec",
		VectorbenchSHA: "deadbeef",
		EngineVersion:  "vec 0.8.0",
	}
	got, err := s.Baseline(key, "")
	if err != nil {
		t.Fatalf("Baseline: %v", err)
	}
	if got.RunID != r.RunID {
		t.Fatalf("Baseline run id: got %q want %q", got.RunID, r.RunID)
	}

	// An explicit run id must reach the same run.
	got2, err := s.Lookup(key, r.RunID)
	if err != nil {
		t.Fatalf("Lookup: %v", err)
	}
	if got2.RunID != r.RunID {
		t.Fatalf("Lookup run id: got %q want %q", got2.RunID, r.RunID)
	}
}

func TestBaselineMostRecent(t *testing.T) {
	dir := t.TempDir()
	s := Open(dir)
	key := Key{DatasetID: "d", WorkloadID: "w", EngineID: "vec", VectorbenchSHA: "sha", EngineVersion: "1.0"}

	mk := func(runID string) *result.RunResult {
		return &result.RunResult{
			RunID:          runID,
			VectorbenchSHA: "sha",
			Builds:         []result.BuildResult{{EngineID: "vec", DatasetID: "d", WorkloadID: "w"}},
		}
	}
	if err := s.Put(mk("018f0000-0000-7000-8000-000000000001"), "vec", "1.0", ""); err != nil {
		t.Fatal(err)
	}
	if err := s.Put(mk("018f0000-0000-7000-8000-000000000009"), "vec", "1.0", ""); err != nil {
		t.Fatal(err)
	}
	got, err := s.Baseline(key, "")
	if err != nil {
		t.Fatalf("Baseline: %v", err)
	}
	// UUIDv7 ids sort lexicographically by time; the higher id is newer.
	if got.RunID != "018f0000-0000-7000-8000-000000000009" {
		t.Fatalf("Baseline picked %q, want the newest run", got.RunID)
	}
}

func TestBaselineMissing(t *testing.T) {
	s := Open(t.TempDir())
	key := Key{DatasetID: "d", WorkloadID: "w", EngineID: "vec", VectorbenchSHA: "x", EngineVersion: "y"}
	if _, err := s.Baseline(key, ""); err == nil {
		t.Fatal("expected an error for an empty store")
	}
}

func TestDiffSlowerCandidate(t *testing.T) {
	// Baseline reaches 0.95 at 12000 qps; candidate reaches 0.95 at 9000 qps.
	base := curve("vec", "base", "d", "w", 10,
		[][4]float64{{0.90, 14000, 0.8, 3.0}, {0.95, 12000, 0.9, 3.8}})
	cand := curve("vec", "cand", "d", "w", 10,
		[][4]float64{{0.90, 11000, 1.0, 3.2}, {0.95, 9000, 1.1, 4.5}})

	d := Diff(base, cand, []float64{0.95})
	td := d.Thresholds[0]
	if !td.RecallReachable {
		t.Fatal("candidate should reach recall 0.95")
	}
	if td.QPSDeltaPct >= 0 {
		t.Fatalf("expected a negative qps delta for a slower candidate, got %v", td.QPSDeltaPct)
	}
	if td.P99DeltaPct <= 0 {
		t.Fatalf("expected a positive p99 delta for a worse tail, got %v", td.P99DeltaPct)
	}
	wantQPS := (9000.0 - 12000.0) / 12000.0 * 100
	if math.Abs(td.QPSDeltaPct-wantQPS) > 1e-9 {
		t.Fatalf("qps delta: got %v want %v", td.QPSDeltaPct, wantQPS)
	}
}

func TestDiffUnreachableRecall(t *testing.T) {
	// Baseline reaches 0.99; the candidate tops out at 0.95.
	base := curve("vec", "base", "d", "w", 10,
		[][4]float64{{0.95, 12000, 0.9, 3.8}, {0.99, 6000, 1.4, 6.0}})
	cand := curve("vec", "cand", "d", "w", 10,
		[][4]float64{{0.90, 11000, 1.0, 3.2}, {0.95, 9000, 1.1, 4.5}})

	d := Diff(base, cand, []float64{0.99})
	td := d.Thresholds[0]
	if td.RecallReachable {
		t.Fatal("candidate cannot reach 0.99, RecallReachable must be false")
	}
	if td.CandidateQPS != 0 {
		t.Fatalf("candidate qps should be 0 when unreachable, got %v", td.CandidateQPS)
	}
	if !math.IsNaN(td.QPSDeltaPct) {
		t.Fatalf("qps delta should be NaN when the candidate cannot reach recall, got %v", td.QPSDeltaPct)
	}
}

func TestDiffRunFillsFiveFamilies(t *testing.T) {
	mkRun := func(runID string, qps95, buildS float64, indexB, rssB int64) *result.RunResult {
		return &result.RunResult{
			RunID: runID,
			Builds: []result.BuildResult{{
				EngineID:          "vec",
				DatasetID:         "d",
				WorkloadID:        "w",
				BuildTimeS:        buildS,
				IndexSizeBytes:    indexB,
				BuildPeakRSSBytes: rssB,
			}},
			Curves: []result.ParetoCurve{
				curve("vec", runID, "d", "w", 10,
					[][4]float64{{0.90, qps95 * 1.3, 0.8, 3.0}, {0.95, qps95, 0.9, 3.8}}),
			},
		}
	}
	base := mkRun("base", 12000, 70, 600_000_000, 1_800_000_000)
	cand := mkRun("cand", 9000, 84, 720_000_000, 2_200_000_000)

	d := DiffRun(base, cand, "vec", []float64{0.95})
	if d.EngineID != "vec" || d.BaselineRef != "base" || d.CandidateRef != "cand" {
		t.Fatalf("diff identity wrong: %+v", d)
	}
	if len(d.Thresholds) != 1 || d.Thresholds[0].QPSDeltaPct >= 0 {
		t.Fatalf("qps family not filled: %+v", d.Thresholds)
	}
	if d.BuildTimeDeltaPct <= 0 {
		t.Fatalf("build time grew, expected a positive delta, got %v", d.BuildTimeDeltaPct)
	}
	if d.IndexSizeDeltaPct <= 0 {
		t.Fatalf("index size grew, expected a positive delta, got %v", d.IndexSizeDeltaPct)
	}
	if d.PeakRSSDeltaPct <= 0 {
		t.Fatalf("peak rss grew, expected a positive delta, got %v", d.PeakRSSDeltaPct)
	}
}

func TestSLOSeriesOrder(t *testing.T) {
	mkRun := func(runID, sha string, finished int64, qps float64) *result.RunResult {
		return &result.RunResult{
			RunID:          runID,
			VectorbenchSHA: sha,
			FinishedAt:     time.Unix(finished, 0).UTC(),
			Curves: []result.ParetoCurve{
				curve("vec", runID, "gist-960-euclidean", "static-ann", 10,
					[][4]float64{{0.93, qps * 1.2, 0.8, 3.0}, {0.97, qps, 0.9, 3.8}}),
			},
		}
	}
	// Pass them out of order; SLOSeries must sort by FinishedAt.
	runs := []*result.RunResult{
		mkRun("later", "sha2", 200, 11000),
		mkRun("earlier", "sha1", 100, 13000),
	}
	key := DefaultSLOKey()
	versions := map[string]string{"later": "0.8.1", "earlier": "0.8.0"}
	pts := SLOSeries(runs, key, func(r *result.RunResult) string { return versions[r.RunID] })

	if len(pts) != 2 {
		t.Fatalf("expected 2 SLO points, got %d", len(pts))
	}
	if pts[0].RunID != "earlier" || pts[1].RunID != "later" {
		t.Fatalf("SLO series not in FinishedAt order: %q then %q", pts[0].RunID, pts[1].RunID)
	}
	if pts[0].EngineVersion != "0.8.0" || pts[1].EngineVersion != "0.8.1" {
		t.Fatalf("engine version not threaded through: %q %q", pts[0].EngineVersion, pts[1].EngineVersion)
	}
	if !pts[0].Reachable || pts[0].QPSAtFloor <= 0 {
		t.Fatalf("expected a reachable SLO point with positive qps, got %+v", pts[0])
	}
	if pts[0].RecallFloor != 0.95 {
		t.Fatalf("recall floor not carried for the reference line, got %v", pts[0].RecallFloor)
	}
}
