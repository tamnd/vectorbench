package plot

import (
	"encoding/json"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/tamnd/vectorbench/metrics"
	"github.com/tamnd/vectorbench/result"
)

// sampleCurve is a vec curve with three frontier points and one dominated point,
// so a test can check the frontier vs dominated marking and the JSON shape.
func sampleCurve() result.ParetoCurve {
	pts := []result.CurvePoint{
		{RecordID: "a", Effort: map[string]any{"ef_search": 16}, RecallAtK: 0.901, QPS: 28110},
		{RecordID: "b", Effort: map[string]any{"ef_search": 64}, RecallAtK: 0.961, QPS: 13840},
		{RecordID: "c", Effort: map[string]any{"ef_search": 256}, RecallAtK: 0.991, QPS: 5210},
		// A dominated point: more effort, lower recall and lower QPS than b.
		{RecordID: "d", Effort: map[string]any{"ef_search": 48}, RecallAtK: 0.955, QPS: 9000},
	}
	c := result.ParetoCurve{
		SchemaVersion: result.SchemaVersion,
		RunID:         "018f9b2a-7c41-7e2d-9a30-2b6c5e1f44aa",
		EngineID:      "vec",
		EngineDisplay: "vec (HNSW)",
		DatasetID:     "sift-128-euclidean",
		WorkloadID:    "static-ann",
		K:             10,
		ClientCount:   16,
		Points:        pts,
	}
	// Reuse the production frontier marking so the test exercises the real path.
	recs := pointsToRecords(c)
	built := result.BuildCurves(recs)
	return built[0]
}

// pointsToRecords turns a curve's points back into measurement records so
// BuildCurves can mark the frontier in the test fixture.
func pointsToRecords(c result.ParetoCurve) []result.MeasurementRecord {
	var recs []result.MeasurementRecord
	for _, p := range c.Points {
		recs = append(recs, result.MeasurementRecord{
			RecordID:      p.RecordID,
			RunID:         c.RunID,
			BuildID:       "build0",
			EngineID:      c.EngineID,
			EngineDisplay: c.EngineDisplay,
			DatasetID:     c.DatasetID,
			WorkloadID:    c.WorkloadID,
			K:             c.K,
			ClientCount:   c.ClientCount,
			EffortKnob:    p.Effort,
			RecallAtK:     p.RecallAtK,
			QPS:           p.QPS,
		})
	}
	return recs
}

func TestRecallQPSMarksFrontier(t *testing.T) {
	pd := RecallQPS([]result.ParetoCurve{sampleCurve()}, RecallQPSOptions{})
	if pd.Plot != KindRecallQPS {
		t.Fatalf("plot = %q, want %q", pd.Plot, KindRecallQPS)
	}
	if len(pd.Series) != 1 {
		t.Fatalf("series = %d, want 1", len(pd.Series))
	}
	frontier := map[float64]bool{}
	for _, p := range pd.Series[0].Points {
		frontier[p.X] = p.OnFrontier
	}
	// The three clean points are on the frontier; the dominated 0.955 point is not.
	for _, x := range []float64{0.901, 0.961, 0.991} {
		if !frontier[x] {
			t.Errorf("point at recall %.3f should be on the frontier", x)
		}
	}
	if frontier[0.955] {
		t.Errorf("dominated point at recall 0.955 should not be on the frontier")
	}
	// Dominated point is still present in the data file.
	if len(pd.Series[0].Points) != 4 {
		t.Errorf("points = %d, want 4 (dominated kept)", len(pd.Series[0].Points))
	}
}

func TestPlotDataJSONShape(t *testing.T) {
	pd := RecallQPS([]result.ParetoCurve{sampleCurve()}, RecallQPSOptions{
		References: []ReferenceLine{{Axis: "y", Value: 10000, Label: "10k QPS SLO"}},
	})
	raw, err := pd.JSON()
	if err != nil {
		t.Fatal(err)
	}
	// The field names must match the section 6.7 example exactly.
	var got map[string]any
	if err := json.Unmarshal(raw, &got); err != nil {
		t.Fatal(err)
	}
	for _, key := range []string{
		"plot", "schema_version", "dataset_id", "workload_id", "k",
		"x_axis", "y_axis", "series", "reference_lines", "source_run_id",
	} {
		if _, ok := got[key]; !ok {
			t.Errorf("missing top-level key %q", key)
		}
	}
	if got["schema_version"] != result.SchemaVersion {
		t.Errorf("schema_version = %v, want %v", got["schema_version"], result.SchemaVersion)
	}
	xa := got["x_axis"].(map[string]any)
	for _, key := range []string{"metric", "scale", "label"} {
		if _, ok := xa[key]; !ok {
			t.Errorf("x_axis missing %q", key)
		}
	}
	series := got["series"].([]any)
	s0 := series[0].(map[string]any)
	for _, key := range []string{"engine_id", "engine_display", "points"} {
		if _, ok := s0[key]; !ok {
			t.Errorf("series[0] missing %q", key)
		}
	}
	pt := s0["points"].([]any)[0].(map[string]any)
	for _, key := range []string{"x", "y", "effort", "on_frontier"} {
		if _, ok := pt[key]; !ok {
			t.Errorf("point missing %q", key)
		}
	}
}

func TestPlotDataJSONRoundTrip(t *testing.T) {
	pd := RecallQPS([]result.ParetoCurve{sampleCurve()}, RecallQPSOptions{})
	raw, err := pd.JSON()
	if err != nil {
		t.Fatal(err)
	}
	var back PlotData
	if err := json.Unmarshal(raw, &back); err != nil {
		t.Fatal(err)
	}
	if back.Plot != pd.Plot || back.DatasetID != pd.DatasetID || back.K != pd.K {
		t.Errorf("round-trip lost a header field: %+v", back)
	}
	if len(back.Series) != len(pd.Series) || len(back.Series[0].Points) != len(pd.Series[0].Points) {
		t.Errorf("round-trip lost points")
	}
}

// recordWithHDR builds a record whose latency block carries a real HDR histogram,
// the way the latency CDF builder consumes it.
func recordWithHDR(t *testing.T) result.MeasurementRecord {
	t.Helper()
	h := metrics.NewHDR(1_000, 60_000_000_000, 3)
	// A body around 1ms with a small tail, enough for a real percentile spectrum.
	for i := 0; i < 9_000; i++ {
		h.Record(1_000_000)
	}
	for i := 0; i < 900; i++ {
		h.Record(3_000_000)
	}
	for i := 0; i < 90; i++ {
		h.Record(8_000_000)
	}
	for i := 0; i < 10; i++ {
		h.Record(20_000_000)
	}
	ld, err := result.LatencyFrom(h, false, nil)
	if err != nil {
		t.Fatal(err)
	}
	return result.MeasurementRecord{
		RunID:         "run0",
		EngineID:      "vec",
		EngineDisplay: "vec (HNSW)",
		DatasetID:     "sift-128-euclidean",
		WorkloadID:    "static-ann",
		K:             10,
		Latency:       ld,
	}
}

func TestLatencyCDFFromHDR(t *testing.T) {
	rec := recordWithHDR(t)
	pd, err := LatencyCDF([]LatencyCDFInput{{Label: "vec ef64", Record: rec}})
	if err != nil {
		t.Fatal(err)
	}
	if pd.Plot != KindLatencyCDF {
		t.Fatalf("plot = %q", pd.Plot)
	}
	if pd.XAxis.Scale != ScalePercentileLog {
		t.Errorf("x scale = %q, want %q", pd.XAxis.Scale, ScalePercentileLog)
	}
	if len(pd.Series) != 1 || len(pd.Series[0].Points) == 0 {
		t.Fatalf("no percentile points produced")
	}
	// Percentiles must be fractions in [0,1] and latency must rise toward the tail.
	pts := pd.Series[0].Points
	for _, p := range pts {
		if p.X < 0 || p.X > 1 {
			t.Errorf("percentile %v out of [0,1]", p.X)
		}
	}
	if pts[len(pts)-1].Y < pts[0].Y {
		t.Errorf("tail latency %.3f below median %.3f, should rise", pts[len(pts)-1].Y, pts[0].Y)
	}
	// p50 and p99 reference lines.
	if len(pd.ReferenceLines) != 2 {
		t.Errorf("reference lines = %d, want 2 (p50, p99)", len(pd.ReferenceLines))
	}
}

func TestWriteAllEmitsThreeFiles(t *testing.T) {
	dir := t.TempDir()
	pd := RecallQPS([]result.ParetoCurve{sampleCurve()}, RecallQPSOptions{})
	if err := pd.WriteAll(dir, "vec on SIFT"); err != nil {
		t.Fatal(err)
	}
	for _, ext := range []string{".svg", ".json", ".csv"} {
		path := filepath.Join(dir, KindRecallQPS+ext)
		info, err := os.Stat(path)
		if err != nil {
			t.Errorf("missing %s: %v", path, err)
			continue
		}
		if info.Size() == 0 {
			t.Errorf("%s is empty", path)
		}
	}
	// The SVG carries the title and is well-formed enough to open.
	svg, _ := os.ReadFile(filepath.Join(dir, KindRecallQPS+".svg"))
	if !strings.Contains(string(svg), "<svg") || !strings.Contains(string(svg), "vec on SIFT") {
		t.Errorf("svg missing tag or title")
	}
}

func TestCSVHeaderAndRows(t *testing.T) {
	pd := RecallQPS([]result.ParetoCurve{sampleCurve()}, RecallQPSOptions{})
	csv := pd.CSV()
	lines := strings.Split(strings.TrimSpace(csv), "\n")
	if lines[0] != "series,x,y,effort,on_frontier" {
		t.Errorf("header = %q", lines[0])
	}
	if len(lines) != 1+len(pd.Series[0].Points) {
		t.Errorf("rows = %d, want %d", len(lines)-1, len(pd.Series[0].Points))
	}
	if !strings.Contains(csv, "ef_search=") {
		t.Errorf("effort column missing the ef_search value")
	}
}

func TestBuildAndMemoryBars(t *testing.T) {
	builds := []result.BuildResult{
		{EngineID: "vec", DatasetID: "sift-128-euclidean", WorkloadID: "static-ann", BuildTimeS: 71.4},
		{EngineID: "hnswlib", DatasetID: "sift-128-euclidean", WorkloadID: "static-ann", BuildTimeS: 120.0},
	}
	bt := BuildTime(builds)
	if bt.Plot != KindBuildTime || bt.YAxis.Scale != ScaleLog {
		t.Errorf("build time plot wrong: %+v", bt.XAxis)
	}
	if len(bt.Series) != 2 {
		t.Errorf("build series = %d, want 2", len(bt.Series))
	}

	mem := Memory([]MemoryInput{
		{EngineID: "vec", IndexSizeBytes: 612368384, BuildPeakRSS: 1844674400, QueryPeakRSS: 712368384},
	}, "sift-128-euclidean", "static-ann", 512000000)
	if mem.Plot != KindMemory {
		t.Fatalf("plot = %q", mem.Plot)
	}
	if len(mem.Series[0].Points) != 3 {
		t.Errorf("memory bars = %d, want 3", len(mem.Series[0].Points))
	}
	if len(mem.ReferenceLines) != 1 {
		t.Errorf("memory should carry the dataset raw size reference line")
	}
	// The bar renderer produces a valid svg.
	if !strings.Contains(mem.SVG("memory"), "<rect") {
		t.Errorf("memory svg has no bars")
	}
}

func TestRecallOverTimeBuilder(t *testing.T) {
	rec := result.MeasurementRecord{
		RunID:      "run0",
		EngineID:   "vec",
		DatasetID:  "sift-128-euclidean",
		WorkloadID: "streaming",
		K:          10,
		RecallOverTime: []result.RecallSample{
			{ElapsedS: 0, RecallAtK: 0.98, QPS: 1000, IndexCount: 100000},
			{ElapsedS: 30, RecallAtK: 0.94, QPS: 1100, IndexCount: 200000},
			{ElapsedS: 60, RecallAtK: 0.97, QPS: 1050, IndexCount: 300000},
		},
	}
	pd := RecallOverTime(rec)
	if pd.Plot != KindRecallOverTime {
		t.Fatalf("plot = %q", pd.Plot)
	}
	if len(pd.Series) != 1 || len(pd.Series[0].Points) != 3 {
		t.Fatalf("expected 3 samples, got %+v", pd.Series)
	}
	if pd.Series[0].Points[1].X != 30 || pd.Series[0].Points[1].Y != 0.94 {
		t.Errorf("second sample wrong: %+v", pd.Series[0].Points[1])
	}
}

func TestSelectivityAndCostBuilders(t *testing.T) {
	pts := []SelectivityPoint{
		{EngineID: "vec", Strategy: "pre-filter", Selectivity: 0.0001, RecallAtK: 0.95, QPS: 500},
		{EngineID: "vec", Strategy: "pre-filter", Selectivity: 0.5, RecallAtK: 0.99, QPS: 2000},
		{EngineID: "vec", Strategy: "post-filter", Selectivity: 0.0001, RecallAtK: 0.10, QPS: 8000},
	}
	rec := SelectivityRecall("sift-128-euclidean", "filtered-sweep", 10, pts)
	if rec.XAxis.Scale != ScaleLog {
		t.Errorf("selectivity x should be log")
	}
	// Two strategies become two series.
	if len(rec.Series) != 2 {
		t.Errorf("series = %d, want 2 (one per strategy)", len(rec.Series))
	}
	qps := SelectivityQPS("sift-128-euclidean", "filtered-sweep", 10, pts)
	if qps.YAxis.Scale != ScaleLog {
		t.Errorf("selectivity qps y should be log")
	}

	cost := CostPerQuery("sift-128-euclidean", "static-ann", 10, []CostPoint{
		{EngineID: "vec", CostPerQuery: 0.0000012, CostModelID: "aws-c7g"},
	})
	if cost.Plot != KindCostPerQuery || len(cost.Series) != 1 {
		t.Errorf("cost plot wrong: %+v", cost)
	}
}

func TestWarnAndDisqualifyRendering(t *testing.T) {
	c := sampleCurve()
	c.Flags = []result.Flag{result.NewFlag("default_params", "ran defaults")}
	pd := RecallQPS([]result.ParetoCurve{c}, RecallQPSOptions{})
	svg := pd.SVG("warned")
	// A warn line gets the superscript asterisk in the legend.
	if !strings.Contains(svg, "*") {
		t.Errorf("warn line should carry a legend asterisk")
	}

	// Build a disqualified curve through records so the frontier marking is
	// consistent: an OOM-flagged record never sits on the frontier (section 2.3).
	recs := pointsToRecords(sampleCurve())
	for i := range recs {
		recs[i].Flags = []result.Flag{result.NewFlag("oom_killed", "OOM at scale")}
	}
	dq := result.BuildCurves(recs)[0]
	dq.Flags = []result.Flag{result.NewFlag("oom_killed", "OOM at scale")}
	pd2 := RecallQPS([]result.ParetoCurve{dq}, RecallQPSOptions{})
	svg2 := pd2.SVG("disqualified")
	// A disqualified series draws hollow struck-through markers, never a frontier path.
	if !strings.Contains(svg2, `fill="none" stroke=`) {
		t.Errorf("disqualified points should be hollow struck-through markers")
	}
	if strings.Contains(svg2, `stroke-width="2"`) {
		t.Errorf("disqualified series should not draw a frontier path")
	}
}
