// Package runner is the orchestrator. It takes a resolved cell (one engine on one
// dataset under one workload and profile), builds the index with the build timer
// running, warms the search path, sweeps the effort grid measuring recall and
// latency at each level, and returns a result record. The harness owns timing,
// warmup, concurrency, and measurement; the adapter owns only build and search.
// See bench spec doc 02.
package runner

import (
	"context"
	"fmt"
	"runtime"
	"time"

	"github.com/tamnd/vectorbench/dataset"
	"github.com/tamnd/vectorbench/groundtruth"
	"github.com/tamnd/vectorbench/metrics"
	"github.com/tamnd/vectorbench/result"
	"github.com/tamnd/vectorbench/spi"
)

// Cell is one unit of work fully specified: which engine, on which dataset, under
// which workload, at which build params and effort grid, in which profile.
type Cell struct {
	Engine      string
	Profile     spi.Profile
	Method      spi.Method
	BuildParams spi.Params
	EffortGrid  []spi.Params // one map per effort level, native knob names
	K           int
	Warmup      int
	Concurrency int
}

// Run executes one cell against one dataset and ground truth and returns the
// result record. The caller supplies the engine, the dataset, and the truth so
// the runner stays free of engine and dataset specifics.
func Run(ctx context.Context, eng spi.Engine, d *dataset.Data, truth *groundtruth.Truth, cell Cell, runID string, tool result.ToolInfo) (*result.Record, []result.MeasurementRecord, error) {
	caps := eng.Capabilities()
	metric, err := spi.ParseMetric(d.Metric)
	if err != nil {
		return nil, nil, err
	}

	spec := spi.BuildSpec{
		Vectors:     spi.NewSliceSource(d.Base, d.Dim),
		Dim:         d.Dim,
		Metric:      metric,
		Method:      cell.Method,
		BuildParams: cell.BuildParams,
		Regime:      spi.RegimeInMemory,
		Threads:     runtime.NumCPU(),
		Seed:        seedFor(runID),
	}

	// Build, timed. Peak RSS is sampled across build and query.
	stopRSS, peakRSS := sampleRSS(50 * time.Millisecond)
	t0 := time.Now()
	idx, err := eng.Build(ctx, spec)
	buildMs := float64(time.Since(t0).Microseconds()) / 1000.0
	if err != nil {
		stopRSS()
		return nil, nil, fmt.Errorf("build %s on %s: %w", eng.Name(), d.Name, err)
	}
	defer idx.Close()

	queries := d.Queries2D()

	// Warmup, unmeasured, through the exact Search path the measured run uses.
	if cell.Warmup > 0 && len(cell.EffortGrid) > 0 {
		warm := cell.Warmup
		if warm > len(queries) {
			warm = len(queries)
		}
		ek := spi.EffortKnob{Level: 0, Params: cell.EffortGrid[0]}
		for i := 0; i < warm; i++ {
			if _, err := idx.Search(ctx, queries[i], cell.K, ek); err != nil {
				stopRSS()
				return nil, nil, fmt.Errorf("warmup: %w", err)
			}
		}
	}

	var points []result.Point
	var hists []*metrics.Histogram
	var sums []metrics.Summary
	for level, eff := range cell.EffortGrid {
		ek := spi.EffortKnob{Level: level, Params: eff}
		sum, hist, err := runEffort(ctx, idx, queries, truth, cell, ek)
		if err != nil {
			stopRSS()
			return nil, nil, fmt.Errorf("effort level %d: %w", level, err)
		}
		points = append(points, result.Point{Level: level, Effort: eff, Summary: sum})
		hists = append(hists, hist)
		sums = append(sums, sum)
	}

	stopRSS()
	vcount, ibytes := idx.Size()
	_ = vcount

	rec := &result.Record{
		Schema:      result.SchemaVersionV0,
		RunID:       runID,
		Timestamp:   result.NowStamp(),
		Tool:        tool,
		Engine:      eng.Name(),
		Bridge:      caps.Bridge.String(),
		Profile:     string(cell.Profile),
		Dataset:     d.Name,
		Checksum:    d.Checksum,
		Synthetic:   d.Synthetic,
		Metric:      d.Metric,
		Dim:         d.Dim,
		Count:       d.Count,
		Queries:     d.Queries,
		Workload:    "static",
		K:           cell.K,
		Method:      string(cell.Method),
		BuildParams: cell.BuildParams,
		BuildMs:     buildMs,
		IndexBytes:  ibytes,
		PeakRSSMB:   float64(*peakRSS) / (1024 * 1024),
		Seed:        spec.Seed,
		Points:      points,
		Host:        result.CaptureHost(),
	}
	if d.Synthetic {
		rec.Notes = append(rec.Notes, "dataset is synthetic; numbers are not comparable to published runs on named datasets")
	}
	rec.Notes = append(rec.Notes, "V0 load model: closed-loop, measured wall time over the query set")

	v1recs, err := buildV1Records(eng, d, truth, cell, hists, sums, runID, tool, cellV1{
		buildMs:    buildMs,
		indexBytes: ibytes,
		peakRSSMB:  rec.PeakRSSMB,
		stampedAt:  time.Now().UTC(),
	})
	if err != nil {
		return nil, nil, fmt.Errorf("build v1 records: %w", err)
	}
	return rec, v1recs, nil
}

// runEffort runs the full query set at one effort level under the cell's loop
// model and rolls up the summary. It returns the latency histogram alongside the
// summary so the caller can serialize the full HDR distribution into a V1 record,
// not just the scalar percentiles. V0 is the closed loop: drive the queries with
// a fixed pool of workers, back to back, and read max throughput.
func runEffort(ctx context.Context, idx spi.Index, queries [][]float32, truth *groundtruth.Truth, cell Cell, ek spi.EffortKnob) (metrics.Summary, *metrics.Histogram, error) {
	conc := cell.Concurrency
	if conc < 1 {
		conc = 1
	}
	// The latency histogram is pinned by doc 06 section 3.4: 1µs to 60s at 3
	// significant digits, so every reported percentile is good to 0.1%.
	hist := metrics.NewHDR(1_000, 60_000_000_000, 3)
	got := make([][]uint32, len(queries))

	type job struct{ i int }
	jobs := make(chan job, conc)
	results := make(chan struct {
		i  int
		ns uint64
	}, len(queries))
	errc := make(chan error, conc)

	t0 := time.Now()
	for w := 0; w < conc; w++ {
		go func() {
			for jb := range jobs {
				s := time.Now()
				ids, err := idx.Search(ctx, queries[jb.i], cell.K, ek)
				ns := uint64(time.Since(s).Nanoseconds())
				if err != nil {
					errc <- err
					return
				}
				got[jb.i] = ids
				results <- struct {
					i  int
					ns uint64
				}{jb.i, ns}
			}
			errc <- nil
		}()
	}
	go func() {
		for i := range queries {
			jobs <- job{i}
		}
		close(jobs)
	}()

	for n := 0; n < len(queries); n++ {
		select {
		case r := <-results:
			hist.Record(r.ns)
		case err := <-errc:
			if err != nil {
				return metrics.Summary{}, nil, err
			}
		}
	}
	elapsed := time.Since(t0).Nanoseconds()

	recall := truth.MeanRecall(got, cell.K)
	return metrics.SummaryFrom(hist, recall, len(queries), elapsed, conc, "closed"), hist, nil
}

func seedFor(runID string) int64 {
	var s int64 = 1469598103934665603
	for i := 0; i < len(runID); i++ {
		s ^= int64(runID[i])
		s *= 1099511628211
	}
	if s < 0 {
		s = -s
	}
	return s
}
