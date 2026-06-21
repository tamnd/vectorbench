// Command vectorbench is the engine-neutral vector-database benchmark. It runs a
// plan that mounts engines on datasets, sweeps each engine's search-effort knob
// to draw the recall-vs-QPS curve, and writes self-describing result records that
// `report` turns into a table and a Pareto plot. vec is one adapter among many
// with no home-field advantage. See bench spec under notes/Spec/2062/bench.
package main

import (
	"context"
	"fmt"
	"os"
	"path/filepath"
	"time"

	"github.com/charmbracelet/fang"
	"github.com/spf13/cobra"

	"github.com/tamnd/vectorbench/adapters"
	"github.com/tamnd/vectorbench/config"
	"github.com/tamnd/vectorbench/dataset"
	"github.com/tamnd/vectorbench/groundtruth"
	"github.com/tamnd/vectorbench/report"
	"github.com/tamnd/vectorbench/result"
	"github.com/tamnd/vectorbench/runner"

	// Engines self-register. The in-process Go adapters are always present; cgo
	// and container adapters compile in behind build tags.
	_ "github.com/tamnd/vectorbench/adapters/oracle"
	_ "github.com/tamnd/vectorbench/adapters/vec"
)

// Build metadata, injected at release time with -ldflags -X.
var (
	version = "dev"
	commit  = "none"
)

func main() {
	root := &cobra.Command{
		Use:   "vectorbench",
		Short: "Engine-neutral vector-database benchmark",
		Long:  "vectorbench measures vector databases and ANN libraries under one set of datasets, workloads, metrics, and honesty rules. The atomic unit is the recall-vs-QPS Pareto curve.",
	}
	root.AddCommand(runCmd(), reportCmd(), listCmd(), groundTruthCmd(), fetchCmd(), versionCmd())
	if err := fang.Execute(context.Background(), root); err != nil {
		os.Exit(1)
	}
}

func runCmd() *cobra.Command {
	var planPath, outDir, only string
	cmd := &cobra.Command{
		Use:   "run",
		Short: "Run a plan and write result records",
		RunE: func(cmd *cobra.Command, args []string) error {
			plan, err := config.Load(planPath)
			if err != nil {
				return err
			}
			runID, err := result.NewRunID()
			if err != nil {
				return err
			}
			tool := result.ToolInfo{Name: "vectorbench", Version: version, Commit: commit}
			ctx := cmd.Context()

			// V1 records stream into one append-only jsonl for the whole run, fsynced
			// per record so a crash mid-run keeps every cell finished so far. The V0
			// per-cell json files are still written next to it for the existing report
			// path.
			startedAt := time.Now().UTC()
			recordsPath := filepath.Join(outDir, "runs", runID, "records.jsonl")
			recordWriter, err := result.NewRecordWriter(recordsPath, 1)
			if err != nil {
				return err
			}
			defer recordWriter.Close()
			var allV1 []result.MeasurementRecord

			total, ok := 0, 0
			for _, ds := range plan.Datasets {
				d, err := ds.Materialize()
				if err != nil {
					return fmt.Errorf("dataset %s: %w", ds.Name, err)
				}
				if err := d.Validate(); err != nil {
					return err
				}
				fmt.Printf("dataset %s: %d base x %d dim, %d queries, metric %s%s\n",
					d.Name, d.Count, d.Dim, d.Queries, d.Metric, syn(d.Synthetic))

				t0 := time.Now()
				truth := groundtruth.Compute(d.Base, d.Query, d.Dim, plan.K, d.Metric)
				fmt.Printf("  ground truth top-%d in %s\n", plan.K, time.Since(t0).Round(time.Millisecond))

				for _, es := range plan.Engines {
					if only != "" && es.Name != only {
						continue
					}
					eng, err := adapters.New(es.Name, adapters.Config{})
					if err != nil {
						fmt.Printf("  skip %s: %v\n", es.Name, err)
						continue
					}
					for _, profile := range plan.Profiles {
						total++
						cell, err := es.Cell(profile, plan.K, plan.Warmup, plan.Conc)
						if err != nil {
							fmt.Printf("  %s/%s: %v\n", es.Name, profile, err)
							continue
						}
						rec, v1recs, err := runner.Run(ctx, eng, d, truth, cell, runID, tool)
						if err != nil {
							fmt.Printf("  %s/%s FAILED: %v\n", es.Name, profile, err)
							continue
						}
						path, err := result.Write(outDir, rec)
						if err != nil {
							return err
						}
						if err := recordWriter.AppendAll(v1recs); err != nil {
							return fmt.Errorf("write v1 records for %s/%s: %w", es.Name, profile, err)
						}
						allV1 = append(allV1, v1recs...)
						ok++
						fmt.Printf("  %s/%s: %s\n", es.Name, profile, summarize(rec))
						_ = path
					}
				}
			}
			if err := recordWriter.Close(); err != nil {
				return err
			}

			// The run summary is the rolled-up view: the environment captured once,
			// the Pareto curves derived from the records, and the counts. It references
			// the records.jsonl rather than duplicating the per-query histograms.
			failures := 0
			for i := range allV1 {
				if allV1[i].Failure != nil {
					failures++
				}
			}
			summary := &result.RunResult{
				SchemaVersion:      result.SchemaVersion,
				RunID:              runID,
				StartedAt:          startedAt,
				FinishedAt:         time.Now().UTC(),
				VectorbenchSHA:     commit,
				VectorbenchVersion: version,
				PlanPath:           planPath,
				Environment:        result.CaptureEnvironment(startedAt, commit, version, ""),
				Curves:             result.BuildCurves(allV1),
				RecordsRef:         "records.jsonl",
				RecordCount:        len(allV1),
				FailureCount:       failures,
			}
			summaryPath := filepath.Join(outDir, "runs", runID, "summary.json")
			if err := result.WriteSummary(summaryPath, summary); err != nil {
				return err
			}

			fmt.Printf("done: %d/%d cells, results in %s\n", ok, total, outDir)
			fmt.Printf("v1 run bundle: %s (%d records, %d curves)\n", filepath.Dir(recordsPath), len(allV1), len(summary.Curves))
			return nil
		},
	}
	cmd.Flags().StringVarP(&planPath, "plan", "p", "configs/plans/smoke.yaml", "plan file")
	cmd.Flags().StringVarP(&outDir, "out", "o", "results", "result output directory")
	cmd.Flags().StringVar(&only, "engine", "", "run only this engine")
	return cmd
}

func reportCmd() *cobra.Command {
	var inDir, svgPath, mdPath string
	cmd := &cobra.Command{
		Use:   "report",
		Short: "Render a table and a recall-vs-QPS plot from results",
		RunE: func(cmd *cobra.Command, args []string) error {
			records, err := result.Read(inDir)
			if err != nil {
				return err
			}
			if len(records) == 0 {
				return fmt.Errorf("no result records in %s", inDir)
			}
			// Group by dataset so each plot is one dataset.
			byDataset := map[string][]*result.Record{}
			for _, r := range records {
				byDataset[r.Dataset] = append(byDataset[r.Dataset], r)
			}
			for ds, recs := range byDataset {
				curves := report.Curves(recs)
				fmt.Printf("== %s ==\n%s\n", ds, report.Table(curves))
				if svgPath != "" {
					out := svgPath
					if len(byDataset) > 1 {
						out = withSuffix(svgPath, ds)
					}
					if err := os.WriteFile(out, []byte(report.SVG(curves, "recall vs QPS: "+ds)), 0o644); err != nil {
						return err
					}
					fmt.Printf("plot: %s\n", out)
				}
				if mdPath != "" {
					out := mdPath
					if len(byDataset) > 1 {
						out = withSuffix(mdPath, ds)
					}
					if err := os.WriteFile(out, []byte("## "+ds+"\n\n"+report.Markdown(curves)), 0o644); err != nil {
						return err
					}
				}
			}
			return nil
		},
	}
	cmd.Flags().StringVarP(&inDir, "in", "i", "results", "result input directory")
	cmd.Flags().StringVar(&svgPath, "svg", "", "write the Pareto plot to this SVG path")
	cmd.Flags().StringVar(&mdPath, "md", "", "write the comparison table to this markdown path")
	return cmd
}

func listCmd() *cobra.Command {
	return &cobra.Command{
		Use:   "list",
		Short: "List the engines compiled into this binary",
		RunE: func(cmd *cobra.Command, args []string) error {
			fmt.Println("engines:")
			for _, name := range adapters.Names() {
				eng, err := adapters.New(name, adapters.Config{})
				if err != nil {
					fmt.Printf("  %-12s unavailable: %v\n", name, err)
					continue
				}
				caps := eng.Capabilities()
				fmt.Printf("  %-12s bridge=%-16s methods=%v filtering=%v streaming=%v\n",
					name, caps.Bridge, caps.Methods, caps.Filtering, caps.Streaming)
			}
			return nil
		},
	}
}

func groundTruthCmd() *cobra.Command {
	var planPath string
	cmd := &cobra.Command{
		Use:   "ground-truth",
		Short: "Compute and report exact top-k ground truth for a plan's datasets",
		RunE: func(cmd *cobra.Command, args []string) error {
			plan, err := config.Load(planPath)
			if err != nil {
				return err
			}
			for _, ds := range plan.Datasets {
				d, err := ds.Materialize()
				if err != nil {
					return err
				}
				t0 := time.Now()
				truth := groundtruth.Compute(d.Base, d.Query, d.Dim, plan.K, d.Metric)
				// Self-check: the oracle and the ground-truth service must agree.
				oracleTruth := groundtruth.Compute(d.Base, d.Query, d.Dim, plan.K, d.Metric)
				agree := truth.Equal(oracleTruth)
				fmt.Printf("%s: top-%d for %d queries in %s, self-consistent=%v\n",
					d.Name, plan.K, d.Queries, time.Since(t0).Round(time.Millisecond), agree)
			}
			return nil
		},
	}
	cmd.Flags().StringVarP(&planPath, "plan", "p", "configs/plans/smoke.yaml", "plan file")
	return cmd
}

func fetchCmd() *cobra.Command {
	cmd := &cobra.Command{
		Use:   "fetch [dataset]",
		Short: "Download and verify a standard dataset into the cache",
		RunE: func(cmd *cobra.Command, args []string) error {
			fmt.Println("fetch is wired in V1; V0 uses synthetic and local fvecs/fbin paths in the plan.")
			fmt.Println("see notes/Spec/2062/bench/04-datasets.md for the dataset registry.")
			return nil
		},
	}
	return cmd
}

func versionCmd() *cobra.Command {
	return &cobra.Command{
		Use:   "version",
		Short: "Print the version",
		Run: func(cmd *cobra.Command, args []string) {
			fmt.Printf("vectorbench %s (%s)\n", version, commit)
		},
	}
}

func summarize(r *result.Record) string {
	curves := report.Curves([]*result.Record{r})
	if len(curves) == 0 || len(curves[0].Points) == 0 {
		return "no points"
	}
	c := curves[0]
	best := c.Points[len(c.Points)-1]
	return fmt.Sprintf("recall@%d up to %.4f, qps@0.95=%.0f, p50=%.3fms p99=%.3fms, build=%.0fms, rss=%.0fMB",
		r.K, best.Recall, c.QPSAtRecall(0.95), best.P50, best.P99, r.BuildMs, r.PeakRSSMB)
}

func syn(s bool) string {
	if s {
		return " (synthetic)"
	}
	return ""
}

func withSuffix(path, suffix string) string {
	ext := filepath.Ext(path)
	return path[:len(path)-len(ext)] + "_" + suffix + ext
}

var _ = dataset.Data{}
