package main

import (
	"fmt"
	"path/filepath"
	"sort"
	"strings"

	"github.com/spf13/cobra"

	"github.com/tamnd/vectorbench/gate"
	"github.com/tamnd/vectorbench/regression"
	"github.com/tamnd/vectorbench/result"
)

type compareFlags struct {
	format           string
	failOnRegression bool
	engines          []string
	qpsDrop          float64
	p99Rise          float64
	recall           float64
}

// compareCmd diffs a candidate run against a baseline run and decides whether the
// candidate regressed (doc 09 section 2.3, doc 10 section 4). It reads the two
// summary.json files, aligns each engine's Pareto curve on a shared recall grid,
// and applies the regression gate: a metric fails only when it moves past its
// tolerance and the move is larger than the measured noise band, except a recall
// the baseline could reach going unreachable, which fails hard. With
// --fail-on-regression the command exits 6 when any engine regresses.
func compareCmd(g *globals) *cobra.Command {
	f := &compareFlags{}
	cmd := &cobra.Command{
		Use:   "compare <baseline-run-dir> <candidate-run-dir>",
		Short: "Diff a candidate run against a baseline and gate on regression",
		Args:  cobra.ExactArgs(2),
		RunE: func(cmd *cobra.Command, args []string) error {
			baseline, err := result.ReadSummary(filepath.Join(args[0], "summary.json"))
			if err != nil {
				return failErr(3, fmt.Errorf("baseline: %w", err))
			}
			candidate, err := result.ReadSummary(filepath.Join(args[1], "summary.json"))
			if err != nil {
				return failErr(3, fmt.Errorf("candidate: %w", err))
			}

			policy := gate.DefaultPolicy()
			if f.qpsDrop > 0 {
				policy.QPSDropPct = f.qpsDrop
			}
			if f.p99Rise > 0 {
				policy.P99RisePct = f.p99Rise
			}
			if f.recall > 0 {
				policy.QPSRecall = f.recall
			}
			// The threshold grid the diff reads QPS and p99 at. It must include the
			// recall the QPS gate is tied to so the gate has a row to read.
			grid := mergeRecall([]float64{0.90, 0.95, 0.99}, policy.QPSRecall)

			engines := f.engines
			if len(engines) == 0 {
				engines = enginesInRun(candidate)
			}

			var verdicts []gate.Verdict
			regressed := false
			for _, engineID := range engines {
				diff := regression.DiffRun(baseline, candidate, engineID, grid)
				// The noise band defaults to zero here: a single baseline-vs-candidate
				// compare has no replicate spread to measure, so a move past tolerance
				// fails. A nightly run that holds replicates feeds real bands in.
				v := gate.Evaluate(diff, policy, gate.NoiseBands{})
				verdicts = append(verdicts, v)
				if !v.Pass {
					regressed = true
				}
			}

			out := renderVerdicts(verdicts, f.format)
			fmt.Print(out)
			if !strings.HasSuffix(out, "\n") {
				fmt.Println()
			}

			if regressed && f.failOnRegression {
				return fail(6, "regression gate failed for %d engine(s)", countFailed(verdicts))
			}
			return nil
		},
	}
	cmd.Flags().StringVar(&f.format, "format", "text", "text or markdown")
	cmd.Flags().BoolVar(&f.failOnRegression, "fail-on-regression", false, "exit 6 if any engine regressed")
	cmd.Flags().StringSliceVar(&f.engines, "engine", nil, "compare only these engines (default: all in the candidate)")
	cmd.Flags().Float64Var(&f.qpsDrop, "qps-drop-pct", 0, "override the allowed QPS drop tolerance (percent)")
	cmd.Flags().Float64Var(&f.p99Rise, "p99-rise-pct", 0, "override the allowed p99 rise tolerance (percent)")
	cmd.Flags().Float64Var(&f.recall, "recall", 0, "override the recall the QPS and p99 gates read at")
	return cmd
}

// enginesInRun lists the engine ids present in a run's curves, sorted.
func enginesInRun(r *result.RunResult) []string {
	seen := map[string]bool{}
	for _, c := range r.Curves {
		seen[c.EngineID] = true
	}
	out := make([]string, 0, len(seen))
	for id := range seen {
		out = append(out, id)
	}
	sort.Strings(out)
	return out
}

// mergeRecall returns grid with target inserted if missing, kept sorted.
func mergeRecall(grid []float64, target float64) []float64 {
	for _, r := range grid {
		if r == target {
			return grid
		}
	}
	out := append(append([]float64{}, grid...), target)
	sort.Float64s(out)
	return out
}

// renderVerdicts prints each engine's gate verdict in the requested format.
func renderVerdicts(verdicts []gate.Verdict, format string) string {
	var b strings.Builder
	for _, v := range verdicts {
		switch format {
		case "markdown", "md":
			b.WriteString(v.Markdown())
		default:
			b.WriteString(v.String())
		}
		b.WriteString("\n")
	}
	return b.String()
}

func countFailed(verdicts []gate.Verdict) int {
	n := 0
	for _, v := range verdicts {
		if !v.Pass {
			n++
		}
	}
	return n
}
