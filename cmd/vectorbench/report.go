package main

import (
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"strings"

	"github.com/spf13/cobra"

	"github.com/tamnd/vectorbench/report"
	"github.com/tamnd/vectorbench/result"
)

type reportFlags struct {
	format string
	out    string
	title  string
}

// reportCmd turns a finished run bundle into a table, a markdown leaderboard, or
// an SVG Pareto plot (doc 09 section 2.2). It reads the per-cell result.json files
// the run wrote, so it never recomputes a number, it only renders what was
// measured.
func reportCmd(g *globals) *cobra.Command {
	f := &reportFlags{}
	cmd := &cobra.Command{
		Use:   "report <run-dir>",
		Short: "Render a run as a table, markdown leaderboard, or SVG plot",
		Args:  cobra.ExactArgs(1),
		RunE: func(cmd *cobra.Command, args []string) error {
			records, err := loadCellRecords(args[0])
			if err != nil {
				return failErr(3, err)
			}
			if len(records) == 0 {
				return fail(3, "no cell results found under %s", args[0])
			}
			curves := report.Curves(records)
			var rendered string
			switch f.format {
			case "table":
				rendered = report.Table(curves)
			case "markdown", "md":
				rendered = report.Markdown(curves)
			case "svg":
				title := f.title
				if title == "" {
					title = reportTitle(records)
				}
				rendered = report.SVG(curves, title)
			default:
				return fail(1, "unknown format %q (table, markdown, svg)", f.format)
			}
			if f.out == "" || f.out == "-" {
				fmt.Print(rendered)
				if !strings.HasSuffix(rendered, "\n") {
					fmt.Println()
				}
				return nil
			}
			if err := os.WriteFile(f.out, []byte(rendered), 0o644); err != nil {
				return failErr(1, err)
			}
			if !g.quiet {
				fmt.Printf("wrote %s\n", f.out)
			}
			return nil
		},
	}
	cmd.Flags().StringVar(&f.format, "format", "table", "table, markdown, or svg")
	cmd.Flags().StringVarP(&f.out, "out", "o", "", "write to a file instead of stdout")
	cmd.Flags().StringVar(&f.title, "title", "", "plot title (svg only)")
	return cmd
}

// loadCellRecords walks a run bundle's cells/ tree and loads every result.json as
// a V0 Record, the shape the report renderer consumes.
func loadCellRecords(runDir string) ([]*result.Record, error) {
	cellsRoot := filepath.Join(runDir, "cells")
	if _, err := os.Stat(cellsRoot); err != nil {
		// A run dir may itself be the cells root, or the user may have pointed at a
		// single cell directory. Fall back to walking what they gave us.
		cellsRoot = runDir
	}
	var out []*result.Record
	err := filepath.WalkDir(cellsRoot, func(path string, d os.DirEntry, err error) error {
		if err != nil {
			return err
		}
		if d.IsDir() || filepath.Base(path) != "result.json" {
			return nil
		}
		b, err := os.ReadFile(path)
		if err != nil {
			return err
		}
		var r result.Record
		if err := json.Unmarshal(b, &r); err != nil {
			return fmt.Errorf("%s: %w", path, err)
		}
		out = append(out, &r)
		return nil
	})
	if err != nil {
		return nil, err
	}
	return out, nil
}

// reportTitle builds a plot title from the records when the user did not pass one.
func reportTitle(records []*result.Record) string {
	if len(records) == 0 {
		return "recall vs QPS"
	}
	r := records[0]
	return fmt.Sprintf("%s, %s, k=%d", r.Dataset, r.Workload, r.K)
}
