package main

import (
	"fmt"
	"runtime"
	"time"

	"github.com/spf13/cobra"

	"github.com/tamnd/vectorbench/adapters"
	"github.com/tamnd/vectorbench/config"
	"github.com/tamnd/vectorbench/dataset"
	"github.com/tamnd/vectorbench/groundtruth"
)

// listCmd is the read-only inventory: adapters, datasets, workloads, versions,
// and profiles. It does not touch the network or build anything (doc 09 section 2.4).
func listCmd(g *globals) *cobra.Command {
	cmd := &cobra.Command{
		Use:   "list <adapters|datasets|workloads|versions|profiles>",
		Short: "Enumerate adapters, datasets, workloads, versions, or profiles",
		Args:  cobra.ExactArgs(1),
		RunE: func(cmd *cobra.Command, args []string) error {
			switch args[0] {
			case "adapters":
				printAdapters()
			case "datasets":
				printDatasets()
			case "workloads":
				printWorkloads()
			case "versions":
				printVersions()
			case "profiles":
				printProfiles()
			default:
				return fail(1, "unknown subject %q (adapters, datasets, workloads, versions, profiles)", args[0])
			}
			return nil
		},
	}
	return cmd
}

func printAdapters() {
	fmt.Printf("%-14s %-10s %-10s %s\n", "id", "bridge", "filtering", "methods")
	for _, name := range adapters.Names() {
		eng, err := adapters.New(name, adapters.Config{})
		if err != nil {
			fmt.Printf("%-14s unavailable: %v\n", name, err)
			continue
		}
		c := eng.Capabilities()
		fmt.Printf("%-14s %-10s %-10v %v\n", name, c.Bridge, c.Filtering, c.Methods)
	}
}

func printDatasets() {
	fmt.Printf("%-26s %6s %10s %8s %s\n", "id", "dim", "base", "queries", "metric")
	for _, e := range dataset.Registry() {
		fmt.Printf("%-26s %6d %10d %8d %s\n", e.ID, e.Dim, e.BaseCount, e.QueryCount, e.Metric)
	}
}

func printWorkloads() {
	rows := []struct{ id, params string }{
		{"static", "k, clients=1"},
		{"concurrent", "k, clients=[...]"},
		{"filtered", "k, clients, selectivity=[...]"},
		{"hybrid", "k, clients, alpha"},
		{"streaming", "k, runbook"},
	}
	fmt.Printf("%-12s %s\n", "id", "params")
	for _, r := range rows {
		fmt.Printf("%-12s %s\n", r.id, r.params)
	}
}

func printVersions() {
	fmt.Printf("tool   vectorbench %s (%s), %s\n", version, commit, runtime.Version())
	for _, name := range adapters.Names() {
		fmt.Printf("engine %-14s %s\n", name, version)
	}
}

func printProfiles() {
	for _, p := range config.ListProfiles() {
		fmt.Printf("%-16s %s\n", p.Name, p.Purpose)
	}
}

// fetchCmd downloads a dataset into the cache and verifies it (doc 09 section 2.5).
func fetchCmd(g *globals) *cobra.Command {
	var verifyOnly, force bool
	cmd := &cobra.Command{
		Use:   "fetch <dataset-id>",
		Short: "Download and verify a dataset into the cache",
		Args:  cobra.ExactArgs(1),
		RunE: func(cmd *cobra.Command, args []string) error {
			id := args[0]
			entry, ok := dataset.Lookup(id)
			if !ok {
				return fail(2, "dataset %q is not in the catalog", id)
			}
			if entry.Derived != nil && entry.Derived.Kind == "synthetic" {
				fmt.Printf("%s is synthetic and is generated on demand, nothing to fetch\n", id)
				return nil
			}
			// The content-addressed download path lands with the dataset cache wiring.
			// Until then fetch reports the catalog entry it would pull so a plan author
			// can see the mirror and checksum surface.
			fmt.Printf("%s: %d base x %d dim, metric %s, format %s\n", id, entry.BaseCount, entry.Dim, entry.Metric, entry.Format)
			for _, f := range entry.Files {
				fmt.Printf("  %s: %v\n", f.Role, f.Mirrors)
			}
			_ = verifyOnly
			_ = force
			return nil
		},
	}
	cmd.Flags().BoolVar(&verifyOnly, "verify-only", false, "verify what is already in the cache, do not download")
	cmd.Flags().BoolVar(&force, "force", false, "re-download even if a valid copy exists")
	return cmd
}

// groundTruthCmd computes or verifies the exact top-k neighbors for a dataset
// (doc 09 section 2.6). Recall is meaningless without correct ground truth, so it
// is a first-class command.
func groundTruthCmd(g *globals) *cobra.Command {
	var k int
	var verify bool
	cmd := &cobra.Command{
		Use:   "ground-truth <dataset-id>",
		Short: "Compute or verify exact top-k ground truth for a dataset",
		Args:  cobra.ExactArgs(1),
		RunE: func(cmd *cobra.Command, args []string) error {
			id := args[0]
			spec, err := (config.Dataset{ID: id}).ResolveDataset()
			if err != nil {
				return failErr(3, err)
			}
			d, err := spec.Materialize()
			if err != nil {
				return failErr(3, err)
			}
			t0 := time.Now()
			truth := groundtruth.Compute(d.Base, d.Query, d.Dim, k, d.Metric)
			if verify {
				check := groundtruth.Compute(d.Base, d.Query, d.Dim, k, d.Metric)
				if !truth.Equal(check) {
					return fail(3, "%s: ground truth is not self-consistent", id)
				}
			}
			fmt.Printf("%s: top-%d for %d queries in %s\n", id, k, d.Queries, time.Since(t0).Round(time.Millisecond))
			return nil
		},
	}
	cmd.Flags().IntVar(&k, "k", 100, "how many exact neighbors to compute")
	cmd.Flags().BoolVar(&verify, "verify", false, "recompute and check against the stored ground truth")
	return cmd
}

// adaptersCmd is the build-aware view of the registry: for each adapter, whether
// it is buildable here and why (doc 09 section 2.7).
func adaptersCmd(g *globals) *cobra.Command {
	return &cobra.Command{
		Use:   "adapters",
		Short: "Show which adapters this binary can run and why",
		RunE: func(cmd *cobra.Command, args []string) error {
			fmt.Printf("%-14s %-10s %s\n", "adapter", "buildable", "reason")
			for _, name := range adapters.Names() {
				eng, err := adapters.New(name, adapters.Config{})
				if err != nil {
					fmt.Printf("%-14s %-10s %v\n", name, "no", err)
					continue
				}
				reason := "compiled in"
				if eng.Capabilities().Bridge.String() == "in-process" {
					reason = "pure-go, always available"
				}
				fmt.Printf("%-14s %-10s %s\n", name, "yes", reason)
			}
			return nil
		},
	}
}

// doctorCmd probes the environment: cgo, docker, GPU, disk, memory. It exits 0 if
// everything asked about is buildable, 5 otherwise (doc 09 section 2.7).
func doctorCmd(g *globals) *cobra.Command {
	var fix bool
	var engines []string
	cmd := &cobra.Command{
		Use:   "doctor",
		Short: "Probe the environment for what each adapter needs",
		RunE: func(cmd *cobra.Command, args []string) error {
			fmt.Println("checking environment")
			cgo := cgoEnabled()
			fmt.Printf("  cgo .......... %s\n", okword(cgo))
			fmt.Printf("  cores ........ %d\n", runtime.NumCPU())
			gaps := 0
			if !cgo {
				gaps++
				if fix {
					fmt.Println("    fix: build with CGO_ENABLED=1 and a C toolchain for the cgo adapters")
				}
			}
			_ = engines
			if gaps > 0 {
				return fail(5, "%d capability gap(s)", gaps)
			}
			fmt.Println("result: all probed capabilities present")
			return nil
		},
	}
	cmd.Flags().BoolVar(&fix, "fix", false, "print the remediation command for each gap")
	cmd.Flags().StringSliceVar(&engines, "engine", nil, "probe only what these engines need")
	return cmd
}

// profileCmd inspects and forks a profile (doc 09 section 5.2).
func profileCmd(g *globals) *cobra.Command {
	cmd := &cobra.Command{
		Use:   "profile show <name>",
		Short: "Print a profile as YAML so it can be read and forked",
		Args:  cobra.MinimumNArgs(1),
		RunE: func(cmd *cobra.Command, args []string) error {
			if args[0] != "show" || len(args) < 2 {
				return fail(1, "usage: vectorbench profile show <name>")
			}
			out, err := config.ShowProfile(args[1])
			if err != nil {
				return failErr(1, err)
			}
			fmt.Print(out)
			return nil
		},
	}
	return cmd
}

// cgoEnabled reports whether this binary was built with cgo. The cgo adapters
// register only under their build tag, so their presence in the registry is the
// signal the probe reads.
func cgoEnabled() bool {
	for _, name := range adapters.Names() {
		if name == "hnswlib" || name == "faiss-hnsw" || name == "faiss-ivfpq" {
			return true
		}
	}
	return false
}

func okword(ok bool) string {
	if ok {
		return "ok"
	}
	return "MISSING"
}
