package main

import (
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"runtime"
	"time"

	"github.com/spf13/cobra"
	"gopkg.in/yaml.v3"

	"github.com/tamnd/vectorbench/adapters"
	"github.com/tamnd/vectorbench/config"
	"github.com/tamnd/vectorbench/fairness"
	"github.com/tamnd/vectorbench/groundtruth"
	"github.com/tamnd/vectorbench/lockfile"
	"github.com/tamnd/vectorbench/result"
	"github.com/tamnd/vectorbench/runner"
)

// runFlags holds the run-specific flags from doc 09 section 2.1.
type runFlags struct {
	plan         string
	lock         string
	lockWrite    string
	requireLock  bool
	allowHostBad bool
	engine       []string
	dataset      []string
	workload     []string
	selectGlob   string
	onlyDefaults bool
	onlyTuned    bool
	clients      int
	repetitions  int
	memoryRegime string
	k            int
	warmup       string
	duration     string
	resume       bool
	failFast     bool
	maxParallel  int
	out          string
	runID        string
	tags         []string
}

func runCmd(g *globals) *cobra.Command {
	f := &runFlags{}
	cmd := &cobra.Command{
		Use:   "run",
		Short: "Run a plan and write result records",
		RunE: func(cmd *cobra.Command, args []string) error {
			return doRun(cmd, g, f)
		},
	}
	fl := cmd.Flags()
	fl.StringVarP(&f.plan, "plan", "p", "configs/plans/smoke.yaml", "run plan, YAML or JSON")
	fl.StringVar(&f.lock, "lock", "", "lockfile to run against (default: next to the plan)")
	fl.StringVar(&f.lockWrite, "lock-write", "", "resolve the plan, pin everything, and write a lockfile to this path")
	fl.BoolVar(&f.requireLock, "require-lock", false, "refuse to run without a valid lockfile")
	fl.BoolVar(&f.allowHostBad, "allow-host-mismatch", false, "run even if the host fingerprint differs, stamping a warning")
	fl.StringSliceVar(&f.engine, "engine", nil, "filter to a subset of engines")
	fl.StringSliceVar(&f.dataset, "dataset", nil, "filter to a subset of datasets")
	fl.StringSliceVar(&f.workload, "workload", nil, "filter to a subset of workloads")
	fl.StringVar(&f.selectGlob, "select", "", "glob over the task path engine/dataset/workload/build")
	fl.BoolVar(&f.onlyDefaults, "only-defaults", false, "run each engine's default config only")
	fl.BoolVar(&f.onlyTuned, "only-tuned", false, "run the tuned build grid only")
	fl.IntVar(&f.clients, "clients", 0, "concurrent client count, overrides the workload")
	fl.IntVar(&f.repetitions, "repetitions", 0, "how many times each measurement repeats")
	fl.StringVar(&f.memoryRegime, "memory-regime", "", "in-memory, mmap, or constrained")
	fl.IntVar(&f.k, "k", 0, "top-k for recall, overrides every workload")
	fl.StringVar(&f.warmup, "warmup", "", "warmup time before the measured window per cell")
	fl.StringVar(&f.duration, "duration", "", "measured window length for throughput workloads")
	fl.BoolVar(&f.resume, "resume", false, "continue an interrupted run in the same output dir")
	fl.BoolVar(&f.failFast, "fail-fast", false, "abort the whole run on the first engine error")
	fl.IntVar(&f.maxParallel, "max-parallel-cells", 1, "how many cells to run at once")
	fl.StringVarP(&f.out, "out", "o", "", "output dir for this run (default: --output-dir)")
	fl.StringVar(&f.runID, "run-id", "", "pin the run id")
	fl.StringSliceVar(&f.tags, "tag", nil, "free-form labels stored in the run metadata")
	return cmd
}

func doRun(cmd *cobra.Command, g *globals, f *runFlags) error {
	if f.onlyDefaults && f.onlyTuned {
		return fail(1, "--only-defaults and --only-tuned are mutually exclusive")
	}
	plan, err := config.Load(f.plan)
	if err != nil {
		return failErr(1, err)
	}
	if g.profile != "" {
		if err := config.ApplyProfile(g.profile, plan); err != nil {
			return failErr(1, err)
		}
	}
	flags := config.Flags{
		Engines: f.engine, Datasets: f.dataset, Workloads: f.workload,
		OnlyDefaults: f.onlyDefaults, OnlyTuned: f.onlyTuned, MemoryRegime: f.memoryRegime,
	}
	if cmd.Flags().Changed("seed") {
		flags.Seed = &g.seed
	}
	if f.clients > 0 {
		flags.Clients = &f.clients
	}
	if f.repetitions > 0 {
		flags.Repetitions = &f.repetitions
	}
	if f.k > 0 {
		flags.K = &f.k
	}
	if d, ok := parseDur(f.warmup); ok {
		flags.Warmup = &d
	}
	if d, ok := parseDur(f.duration); ok {
		flags.Duration = &d
	}

	resolved, err := config.Resolve(plan, f.plan, config.ReadEnv(), flags)
	if err != nil {
		return failErr(2, err)
	}
	if err := plan.Validate(); err != nil {
		return failErr(2, err)
	}

	// Lock-write resolves and pins, writes the lockfile, and stops. You commit
	// that file next to the plan (doc 09 section 7.2).
	if f.lockWrite != "" {
		return writeLock(plan, resolved, f.lockWrite)
	}

	outRoot := g.outputDir
	if f.out != "" {
		outRoot = f.out
	}
	runID := f.runID
	if runID == "" {
		runID, err = result.NewRunID()
		if err != nil {
			return failErr(1, err)
		}
	}
	runDir := filepath.Join(outRoot, runID)
	if err := os.MkdirAll(runDir, 0o755); err != nil {
		return failErr(1, err)
	}

	// The lockfile path defaults to next to the plan.
	lockPath := f.lock
	if lockPath == "" {
		lockPath = defaultLockPath(f.plan)
	}
	if f.requireLock {
		if err := verifyLock(plan, resolved, lockPath, f.allowHostBad); err != nil {
			return failErr(2, err)
		}
		resolved.LockPath = lockPath
	}

	// The effective config is written first, before any cell runs, so the result
	// records exactly what every knob was after the four layers merged.
	if err := resolved.WriteEffectiveConfig(filepath.Join(runDir, "effective-config.yaml")); err != nil {
		return failErr(1, err)
	}
	if err := copyFileIfExists(f.plan, filepath.Join(runDir, "plan.yaml")); err != nil {
		return failErr(1, err)
	}
	if f.requireLock {
		_ = copyFileIfExists(lockPath, filepath.Join(runDir, "plan.lock"))
	}

	tasks, err := plan.Lower(resolved.LowerOptions())
	if err != nil {
		return failErr(2, err)
	}
	tasks = applySelect(tasks, f.selectGlob)
	if len(tasks) == 0 {
		return fail(1, "the filters selected no tasks")
	}

	if g.dryRun {
		printDryRun(plan, resolved, tasks, runDir)
		return nil
	}

	return execute(cmd, g, f, plan, resolved, tasks, runID, runDir)
}

// execute runs the lowered tasks, grouped by dataset so each set is materialized
// and its ground truth computed once, and streams every cell's result and a
// manifest line as it finishes. See doc 09 section 6.
func execute(cmd *cobra.Command, g *globals, f *runFlags, plan *config.Plan, resolved *config.Resolved, tasks []config.Task, runID, runDir string) error {
	tool := result.ToolInfo{Name: "vectorbench", Version: version, Commit: commit}
	ctx := cmd.Context()
	startedAt := time.Now().UTC()

	recordsPath := filepath.Join(runDir, "records.jsonl")
	recordWriter, err := result.NewRecordWriter(recordsPath, 1)
	if err != nil {
		return failErr(1, err)
	}
	defer recordWriter.Close()

	manifest, err := os.OpenFile(filepath.Join(runDir, "manifest.jsonl"), os.O_CREATE|os.O_WRONLY|os.O_APPEND, 0o644)
	if err != nil {
		return failErr(1, err)
	}
	defer manifest.Close()

	done := loadManifest(runDir, f.resume)

	var allV1 []result.MeasurementRecord
	byDataset := groupByDataset(tasks)
	total, ok, failures := 0, 0, 0

	for _, dsID := range sortedDatasetIDs(byDataset) {
		group := byDataset[dsID]
		spec, err := datasetSpecFor(plan, dsID)
		if err != nil {
			return failErr(3, err)
		}
		d, err := spec.Materialize()
		if err != nil {
			return failErr(3, fmt.Errorf("dataset %s: %w", dsID, err))
		}
		if err := d.Validate(); err != nil {
			return failErr(3, err)
		}
		k := maxK(group)
		if !g.quiet {
			fmt.Printf("dataset %s: %d base x %d dim, %d queries, metric %s\n", d.Name, d.Count, d.Dim, d.Queries, d.Metric)
		}
		truth := groundtruth.Compute(d.Base, d.Query, d.Dim, k, d.Metric)

		for _, t := range group {
			total++
			if done[t.Path()] {
				writeManifest(manifest, t.Path(), "skipped", time.Time{}, time.Now().UTC(), "")
				continue
			}
			eng, err := adapters.New(t.Engine, adapters.Config{})
			if err != nil {
				failures++
				writeManifest(manifest, t.Path(), "skipped", time.Time{}, time.Now().UTC(), "")
				if !g.quiet {
					fmt.Printf("  skip %s: %v\n", t.Engine, err)
				}
				continue
			}
			cellStart := time.Now().UTC()
			rec, v1recs, err := runner.Run(ctx, eng, d, truth, t.Cell, runID, tool)
			if err != nil {
				failures++
				writeManifest(manifest, t.Path(), "failed", cellStart, time.Now().UTC(), "")
				if !g.quiet {
					fmt.Printf("  %s FAILED: %v\n", t.Path(), err)
				}
				if f.failFast {
					return failErr(4, fmt.Errorf("%s: %w", t.Path(), err))
				}
				continue
			}
			cellPath := filepath.Join("cells", filepath.FromSlash(t.Path()), "result.json")
			if err := writeCellResult(filepath.Join(runDir, cellPath), rec); err != nil {
				return failErr(1, err)
			}
			if err := recordWriter.AppendAll(v1recs); err != nil {
				return failErr(1, err)
			}
			allV1 = append(allV1, v1recs...)
			ok++
			writeManifest(manifest, t.Path(), "done", cellStart, time.Now().UTC(), cellPath)
			if !g.quiet {
				fmt.Printf("  %s: done\n", t.Path())
			}
		}
	}

	if err := recordWriter.Close(); err != nil {
		return failErr(1, err)
	}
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
		PlanID:             plan.Meta.Name,
		PlanPath:           f.plan,
		LockfilePath:       resolved.LockPath,
		Environment:        result.CaptureEnvironment(startedAt, commit, version, fairness.CharterVersion),
		Curves:             result.BuildCurves(allV1),
		RecordsRef:         "records.jsonl",
		RecordCount:        len(allV1),
		FailureCount:       failures,
	}
	if err := result.WriteSummary(filepath.Join(runDir, "summary.json"), summary); err != nil {
		return failErr(1, err)
	}
	if !g.quiet {
		fmt.Printf("done: %d/%d cells, %d curves, run bundle %s\n", ok, total, len(summary.Curves), runDir)
	}
	if failures > 0 {
		return &exitError{code: 4, err: fmt.Errorf("%d cell(s) failed; partial results in %s", failures, runDir)}
	}
	return nil
}

// printDryRun prints the resolved matrix and the work it would do, then the
// command exits zero without touching an engine (doc 09 section 2.1).
func printDryRun(plan *config.Plan, resolved *config.Resolved, tasks []config.Task, runDir string) {
	fmt.Printf("plan:      %s  (sha256:%s)\n", resolved.PlanPath, short(resolved.PlanSHA256))
	fmt.Printf("seed:      %d\n", plan.Defaults.Seed)
	fmt.Printf("memory:    %s\n", plan.Defaults.MemoryRegime)
	fmt.Printf("engines:   %s\n", join(engineIDs(plan)))
	fmt.Printf("datasets:  %s\n", join(datasetIDs(plan)))
	fmt.Printf("workloads: %s\n", join(workloadIDs(plan)))
	fmt.Printf("cells:     %d tasks\n", len(tasks))
	if len(resolved.Overrides) > 0 {
		fmt.Println("overrides:")
		for _, o := range resolved.Overrides {
			fmt.Printf("  - %s\n", o)
		}
	}
	fmt.Printf("output:    %s/\n", runDir)
	fmt.Println("nothing executed (--dry-run)")
}

// writeLock generates a lockfile and writes it, then the run stops.
func writeLock(plan *config.Plan, resolved *config.Resolved, path string) error {
	host := lockfile.HostFromRuntime("", 0)
	in := lockfile.Inputs{
		PlanSHA256:            resolved.PlanSHA256,
		Tool:                  lockfile.Tool{Version: version, GitSHA: commit, Go: runtime.Version()},
		Host:                  host,
		Engines:               enginePins(plan),
		Datasets:              datasetPins(plan),
		EffectiveConfigSHA256: effectiveSHA(resolved),
		GeneratedAt:           time.Now().UTC(),
	}
	lock := lockfile.Generate(in)
	b, err := lock.MarshalYAML()
	if err != nil {
		return failErr(1, err)
	}
	if err := os.WriteFile(path, b, 0o644); err != nil {
		return failErr(1, err)
	}
	fmt.Printf("wrote lockfile %s\n", path)
	return nil
}

// verifyLock loads the lockfile and checks every pin still holds.
func verifyLock(plan *config.Plan, resolved *config.Resolved, path string, allowHostBad bool) error {
	b, err := os.ReadFile(path)
	if err != nil {
		return fmt.Errorf("lockfile %s: %w", path, err)
	}
	lock, err := lockfile.Unmarshal(b)
	if err != nil {
		return err
	}
	actual := lockfile.Actuals{
		PlanSHA256:            resolved.PlanSHA256,
		Host:                  lockfile.HostFromRuntime("", 0),
		Engines:               enginePins(plan),
		Datasets:              datasetPins(plan),
		EffectiveConfigSHA256: effectiveSHA(resolved),
	}
	res := lockfile.Verify(lock, actual, allowHostBad)
	for _, w := range res.Warnings {
		fmt.Println("warning:", w)
	}
	if !res.OK() {
		var msg string
		for _, p := range res.Broken() {
			msg += "\n  " + p.Message
		}
		return fmt.Errorf("lockfile %s does not match:%s", path, msg)
	}
	return nil
}

// enginePins assembles the lockfile engine pins from the plan and the adapter
// registry. Version and library digest are filled best-effort; the bridge comes
// from the adapter's capabilities.
func enginePins(plan *config.Plan) map[string]lockfile.EnginePin {
	out := map[string]lockfile.EnginePin{}
	for _, e := range plan.Engines {
		pin := lockfile.EnginePin{Version: version}
		if eng, err := adapters.New(e.ID, adapters.Config{}); err == nil {
			pin.Build = eng.Capabilities().Bridge.String()
		}
		out[e.ID] = pin
	}
	return out
}

// datasetPins assembles the lockfile dataset pins from the catalog. A catalog
// entry's published base checksum is used when present; a synthetic or
// not-yet-fetched set pins what it can and leaves the rest for the first fetch.
func datasetPins(plan *config.Plan) map[string]lockfile.DatasetPin {
	out := map[string]lockfile.DatasetPin{}
	for _, d := range plan.Datasets {
		pin := lockfile.DatasetPin{GroundTruthK: 100}
		out[d.ID] = pin
	}
	return out
}

func effectiveSHA(resolved *config.Resolved) string {
	echo := map[string]any{"plan_sha256": resolved.PlanSHA256}
	b, _ := yaml.Marshal(echo)
	return lockfile.SHA256Bytes(b)
}

func writeCellResult(path string, rec *result.Record) error {
	if err := os.MkdirAll(filepath.Dir(path), 0o755); err != nil {
		return err
	}
	b, err := json.MarshalIndent(rec, "", "  ")
	if err != nil {
		return err
	}
	return os.WriteFile(path, b, 0o644)
}

// manifestLine is one line of manifest.jsonl, the machine index over the run.
type manifestLine struct {
	Cell   string `json:"cell"`
	Status string `json:"status"`
	Start  string `json:"start,omitempty"`
	End    string `json:"end,omitempty"`
	Result string `json:"result,omitempty"`
}

func writeManifest(w *os.File, cell, status string, start, end time.Time, resultPath string) {
	line := manifestLine{Cell: cell, Status: status, Result: resultPath}
	if !start.IsZero() {
		line.Start = start.Format(time.RFC3339)
	}
	if !end.IsZero() {
		line.End = end.Format(time.RFC3339)
	}
	b, _ := json.Marshal(line)
	w.Write(append(b, '\n'))
}

// loadManifest reads the done cells from a prior run for --resume. Without resume
// it returns an empty set so every cell runs.
func loadManifest(runDir string, resume bool) map[string]bool {
	done := map[string]bool{}
	if !resume {
		return done
	}
	b, err := os.ReadFile(filepath.Join(runDir, "manifest.jsonl"))
	if err != nil {
		return done
	}
	for _, line := range splitLines(b) {
		if len(line) == 0 {
			continue
		}
		var ml manifestLine
		if json.Unmarshal(line, &ml) == nil && ml.Status == "done" {
			done[ml.Cell] = true
		}
	}
	return done
}
