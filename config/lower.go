package config

import (
	"fmt"
	"os"
	"sort"

	"github.com/tamnd/vectorbench/adapters"
	"github.com/tamnd/vectorbench/dataset"
	"github.com/tamnd/vectorbench/runner"
	"github.com/tamnd/vectorbench/spi"
)

// knownWorkloads are the workload ids the plan grammar accepts, defined in
// doc 05. Only static is executed end to end today; the others validate and lower
// but their generators land with the workloads task.
var knownWorkloads = map[string]bool{
	"static": true, "concurrent": true, "filtered": true, "hybrid": true, "streaming": true,
}

// Task is one lowered cell of the matrix before execution: a single engine build
// on one dataset under one workload, carrying the runner cell that sweeps the
// effort grid. The Path is the four-part task path used by --select globs and the
// on-disk layout, engine/dataset/workload/build.
type Task struct {
	Engine    string
	Dataset   string
	Workload  string
	BuildName string // the build-grid label, e.g. "m16-efc200" or "defaults"
	Profile   string // "defaults" or "tuned"
	Cell      runner.Cell
}

// Path returns the four-part task path engine/dataset/workload/build.
func (t Task) Path() string {
	return t.Engine + "/" + t.Dataset + "/" + t.Workload + "/" + t.BuildName
}

// ValidationError marks a plan that failed validation, which the CLI maps to
// exit 2 (ConfigError).
type ValidationError struct{ msg string }

func (e *ValidationError) Error() string { return e.msg }

func invalid(format string, args ...any) error {
	return &ValidationError{msg: fmt.Sprintf(format, args...)}
}

// Validate checks the plan against the adapter and dataset registries and the
// known workloads before any work starts. A failure here is exit 2. The check
// never touches the network or an engine, so `run --dry-run` is a fast offline
// lint. See doc 09 section 3.5.
func (p *Plan) Validate() error {
	if len(p.Engines) == 0 {
		return invalid("plan has no engines")
	}
	if len(p.Datasets) == 0 {
		return invalid("plan has no datasets")
	}
	if len(p.Workloads) == 0 {
		return invalid("plan has no workloads")
	}
	registered := map[string]bool{}
	for _, name := range adapters.Names() {
		registered[name] = true
	}
	for _, e := range p.Engines {
		if e.ID == "" {
			return invalid("an engine entry has an empty id")
		}
		if !registered[e.ID] {
			return invalid("engine %q is not a registered adapter", e.ID)
		}
		if !e.Defaults && e.Tuned.empty() {
			return invalid("engine %q declares neither defaults nor a tuned grid, so it is a no-op", e.ID)
		}
	}
	for _, d := range p.Datasets {
		if d.ID == "" {
			return invalid("a dataset entry has an empty id")
		}
		if _, ok := dataset.Lookup(d.ID); !ok && d.Kind == "" {
			return invalid("dataset %q is not in the catalog and carries no inline kind", d.ID)
		}
	}
	for _, w := range p.Workloads {
		if !knownWorkloads[w.ID] {
			return invalid("workload %q is not a known workload", w.ID)
		}
	}
	// A non-empty matrix is required: at least one engine produces at least one
	// build.
	tasks, err := p.Lower(nil)
	if err != nil {
		return err
	}
	if len(tasks) == 0 {
		return invalid("the plan expands to an empty matrix")
	}
	return nil
}

func (g Grid) empty() bool {
	return len(g.Build) == 0 && len(g.Effort) == 0
}

// LowerOptions narrows what Lower expands, mirroring the run filter flags. Empty
// slices mean no filter. OnlyDefaults and OnlyTuned are mutually exclusive and
// the caller is expected to have rejected both being set.
type LowerOptions struct {
	Engines      []string
	Datasets     []string
	Workloads    []string
	OnlyDefaults bool
	OnlyTuned    bool
	KOverride    int // 0 means use the workload or plan k
}

// Lower expands the plan into the flat task list the executor runs. For each
// engine it produces a defaults task (when defaults is set and OnlyTuned is not)
// plus one task per build-grid point of the tuned grid (when OnlyDefaults is not),
// each crossed with every dataset and workload. The effort grid is carried on the
// cell so one task sweeps the whole curve. A nil opts means no filter.
func (p *Plan) Lower(opts *LowerOptions) ([]Task, error) {
	if opts == nil {
		opts = &LowerOptions{}
	}
	engineSet := toSet(opts.Engines)
	datasetSet := toSet(opts.Datasets)
	workloadSet := toSet(opts.Workloads)

	var tasks []Task
	for _, e := range p.Engines {
		if engineSet != nil && !engineSet[e.ID] {
			continue
		}
		for _, d := range p.Datasets {
			if datasetSet != nil && !datasetSet[d.ID] {
				continue
			}
			for _, w := range p.Workloads {
				if workloadSet != nil && !workloadSet[w.ID] {
					continue
				}
				k := p.kFor(w, opts.KOverride)
				if e.Defaults && !opts.OnlyTuned {
					tasks = append(tasks, p.defaultsTask(e, d, w, k))
				}
				if !opts.OnlyDefaults && !e.Tuned.empty() {
					tasks = append(tasks, p.tunedTasks(e, d, w, k)...)
				}
			}
		}
	}
	return tasks, nil
}

// kFor picks the recall k for a workload: a flag override wins, then the
// workload's own k, then the plan default.
func (p *Plan) kFor(w Workload, override int) int {
	if override > 0 {
		return override
	}
	if w.K > 0 {
		return w.K
	}
	return p.Defaults.K
}

// defaultsTask builds the defaults cell for an engine: no build params, so the
// adapter uses its own out-of-the-box config, swept over the tuned effort grid if
// one is given, otherwise a single default point.
func (p *Plan) defaultsTask(e Engine, d Dataset, w Workload, k int) Task {
	grid := effortGrid(e.Tuned.Effort)
	if len(grid) == 0 {
		grid = []spi.Params{{}}
	}
	return Task{
		Engine: e.ID, Dataset: d.ID, Workload: w.ID, BuildName: "defaults", Profile: "defaults",
		Cell: runner.Cell{
			Engine:      e.ID,
			Profile:     spi.Profile("defaults"),
			Method:      spi.Method(e.Method),
			EffortGrid:  grid,
			K:           k,
			Warmup:      int(p.Defaults.Warmup.D().Seconds()),
			Concurrency: clientsFor(w),
		},
	}
}

// tunedTasks builds one cell per build-grid point of the tuned grid. The build
// grid is the cartesian product of its parameter lists, so {m:[16,32],
// ef_construction:[200,500]} yields four builds, each with the full effort sweep.
func (p *Plan) tunedTasks(e Engine, d Dataset, w Workload, k int) []Task {
	builds := buildGrid(e.Tuned.Build)
	grid := effortGrid(e.Tuned.Effort)
	if len(grid) == 0 {
		grid = []spi.Params{{}}
	}
	var out []Task
	for _, bp := range builds {
		out = append(out, Task{
			Engine: e.ID, Dataset: d.ID, Workload: w.ID, BuildName: buildLabel(bp), Profile: "tuned",
			Cell: runner.Cell{
				Engine:      e.ID,
				Profile:     spi.Profile("tuned"),
				Method:      spi.Method(e.Method),
				BuildParams: bp,
				EffortGrid:  grid,
				K:           k,
				Warmup:      int(p.Defaults.Warmup.D().Seconds()),
				Concurrency: clientsFor(w),
			},
		})
	}
	return out
}

// clientsFor returns the first client count of a workload, defaulting to 1. The
// full client sweep of a concurrent workload lands with the workloads task; the
// static path runs single-client.
func clientsFor(w Workload) int {
	if len(w.Clients) > 0 && w.Clients[0] > 0 {
		return w.Clients[0]
	}
	return 1
}

// buildGrid returns the cartesian product of a build grid's parameter lists as a
// list of param bags, in a deterministic order so the build labels are stable.
func buildGrid(build map[string][]int) []spi.Params {
	if len(build) == 0 {
		return []spi.Params{{}}
	}
	keys := sortedKeys(build)
	out := []spi.Params{{}}
	for _, key := range keys {
		var next []spi.Params
		for _, prefix := range out {
			for _, v := range build[key] {
				p := spi.Params{}
				for k2, v2 := range prefix {
					p[k2] = v2
				}
				p[key] = v
				next = append(next, p)
			}
		}
		out = next
	}
	return out
}

// effortGrid lifts an effort grid into one param bag per swept level. The grid is
// expected to carry a single knob (ef_search or nprobe); each value is one point
// on the curve. When more than one effort knob is given they are zipped by index.
func effortGrid(effort map[string][]int) []spi.Params {
	if len(effort) == 0 {
		return nil
	}
	keys := sortedKeys(effort)
	n := 0
	for _, key := range keys {
		if len(effort[key]) > n {
			n = len(effort[key])
		}
	}
	out := make([]spi.Params, n)
	for i := 0; i < n; i++ {
		p := spi.Params{}
		for _, key := range keys {
			vals := effort[key]
			if i < len(vals) {
				p[key] = vals[i]
			}
		}
		out[i] = p
	}
	return out
}

// buildLabel renders a build param bag into the directory label, e.g.
// {m:16, ef_construction:200} -> "m16-efc200". An empty bag is "defaults".
func buildLabel(p spi.Params) string {
	if len(p) == 0 {
		return "defaults"
	}
	var parts []string
	for _, key := range sortedParamKeys(p) {
		parts = append(parts, abbrev(key)+fmt.Sprint(p[key]))
	}
	return joinDash(parts)
}

// abbrev shortens the common build knob names for the directory label.
func abbrev(key string) string {
	switch key {
	case "ef_construction":
		return "efc"
	case "nlist":
		return "nlist"
	default:
		return key
	}
}

// ResolveDataset turns a plan dataset into a materializable spec. An inline kind
// is used as given; otherwise the catalog entry is mapped to a synthetic or file
// spec. A synthetic catalog entry materializes from its derivation seed; a
// download-only catalog entry without a local cache is an error the caller maps
// to exit 3.
func (d Dataset) ResolveDataset() (DatasetSpec, error) {
	if d.Kind != "" {
		return DatasetSpec{
			Name: nameOr(d.ID, d.Kind), Kind: d.Kind, Metric: d.Metric, Dim: d.Dim,
			Count: d.Count, Queries: d.Queries, Clusters: d.Clusters, Seed: d.Seed,
			BaseFile: d.BaseFile, QueryFile: d.QueryFile, BaseLimit: d.BaseLimit,
		}, nil
	}
	entry, ok := dataset.Lookup(d.ID)
	if !ok {
		return DatasetSpec{}, fmt.Errorf("dataset %q not in catalog", d.ID)
	}
	if entry.Derived != nil && entry.Derived.Kind == "synthetic" {
		return DatasetSpec{
			Name: entry.ID, Kind: "synthetic", Metric: entry.Metric, Dim: entry.Dim,
			Count: int(entry.BaseCount), Queries: int(entry.QueryCount), Clusters: 0,
			Seed: int64(entry.Derived.Seed),
		}, nil
	}
	return DatasetSpec{}, fmt.Errorf("dataset %q must be fetched into the cache first (run fetch)", d.ID)
}

// DatasetSpec is the execution-layer dataset, materialized in memory by
// Materialize in materialize.go. The plan grammar lowers into it.
type DatasetSpec struct {
	Name      string
	Kind      string
	Metric    string
	Dim       int
	Count     int
	Queries   int
	Clusters  int
	Seed      int64
	BaseFile  string
	QueryFile string
	BaseLimit int
}

func toSet(items []string) map[string]bool {
	if len(items) == 0 {
		return nil
	}
	m := make(map[string]bool, len(items))
	for _, it := range items {
		m[it] = true
	}
	return m
}

func sortedKeys(m map[string][]int) []string {
	keys := make([]string, 0, len(m))
	for k := range m {
		keys = append(keys, k)
	}
	sort.Strings(keys)
	return keys
}

func sortedParamKeys(p spi.Params) []string {
	keys := make([]string, 0, len(p))
	for k := range p {
		keys = append(keys, k)
	}
	sort.Strings(keys)
	return keys
}

func joinDash(parts []string) string {
	out := ""
	for i, p := range parts {
		if i > 0 {
			out += "-"
		}
		out += p
	}
	return out
}

func nameOr(id, fallback string) string {
	if id != "" {
		return id
	}
	return fallback
}

func readFile(path string) ([]byte, error) {
	return os.ReadFile(path)
}
