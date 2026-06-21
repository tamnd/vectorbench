package config

import (
	"fmt"
	"os"
	"path/filepath"
	"sort"

	"gopkg.in/yaml.v3"
)

// Env holds the environment-layer overrides the CLI reads. These sit above the
// plan for operational knobs that change per machine, not per experiment, so a CI
// runner can set the cache dir and output dir once and every plan inherits them.
// See doc 09 section 4.1.
type Env struct {
	CacheDir   string
	OutputDir  string
	ConfigPath string
	Seed       *int64
	LogLevel   string
	LogFormat  string
	NoColor    bool
}

// ReadEnv reads the VECTORBENCH_* environment variables the CLI honors. Only the
// machine-shaped operational knobs live here; the experiment definition stays in
// the plan, never in the environment.
func ReadEnv() Env {
	e := Env{
		CacheDir:   os.Getenv("VECTORBENCH_CACHE_DIR"),
		OutputDir:  os.Getenv("VECTORBENCH_OUTPUT_DIR"),
		ConfigPath: os.Getenv("VECTORBENCH_CONFIG"),
		LogLevel:   os.Getenv("VECTORBENCH_LOG_LEVEL"),
		LogFormat:  os.Getenv("VECTORBENCH_LOG_FORMAT"),
	}
	if v := os.Getenv("VECTORBENCH_SEED"); v != "" {
		var n int64
		if _, err := fmt.Sscan(v, &n); err == nil {
			e.Seed = &n
		}
	}
	if os.Getenv("NO_COLOR") != "" {
		e.NoColor = true
	}
	return e
}

// Flags holds the command-line override layer, the top of the four layers. A nil
// pointer or empty slice means the flag was not set, so it leaves the plan value
// alone. This is a deep merge: setting Clients overrides only the client count,
// not the rest of the workload. See doc 09 section 4.
type Flags struct {
	Engines      []string
	Datasets     []string
	Workloads    []string
	OnlyDefaults bool
	OnlyTuned    bool
	Clients      *int
	Repetitions  *int
	MemoryRegime string
	K            *int
	Warmup       *Duration
	Duration     *Duration
	OutputDir    string
	Seed         *int64
}

// Resolved is the outcome of merging the four precedence layers. Plan is the
// merged plan, every knob post-merge. Overrides is the human-readable diff of
// what env and flags changed relative to the plan. ResolvedFrom records the
// provenance of each layer for the effective-config echo. See doc 09 section 4.2.
type Resolved struct {
	Plan       *Plan
	PlanPath   string
	PlanSHA256 string
	LockPath   string
	LockSHA256 string
	Env        Env
	Flags      Flags
	Overrides  []string
}

// Resolve merges built-in defaults, the plan, the environment, and the flags into
// one effective config and records the override diff. The plan already carries
// the built-in defaults from Load. Env sits above the plan for operational knobs,
// flags sit above everything. A profile, when applied, has already been folded
// into the plan before Resolve runs.
func Resolve(plan *Plan, planPath string, env Env, flags Flags) (*Resolved, error) {
	r := &Resolved{Plan: plan, PlanPath: planPath, Env: env, Flags: flags}
	sum, err := plan.SHA256()
	if err != nil {
		return nil, err
	}
	r.PlanSHA256 = sum

	// Env layer: seed is the only experiment-shaped knob env may touch, and it is
	// rarely used.
	if env.Seed != nil && *env.Seed != plan.Defaults.Seed {
		r.Overrides = append(r.Overrides, fmt.Sprintf("defaults.seed: env VECTORBENCH_SEED=%d overrode plan value %d", *env.Seed, plan.Defaults.Seed))
		plan.Defaults.Seed = *env.Seed
	}

	// Flag layer: each set flag overrides its key and records the diff.
	if flags.Seed != nil && *flags.Seed != plan.Defaults.Seed {
		r.Overrides = append(r.Overrides, fmt.Sprintf("defaults.seed: flag --seed %d overrode %d", *flags.Seed, plan.Defaults.Seed))
		plan.Defaults.Seed = *flags.Seed
	}
	if flags.Repetitions != nil && *flags.Repetitions != plan.Defaults.Repetitions {
		r.Overrides = append(r.Overrides, fmt.Sprintf("defaults.repetitions: flag --repetitions %d overrode %d", *flags.Repetitions, plan.Defaults.Repetitions))
		plan.Defaults.Repetitions = *flags.Repetitions
	}
	if flags.MemoryRegime != "" && flags.MemoryRegime != plan.Defaults.MemoryRegime {
		r.Overrides = append(r.Overrides, fmt.Sprintf("defaults.memory_regime: flag --memory-regime %s overrode %s", flags.MemoryRegime, plan.Defaults.MemoryRegime))
		plan.Defaults.MemoryRegime = flags.MemoryRegime
	}
	if flags.K != nil && *flags.K != plan.Defaults.K {
		r.Overrides = append(r.Overrides, fmt.Sprintf("defaults.k: flag --k %d overrode %d", *flags.K, plan.Defaults.K))
		plan.Defaults.K = *flags.K
	}
	if flags.Warmup != nil {
		plan.Defaults.Warmup = *flags.Warmup
	}
	if flags.Duration != nil {
		plan.Defaults.Duration = *flags.Duration
	}
	if len(flags.Engines) > 0 {
		r.Overrides = append(r.Overrides, fmt.Sprintf("engines: flag --engine narrowed the matrix to %v", flags.Engines))
	}
	if len(flags.Datasets) > 0 {
		r.Overrides = append(r.Overrides, fmt.Sprintf("datasets: flag --dataset narrowed the matrix to %v", flags.Datasets))
	}
	if len(flags.Workloads) > 0 {
		r.Overrides = append(r.Overrides, fmt.Sprintf("workloads: flag --workload narrowed the matrix to %v", flags.Workloads))
	}
	if flags.Clients != nil {
		r.Overrides = append(r.Overrides, fmt.Sprintf("workloads.clients: flag --clients %d overrode the workload client counts", *flags.Clients))
		for i := range plan.Workloads {
			plan.Workloads[i].Clients = IntList{*flags.Clients}
		}
	}

	// The plan sha is recomputed after the merge so the echo records the resolved
	// plan, not the pre-merge one.
	sum2, err := plan.SHA256()
	if err != nil {
		return nil, err
	}
	r.PlanSHA256 = sum2
	return r, nil
}

// LowerOptions builds the lowering filter from the resolved flags.
func (r *Resolved) LowerOptions() *LowerOptions {
	opts := &LowerOptions{
		Engines:      r.Flags.Engines,
		Datasets:     r.Flags.Datasets,
		Workloads:    r.Flags.Workloads,
		OnlyDefaults: r.Flags.OnlyDefaults,
		OnlyTuned:    r.Flags.OnlyTuned,
	}
	if r.Flags.K != nil {
		opts.KOverride = *r.Flags.K
	}
	return opts
}

// effectiveEcho is the on-disk shape of effective-config.yaml from doc 09
// section 4.2: the provenance of each layer, the override diff, and the full
// merged plan.
type effectiveEcho struct {
	ResolvedFrom map[string]any `yaml:"resolved_from"`
	Overrides    []string       `yaml:"overrides"`
	Effective    *Plan          `yaml:"effective"`
}

// WriteEffectiveConfig serializes the resolved config and writes it verbatim into
// the run directory before the first cell runs, so the result says exactly what
// every knob was after all four layers merged. See doc 09 section 4.2.
func (r *Resolved) WriteEffectiveConfig(path string) error {
	resolvedFrom := map[string]any{
		"defaults": "builtin",
		"plan":     map[string]any{"path": r.PlanPath, "sha256": r.PlanSHA256},
	}
	if r.LockPath != "" {
		resolvedFrom["lockfile"] = map[string]any{"path": r.LockPath, "sha256": r.LockSHA256}
	}
	envEcho := map[string]string{}
	if r.Env.CacheDir != "" {
		envEcho["VECTORBENCH_CACHE_DIR"] = r.Env.CacheDir
	}
	if r.Env.OutputDir != "" {
		envEcho["VECTORBENCH_OUTPUT_DIR"] = r.Env.OutputDir
	}
	if len(envEcho) > 0 {
		resolvedFrom["env"] = envEcho
	}
	flagsEcho := map[string]any{}
	if len(r.Flags.Engines) > 0 {
		flagsEcho["engine"] = r.Flags.Engines
	}
	if r.Flags.Clients != nil {
		flagsEcho["clients"] = *r.Flags.Clients
	}
	if len(flagsEcho) > 0 {
		resolvedFrom["flags"] = flagsEcho
	}

	echo := effectiveEcho{
		ResolvedFrom: resolvedFrom,
		Overrides:    sortedCopy(r.Overrides),
		Effective:    r.Plan,
	}
	b, err := yaml.Marshal(echo)
	if err != nil {
		return err
	}
	if err := os.MkdirAll(filepath.Dir(path), 0o755); err != nil {
		return err
	}
	return os.WriteFile(path, b, 0o644)
}

func sortedCopy(in []string) []string {
	out := append([]string(nil), in...)
	sort.Strings(out)
	return out
}
