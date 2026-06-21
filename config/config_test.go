package config

import (
	"testing"
)

const samplePlan = `
meta:
  name: sample
engines:
  - id: oracle
    defaults: true
  - id: vec
    method: hnsw
    defaults: true
    tuned:
      build:
        m: [16, 32]
        ef_construction: [200]
      effort:
        ef_search: [16, 64, 128]
datasets:
  - id: tiny
    kind: synthetic
    metric: l2
    dim: 32
    count: 2000
    queries: 100
    clusters: 8
    seed: 7
workloads:
  - id: static
    k: 10
    clients: 1
defaults:
  repetitions: 1
  seed: 42
  duration: 2s
  k: 10
output:
  dir: results
  formats: [jsonl]
`

func parseSample(t *testing.T) *Plan {
	t.Helper()
	p, err := Parse([]byte(samplePlan))
	if err != nil {
		t.Fatalf("parse: %v", err)
	}
	return p
}

func TestParseGrammar(t *testing.T) {
	p := parseSample(t)
	if p.Meta.Name != "sample" {
		t.Errorf("meta.name = %q, want sample", p.Meta.Name)
	}
	if len(p.Engines) != 2 {
		t.Fatalf("engines = %d, want 2", len(p.Engines))
	}
	vec := p.Engines[1]
	if vec.ID != "vec" || vec.Method != "hnsw" {
		t.Errorf("engine[1] = %+v, want vec/hnsw", vec)
	}
	if got := vec.Tuned.Build["m"]; len(got) != 2 || got[0] != 16 || got[1] != 32 {
		t.Errorf("build m = %v, want [16 32]", got)
	}
	if got := vec.Tuned.Effort["ef_search"]; len(got) != 3 {
		t.Errorf("effort ef_search = %v, want 3 points", got)
	}
	if p.Defaults.Duration.D().Seconds() != 2 {
		t.Errorf("duration = %v, want 2s", p.Defaults.Duration.D())
	}
}

func TestLowerMatrix(t *testing.T) {
	p := parseSample(t)
	tasks, err := p.Lower(nil)
	if err != nil {
		t.Fatalf("lower: %v", err)
	}
	// oracle: 1 defaults task (no tuned grid).
	// vec: 1 defaults task + build grid (m in {16,32} x efc in {200}) = 2 tuned tasks.
	// Total = 1 + 1 + 2 = 4.
	if len(tasks) != 4 {
		t.Fatalf("tasks = %d, want 4: %v", len(tasks), taskPaths(tasks))
	}
	paths := taskPaths(tasks)
	want := map[string]bool{
		"oracle/tiny/static/defaults": false,
		"vec/tiny/static/defaults":    false,
		"vec/tiny/static/efc200-m16":  false,
		"vec/tiny/static/efc200-m32":  false,
	}
	for _, p := range paths {
		if _, ok := want[p]; !ok {
			t.Errorf("unexpected task path %q", p)
			continue
		}
		want[p] = true
	}
	for path, seen := range want {
		if !seen {
			t.Errorf("missing task path %q", path)
		}
	}
}

func TestLowerNoDuplicateDefaults(t *testing.T) {
	// An engine with defaults:true and no tuned grid must emit exactly one task,
	// not a defaults task plus an empty-build tuned task that collides with it.
	p := parseSample(t)
	tasks, err := p.Lower(&LowerOptions{Engines: []string{"oracle"}})
	if err != nil {
		t.Fatalf("lower: %v", err)
	}
	if len(tasks) != 1 {
		t.Fatalf("oracle tasks = %d, want 1: %v", len(tasks), taskPaths(tasks))
	}
}

func TestLowerOnlyTuned(t *testing.T) {
	p := parseSample(t)
	tasks, err := p.Lower(&LowerOptions{OnlyTuned: true})
	if err != nil {
		t.Fatalf("lower: %v", err)
	}
	// Only vec's two tuned builds; oracle has no tuned grid.
	if len(tasks) != 2 {
		t.Fatalf("only-tuned tasks = %d, want 2: %v", len(tasks), taskPaths(tasks))
	}
	for _, tk := range tasks {
		if tk.Engine != "vec" {
			t.Errorf("only-tuned produced non-vec task %q", tk.Path())
		}
	}
}

func TestResolvePrecedence(t *testing.T) {
	p := parseSample(t)
	seed := int64(99)
	k := 25
	flags := Flags{Seed: &seed, K: &k}
	r, err := Resolve(p, "sample.yaml", Env{}, flags)
	if err != nil {
		t.Fatalf("resolve: %v", err)
	}
	if r.Plan.Defaults.Seed != 99 {
		t.Errorf("seed = %d, want 99 (flag wins)", r.Plan.Defaults.Seed)
	}
	if r.Plan.Defaults.K != 25 {
		t.Errorf("k = %d, want 25 (flag wins)", r.Plan.Defaults.K)
	}
	if len(r.Overrides) == 0 {
		t.Error("expected override diff entries, got none")
	}
}

func TestEnvBelowFlag(t *testing.T) {
	p := parseSample(t)
	envSeed := int64(7)
	flagSeed := int64(11)
	r, err := Resolve(p, "sample.yaml", Env{Seed: &envSeed}, Flags{Seed: &flagSeed})
	if err != nil {
		t.Fatalf("resolve: %v", err)
	}
	if r.Plan.Defaults.Seed != 11 {
		t.Errorf("seed = %d, want 11 (flag beats env)", r.Plan.Defaults.Seed)
	}
}

func TestProfileQuickClamps(t *testing.T) {
	p := parseSample(t)
	if err := ApplyProfile("quick", p); err != nil {
		t.Fatalf("apply quick: %v", err)
	}
	if p.Defaults.Repetitions != 1 {
		t.Errorf("quick repetitions = %d, want 1", p.Defaults.Repetitions)
	}
	if got := p.Engines[1].Tuned.Effort["ef_search"]; len(got) != 3 {
		// 3 points downsample to themselves (endpoints + middle).
		t.Errorf("quick effort = %v, want 3 endpoints", got)
	}
}

func TestProfileUnknown(t *testing.T) {
	p := parseSample(t)
	if err := ApplyProfile("nope", p); err == nil {
		t.Error("expected error for unknown profile")
	}
}

func TestPlanSHAStable(t *testing.T) {
	a := parseSample(t)
	b := parseSample(t)
	sa, err := a.SHA256()
	if err != nil {
		t.Fatalf("sha a: %v", err)
	}
	sb, err := b.SHA256()
	if err != nil {
		t.Fatalf("sha b: %v", err)
	}
	if sa != sb {
		t.Errorf("plan sha not stable: %s vs %s", sa, sb)
	}
}

func taskPaths(tasks []Task) []string {
	out := make([]string, len(tasks))
	for i, t := range tasks {
		out[i] = t.Path()
	}
	return out
}
