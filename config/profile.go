package config

import (
	"fmt"
	"sort"

	"github.com/tamnd/vectorbench/dataset"
	"gopkg.in/yaml.v3"
)

// Profile is a named bundle of plan and flag settings applied with --profile
// before the plan loads. A profile is a lens over a plan, not a separate plan: a
// quick run of a plan exercises the same engines and workloads as the full run,
// just cheaply. See doc 09 section 5.
type Profile struct {
	Name    string
	Purpose string

	// apply clamps a plan in place. The clamping keys (quick forcing 1 repetition,
	// say) sit above the plan, which is the one place a non-flag layer outranks the
	// plan, documented here so there is no surprise.
	apply func(*Plan)

	// fragment is the dumpable YAML view of what the profile forces, shown by
	// `profile show`.
	fragment map[string]any
}

// profiles is the shipped profile registry from doc 09 section 5.1.
var profiles = map[string]Profile{
	"quick": {
		Name:    "quick",
		Purpose: "Smoke test. Runs in a minute or two. Used by CI preflight.",
		apply:   applyQuick,
		fragment: map[string]any{
			"defaults": map[string]any{"repetitions": 1, "duration": "5s"},
			"effort":   "downsampled to endpoints plus the middle",
			"datasets": "restricted to the smallest the plan mentions",
		},
	},
	"full": {
		Name:    "full",
		Purpose: "The standard matrix. The headline numbers.",
		apply:   func(p *Plan) {},
		fragment: map[string]any{
			"defaults": map[string]any{"repetitions": 3},
			"note":     "the complete cross product the plan declares, full effort grids",
		},
	},
	"ann-benchmarks": {
		Name:    "ann-benchmarks",
		Purpose: "Comparable to ann-benchmarks runs: single-client, k=10, recall-vs-QPS.",
		apply:   applyAnnBenchmarks,
		fragment: map[string]any{
			"workloads": map[string]any{"clients": 1, "k": 10},
			"note":      "single-client querying, k=10, the ann-benchmarks dataset set",
		},
	},
	"big-ann-tracks": {
		Name:    "big-ann-tracks",
		Purpose: "Billion-scale tracks: mmap regime, large k, sharded ground truth.",
		apply:   applyBigANN,
		fragment: map[string]any{
			"defaults": map[string]any{"memory_regime": "mmap", "k": 10},
			"note":     "BigANN / Turing / Text-to-Image, mmap regime, relaxed wall-clock warnings",
		},
	},
}

// ApplyProfile applies a named profile's clamp to a plan in place. An unknown
// name is an error the CLI maps to exit 1.
func ApplyProfile(name string, p *Plan) error {
	prof, ok := profiles[name]
	if !ok {
		return fmt.Errorf("unknown profile %q (run `vectorbench list profiles`)", name)
	}
	prof.apply(p)
	return nil
}

// ListProfiles returns the shipped profiles sorted by name, for `list profiles`.
func ListProfiles() []Profile {
	out := make([]Profile, 0, len(profiles))
	for _, p := range profiles {
		out = append(out, p)
	}
	sort.Slice(out, func(i, j int) bool { return out[i].Name < out[j].Name })
	return out
}

// ShowProfile dumps a profile as YAML so it can be read and forked into a plan.
// An unknown name is an error.
func ShowProfile(name string) (string, error) {
	prof, ok := profiles[name]
	if !ok {
		return "", fmt.Errorf("unknown profile %q", name)
	}
	doc := map[string]any{
		"profile": prof.Name,
		"purpose": prof.Purpose,
		"forces":  prof.fragment,
	}
	b, err := yaml.Marshal(doc)
	if err != nil {
		return "", err
	}
	return string(b), nil
}

// applyQuick clamps the matrix for a smoke run: one repetition, a short measured
// window, the effort grid downsampled to its endpoints plus the middle, and only
// the smallest dataset the plan mentions.
func applyQuick(p *Plan) {
	p.Defaults.Repetitions = 1
	p.Defaults.Duration = Duration(5e9) // 5s
	for i := range p.Engines {
		p.Engines[i].Tuned.Effort = downsampleEffort(p.Engines[i].Tuned.Effort)
	}
	if len(p.Datasets) > 1 {
		p.Datasets = []Dataset{smallestDataset(p.Datasets)}
	}
}

// applyAnnBenchmarks pins single-client querying and k=10 across the workloads,
// the shape that is comparable to the ann-benchmarks project.
func applyAnnBenchmarks(p *Plan) {
	for i := range p.Workloads {
		p.Workloads[i].Clients = IntList{1}
		p.Workloads[i].K = 10
	}
	p.Defaults.K = 10
}

// applyBigANN switches to the mmap regime for billion-scale tracks. Ground-truth
// sharding and dataset selection are driven by the plan and the catalog, so the
// clamp here is the regime and the k floor.
func applyBigANN(p *Plan) {
	p.Defaults.MemoryRegime = "mmap"
	if p.Defaults.K < 10 {
		p.Defaults.K = 10
	}
}

// downsampleEffort keeps the first, middle, and last value of each effort knob,
// so a quick run draws a coarse curve without sweeping every point.
func downsampleEffort(effort map[string][]int) map[string][]int {
	if len(effort) == 0 {
		return effort
	}
	out := make(map[string][]int, len(effort))
	for k, vals := range effort {
		out[k] = downsampleInts(vals)
	}
	return out
}

func downsampleInts(vals []int) []int {
	switch len(vals) {
	case 0, 1, 2:
		return vals
	default:
		return []int{vals[0], vals[len(vals)/2], vals[len(vals)-1]}
	}
}

// smallestDataset returns the dataset with the fewest base vectors. An inline
// synthetic spec carries its own count; a catalog id resolves to its base count.
func smallestDataset(datasets []Dataset) Dataset {
	best := datasets[0]
	bestN := datasetSize(best)
	for _, d := range datasets[1:] {
		if n := datasetSize(d); n < bestN {
			best, bestN = d, n
		}
	}
	return best
}

func datasetSize(d Dataset) int64 {
	if d.Count > 0 {
		return int64(d.Count)
	}
	if entry, ok := dataset.Lookup(d.ID); ok {
		return entry.BaseCount
	}
	return 1 << 62
}
