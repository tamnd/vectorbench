// Package config loads a run plan and expands it into runner cells. A plan names
// the datasets, the engines with their build and effort grids, the workload
// params, and the profiles, so a run is fully described by a file plus the pinned
// versions. The CLI flags are thin overrides. See bench spec doc 09.
package config

import (
	"fmt"
	"os"

	"github.com/tamnd/vectorbench/runner"
	"github.com/tamnd/vectorbench/spi"
	"gopkg.in/yaml.v3"
)

// Plan is a run plan as parsed from YAML.
type Plan struct {
	Name     string        `yaml:"name"`
	K        int           `yaml:"k"`
	Warmup   int           `yaml:"warmup"`
	Conc     int           `yaml:"concurrency"`
	Profiles []string      `yaml:"profiles"`
	Datasets []DatasetSpec `yaml:"datasets"`
	Engines  []EngineSpec  `yaml:"engines"`
}

// DatasetSpec selects a dataset for the run. A synthetic dataset is generated
// in-process; a fvecs/fbin dataset is read from a local path.
type DatasetSpec struct {
	Name      string `yaml:"name"`
	Kind      string `yaml:"kind"`   // "synthetic", "fvecs", "fbin", "hdf5"
	Metric    string `yaml:"metric"` // "l2", "cosine", "angular", "ip"
	Dim       int    `yaml:"dim"`
	Count     int    `yaml:"count"`
	Queries   int    `yaml:"queries"`
	Clusters  int    `yaml:"clusters"`
	Seed      int64  `yaml:"seed"`
	BaseFile  string `yaml:"base_file"`
	QueryFile string `yaml:"query_file"`
	BaseLimit int    `yaml:"base_limit"`
}

// EngineSpec mounts one engine with its method, build params, and effort grid.
// The effort grid is a list of native knob maps, one per swept level.
type EngineSpec struct {
	Name     string      `yaml:"name"`
	Method   string      `yaml:"method"`
	Defaults ProfileSpec `yaml:"defaults"`
	Tuned    ProfileSpec `yaml:"tuned"`
}

// ProfileSpec holds the build params and effort grid for one tuning profile.
type ProfileSpec struct {
	Build  map[string]int   `yaml:"build"`
	Effort []map[string]int `yaml:"effort"`
}

// Load reads and validates a plan file.
func Load(path string) (*Plan, error) {
	b, err := os.ReadFile(path)
	if err != nil {
		return nil, err
	}
	var p Plan
	if err := yaml.Unmarshal(b, &p); err != nil {
		return nil, err
	}
	if p.K == 0 {
		p.K = 10
	}
	if p.Conc == 0 {
		p.Conc = 1
	}
	if len(p.Profiles) == 0 {
		p.Profiles = []string{"defaults"}
	}
	if len(p.Datasets) == 0 {
		return nil, fmt.Errorf("plan %q has no datasets", path)
	}
	if len(p.Engines) == 0 {
		return nil, fmt.Errorf("plan %q has no engines", path)
	}
	return &p, nil
}

// Cells expands an engine spec under one profile into a runner cell.
func (e EngineSpec) Cell(profile string, k, warmup, conc int) (runner.Cell, error) {
	ps := e.Defaults
	if profile == "tuned" {
		ps = e.Tuned
	}
	if len(ps.Effort) == 0 {
		// Fall back to defaults effort if a tuned grid is not given.
		ps.Effort = e.Defaults.Effort
		if ps.Build == nil {
			ps.Build = e.Defaults.Build
		}
	}
	grid := make([]spi.Params, len(ps.Effort))
	for i, m := range ps.Effort {
		grid[i] = paramsFromInts(m)
	}
	return runner.Cell{
		Profile:     spi.Profile(profile),
		Method:      spi.Method(e.Method),
		BuildParams: paramsFromInts(ps.Build),
		EffortGrid:  grid,
		K:           k,
		Warmup:      warmup,
		Concurrency: conc,
	}, nil
}

// paramsFromInts lifts the int-valued YAML knob maps into the SPI's typed bag.
// The plan grammar only carries integer knobs today; string rules like FAISS
// nlist "4*sqrt(N)" arrive through a different path when they land.
func paramsFromInts(m map[string]int) spi.Params {
	out := make(spi.Params, len(m))
	for k, v := range m {
		out[k] = v
	}
	return out
}
