// Package config loads a run plan, merges the four precedence layers into one
// effective config, applies profiles, and lowers the plan into the runner cells
// the executor consumes. A run is fully described by a plan plus a lockfile, so
// the plan is the source of truth for the measurement matrix and the lockfile
// pins everything that would change the numbers if it drifted. See bench spec
// doc 09.
package config

import (
	"bytes"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"strings"
	"time"

	"gopkg.in/yaml.v3"
)

// Plan is a run plan with the six top-level blocks from doc 09 section 3: meta,
// engines, datasets, workloads, defaults, and output. The total measurement
// matrix is the cross product of each engine (expanded over its build grid) on
// each dataset under each workload, swept over its effort grid.
type Plan struct {
	Meta      Meta       `yaml:"meta" json:"meta"`
	Engines   []Engine   `yaml:"engines" json:"engines"`
	Datasets  []Dataset  `yaml:"datasets" json:"datasets"`
	Workloads []Workload `yaml:"workloads" json:"workloads"`
	Defaults  Defaults   `yaml:"defaults" json:"defaults"`
	Output    Output     `yaml:"output" json:"output"`
}

// Meta is the run name and free-form description, surfaced in the report header.
type Meta struct {
	Name        string   `yaml:"name" json:"name"`
	Description string   `yaml:"description,omitempty" json:"description,omitempty"`
	Tags        []string `yaml:"tags,omitempty" json:"tags,omitempty"`
}

// Engine mounts one engine on the matrix. Defaults runs the engine's own
// out-of-the-box config; Tuned is the build grid and effort grid the plan author
// chose. Both are reported (doc 09 section 3.2). Options are per-engine adapter
// knobs, opaque to the core and validated by the adapter. Method is the generic
// index method name; an empty method lets the adapter pick its primary one.
type Engine struct {
	ID       string         `yaml:"id" json:"id"`
	Method   string         `yaml:"method,omitempty" json:"method,omitempty"`
	Defaults bool           `yaml:"defaults,omitempty" json:"defaults,omitempty"`
	Tuned    Grid           `yaml:"tuned,omitempty" json:"tuned,omitempty"`
	Options  map[string]any `yaml:"options,omitempty" json:"options,omitempty"`
}

// Grid is an engine's two grids. Build varies the parameters that change the
// index on disk, so each point costs a rebuild (HNSW M and ef_construction, IVF
// nlist). Effort varies the one query-time knob that trades recall for speed
// without rebuilding (HNSW ef_search, IVF nprobe). Sweeping the effort grid over
// one built index draws the recall-vs-QPS Pareto curve. See doc 09 section 3.1.
type Grid struct {
	Build  map[string][]int `yaml:"build,omitempty" json:"build,omitempty"`
	Effort map[string][]int `yaml:"effort,omitempty" json:"effort,omitempty"`
}

// Dataset selects a dataset for the run. ID resolves against the catalog in
// doc 04. As an extension for local and smoke runs, a dataset may instead carry
// an inline synthetic or file spec (Kind plus its params), which lowers straight
// into a materializable set without a catalog lookup.
type Dataset struct {
	ID string `yaml:"id" json:"id"`

	// Inline spec, used when ID does not resolve against the catalog. Kind is one
	// of synthetic, fvecs, fbin, or hdf5.
	Kind      string `yaml:"kind,omitempty" json:"kind,omitempty"`
	Metric    string `yaml:"metric,omitempty" json:"metric,omitempty"`
	Dim       int    `yaml:"dim,omitempty" json:"dim,omitempty"`
	Count     int    `yaml:"count,omitempty" json:"count,omitempty"`
	Queries   int    `yaml:"queries,omitempty" json:"queries,omitempty"`
	Clusters  int    `yaml:"clusters,omitempty" json:"clusters,omitempty"`
	Seed      int64  `yaml:"seed,omitempty" json:"seed,omitempty"`
	BaseFile  string `yaml:"base_file,omitempty" json:"base_file,omitempty"`
	QueryFile string `yaml:"query_file,omitempty" json:"query_file,omitempty"`
	BaseLimit int    `yaml:"base_limit,omitempty" json:"base_limit,omitempty"`
}

// Workload is one workload and its params. Clients accepts a scalar or a list so
// a concurrent workload can sweep client counts. Selectivity is the filter pass
// fraction sweep for a filtered workload. Measure names the metrics to report.
// The params are defined in doc 05.
type Workload struct {
	ID          string    `yaml:"id" json:"id"`
	K           int       `yaml:"k,omitempty" json:"k,omitempty"`
	Clients     IntList   `yaml:"clients,omitempty" json:"clients,omitempty"`
	Selectivity []float64 `yaml:"selectivity,omitempty" json:"selectivity,omitempty"`
	Measure     []string  `yaml:"measure,omitempty" json:"measure,omitempty"`
}

// Defaults are the run-wide knobs. Workloads that set their own k win over the
// fallback k here. MemoryRegime is in-memory, mmap, or constrained.
type Defaults struct {
	MemoryRegime string   `yaml:"memory_regime,omitempty" json:"memory_regime,omitempty"`
	Repetitions  int      `yaml:"repetitions,omitempty" json:"repetitions,omitempty"`
	Seed         int64    `yaml:"seed,omitempty" json:"seed,omitempty"`
	Warmup       Duration `yaml:"warmup,omitempty" json:"warmup,omitempty"`
	Duration     Duration `yaml:"duration,omitempty" json:"duration,omitempty"`
	K            int      `yaml:"k,omitempty" json:"k,omitempty"`
}

// Output says where and how results are written. Stream writes each cell the
// moment it finishes; it defaults to true when the field is absent.
type Output struct {
	Dir     string   `yaml:"dir,omitempty" json:"dir,omitempty"`
	Formats []string `yaml:"formats,omitempty" json:"formats,omitempty"`
	Stream  *bool    `yaml:"stream,omitempty" json:"stream,omitempty"`
}

// Streaming reports whether each cell is written as it finishes. Absent means
// true, the honest default for a long matrix that may be interrupted.
func (o Output) Streaming() bool {
	return o.Stream == nil || *o.Stream
}

// IntList is a workload field that accepts either a single integer or a list of
// integers, so `clients: 8` and `clients: [1, 8, 32]` both parse.
type IntList []int

// UnmarshalYAML accepts a scalar int or a sequence of ints.
func (l *IntList) UnmarshalYAML(value *yaml.Node) error {
	if value.Kind == yaml.ScalarNode {
		var n int
		if err := value.Decode(&n); err != nil {
			return err
		}
		*l = IntList{n}
		return nil
	}
	var ns []int
	if err := value.Decode(&ns); err != nil {
		return err
	}
	*l = ns
	return nil
}

// UnmarshalJSON accepts a scalar int or a JSON array of ints.
func (l *IntList) UnmarshalJSON(b []byte) error {
	b = bytes.TrimSpace(b)
	if len(b) > 0 && b[0] == '[' {
		var ns []int
		if err := json.Unmarshal(b, &ns); err != nil {
			return err
		}
		*l = ns
		return nil
	}
	var n int
	if err := json.Unmarshal(b, &n); err != nil {
		return err
	}
	*l = IntList{n}
	return nil
}

// Duration is a plan duration written as a Go duration string such as "10s" or
// "60s". It marshals back to that string form.
type Duration time.Duration

// UnmarshalYAML parses a duration string or a bare number of seconds.
func (d *Duration) UnmarshalYAML(value *yaml.Node) error {
	var s string
	if err := value.Decode(&s); err != nil {
		return err
	}
	return d.parse(s)
}

// UnmarshalJSON parses a duration string.
func (d *Duration) UnmarshalJSON(b []byte) error {
	var s string
	if err := json.Unmarshal(b, &s); err != nil {
		return err
	}
	return d.parse(s)
}

func (d *Duration) parse(s string) error {
	s = strings.TrimSpace(s)
	if s == "" {
		*d = 0
		return nil
	}
	v, err := time.ParseDuration(s)
	if err != nil {
		return fmt.Errorf("bad duration %q: %w", s, err)
	}
	*d = Duration(v)
	return nil
}

// MarshalYAML writes the duration back as its string form.
func (d Duration) MarshalYAML() (any, error) { return time.Duration(d).String(), nil }

// MarshalJSON writes the duration back as its string form.
func (d Duration) MarshalJSON() ([]byte, error) {
	return json.Marshal(time.Duration(d).String())
}

// D returns the duration as a time.Duration.
func (d Duration) D() time.Duration { return time.Duration(d) }

// Load reads a plan from path, sniffing YAML or JSON from the first non-space
// byte, and applies the built-in defaults for any unset field. It does not
// validate the matrix against the registries; call Validate for that.
func Load(path string) (*Plan, error) {
	b, err := readFile(path)
	if err != nil {
		return nil, err
	}
	return Parse(b)
}

// Parse decodes plan bytes, sniffing JSON (leading brace or bracket) from YAML.
func Parse(b []byte) (*Plan, error) {
	var p Plan
	if sniffJSON(b) {
		if err := json.Unmarshal(b, &p); err != nil {
			return nil, fmt.Errorf("parse plan json: %w", err)
		}
	} else {
		if err := yaml.Unmarshal(b, &p); err != nil {
			return nil, fmt.Errorf("parse plan yaml: %w", err)
		}
	}
	p.applyBuiltins()
	return &p, nil
}

// applyBuiltins fills the compiled-in defaults for any unset run-wide knob, so a
// minimal plan does not have to spell out every field (doc 09 section 4.1).
func (p *Plan) applyBuiltins() {
	if p.Defaults.MemoryRegime == "" {
		p.Defaults.MemoryRegime = "in-memory"
	}
	if p.Defaults.Repetitions == 0 {
		p.Defaults.Repetitions = 1
	}
	if p.Defaults.Seed == 0 {
		p.Defaults.Seed = 42
	}
	if p.Defaults.K == 0 {
		p.Defaults.K = 10
	}
	if p.Output.Dir == "" {
		p.Output.Dir = "results"
	}
	if len(p.Output.Formats) == 0 {
		p.Output.Formats = []string{"jsonl"}
	}
}

// SHA256 returns the hex sha256 of the plan's canonical YAML serialization, the
// plan_sha256 the lockfile and the effective config record.
func (p *Plan) SHA256() (string, error) {
	b, err := yaml.Marshal(p)
	if err != nil {
		return "", err
	}
	sum := sha256.Sum256(b)
	return hex.EncodeToString(sum[:]), nil
}

// sniffJSON reports whether the bytes look like JSON, by the first non-space
// byte being a brace or a bracket.
func sniffJSON(b []byte) bool {
	for _, c := range b {
		switch c {
		case ' ', '\t', '\r', '\n':
			continue
		case '{', '[':
			return true
		default:
			return false
		}
	}
	return false
}
