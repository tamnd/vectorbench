// Package adapter defines the service provider interface every engine implements
// and the registry the runner looks engines up in. The harness drives vec,
// hnswlib, a brute-force oracle, and every networked store through this one
// contract. An adapter exposes build and search and nothing else; it never lets
// the harness reach inside the engine. See bench spec doc 03.
package adapter

import (
	"context"
	"fmt"
	"sort"
)

// Metric is the distance an index is built and queried under.
type Metric uint8

const (
	L2 Metric = iota
	Cosine
	InnerProduct
)

func (m Metric) String() string {
	switch m {
	case Cosine:
		return "cosine"
	case InnerProduct:
		return "ip"
	default:
		return "l2"
	}
}

// ParseMetric maps a dataset/plan metric name onto the enum. Angular is the
// ann-benchmarks name for cosine.
func ParseMetric(s string) (Metric, error) {
	switch s {
	case "l2", "euclidean":
		return L2, nil
	case "cosine", "angular":
		return Cosine, nil
	case "ip", "inner", "dot":
		return InnerProduct, nil
	}
	return L2, fmt.Errorf("adapter: unknown metric %q", s)
}

// Method is the index family requested at build time.
type Method string

const (
	Flat Method = "flat"
	HNSW Method = "hnsw"
	IVF  Method = "ivfflat"
)

// MemoryRegime selects the in-memory or larger-than-RAM configuration. V0 only
// uses InMemory; the field exists so adapters written now do not change shape
// when V5 lands the larger-than-RAM regime.
type MemoryRegime uint8

const (
	InMemory MemoryRegime = iota
	LargerThanRAM
)

// Params are method-specific knobs by engine-neutral name. An adapter reads the
// keys it declared and errors on a key it does not understand, so a typo in a
// plan cannot silently fall back to defaults. See doc 03 section 5.
type Params map[string]int

// Int returns the value for key, or def when the key is absent.
func (p Params) Int(key string, def int) int {
	if v, ok := p[key]; ok {
		return v
	}
	return def
}

// ID is an engine-returned neighbor identifier. It is the row position of a base
// vector, the same space the ground truth is expressed in, so recall is a plain
// set overlap.
type ID = uint32

// VectorSource is the base set to index, presented as a rewindable stream. An
// adapter that needs every vector at once (FAISS train+add) drains it; one that
// streams (vec inserts, Qdrant upserts) consumes it incrementally and may Reset
// and re-read.
type VectorSource interface {
	// Len is the number of vectors.
	Len() int
	// Dim is the vector width.
	Dim() int
	// At returns the i-th vector. The slice is owned by the source and is valid
	// until the next call; an adapter that retains it must copy.
	At(i int) []float32
	// Reset rewinds an internal cursor for adapters that iterate.
	Reset()
}

// BuildSpec carries everything an adapter needs to construct an index. The
// harness fills it from the resolved plan; the adapter never reaches past it.
type BuildSpec struct {
	Vectors     VectorSource
	Dim         int
	Metric      Metric
	Method      Method
	BuildParams Params
	Regime      MemoryRegime
	Threads     int
	WorkDir     string
	Seed        int64
}

// EffortKnob is one point in the search-effort sweep that draws the recall-vs-QPS
// curve. Level is the harness's ordinal, strictly increasing in effort, used for
// plotting and monotonicity checks. Params are the engine-native values the
// adapter applies (ef_search for HNSW, nprobe for IVF).
type EffortKnob struct {
	Level  int
	Params Params
}

// Capabilities is a cheap static description the harness reads once to decide
// which workloads to schedule against an engine and which to skip with a reason.
// It is a property of the engine, not of any built index.
type Capabilities struct {
	Methods   []Method
	Metrics   []Metric
	Filtering bool
	Streaming bool
	Hybrid    bool
	// Bridge names how the harness reaches the engine. It rides along into every
	// result so a loopback or cgo asterisk is never lost.
	Bridge string
}

// Supports reports whether the engine offers the given index method.
func (c Capabilities) Supports(m Method) bool {
	for _, x := range c.Methods {
		if x == m {
			return true
		}
	}
	return false
}

// Engine is the top of the SPI. It describes itself and builds indexes.
type Engine interface {
	Name() string
	Capabilities() Capabilities
	Build(ctx context.Context, spec BuildSpec) (Index, error)
}

// Index answers nearest-neighbor queries at a swept effort and reports its size.
// The harness times Search and BatchSearch; the effort applies per call so one
// Index serves the whole effort grid without a rebuild.
type Index interface {
	Search(ctx context.Context, q []float32, k int, effort EffortKnob) ([]ID, error)
	BatchSearch(ctx context.Context, queries [][]float32, k int, effort EffortKnob) ([][]ID, error)
	// Size reports vector count and the engine's own byte accounting. Returning
	// (n, 0) is allowed when the engine cannot self-report; the harness then
	// relies on its external RSS measurement and notes the absence.
	Size() (vectors int, bytes int64)
	Close() error
}

// Profile is the tuning profile an engine runs under. Both ship in results.
type Profile string

const (
	Defaults Profile = "defaults"
	Tuned    Profile = "tuned"
)

// Registry maps a stable engine name to a constructor. The runner consults it to
// turn a plan's engine name into an Engine, and fails early when a plan asks for
// an engine the binary was not built with.
var registry = map[string]func() Engine{}

// Register adds an engine constructor under name. Adapter packages call it from
// an init function. A duplicate name panics: two engines under one key is a bug,
// not a runtime condition.
func Register(name string, ctor func() Engine) {
	if _, dup := registry[name]; dup {
		panic("adapter: duplicate engine registration " + name)
	}
	registry[name] = ctor
}

// Lookup constructs the engine registered under name.
func Lookup(name string) (Engine, error) {
	ctor, ok := registry[name]
	if !ok {
		return nil, fmt.Errorf("adapter: engine %q is not registered in this build", name)
	}
	return ctor(), nil
}

// Registered lists the engine names compiled into this binary, sorted.
func Registered() []string {
	names := make([]string, 0, len(registry))
	for n := range registry {
		names = append(names, n)
	}
	sort.Strings(names)
	return names
}

// SliceSource is a VectorSource backed by a flat row-major float32 slice. It is
// the in-memory source the dataset package hands to adapters.
type SliceSource struct {
	data []float32
	dim  int
	cur  int
}

// NewSliceSource wraps a flat row-major slice of n*dim floats.
func NewSliceSource(data []float32, dim int) *SliceSource {
	return &SliceSource{data: data, dim: dim}
}

func (s *SliceSource) Len() int { return len(s.data) / s.dim }
func (s *SliceSource) Dim() int { return s.dim }
func (s *SliceSource) At(i int) []float32 {
	return s.data[i*s.dim : (i+1)*s.dim]
}
func (s *SliceSource) Reset() { s.cur = 0 }
