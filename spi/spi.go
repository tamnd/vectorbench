// Package spi defines the contract every vectorbench engine adapter implements.
// It has zero engine dependencies: standard library only, no cgo, no clients.
// The harness drives vec, hnswlib, a brute-force oracle, and every networked
// store through this one contract. An adapter exposes build and search and
// nothing else; it never lets the harness reach inside the engine, and the
// harness never reaches inside the adapter. That one-way mirror is what makes
// "vec gets no home-field advantage" a property of the type system rather than a
// promise in a README. See bench spec doc 03.
package spi

import (
	"context"
	"fmt"
	"io"
)

// ID is a vector identifier as the dataset assigns it. Datasets number their
// base vectors 0..N-1, so a uint32 covers up to ~4.29 billion vectors, past the
// largest standard set (BigANN-1B). It is the unit the harness scores: recall is
// computed by intersecting returned IDs with ground-truth IDs. The alias (not a
// defined type) lets result slices cross cgo and protobuf layers without a
// per-element conversion.
type ID = uint32

// Metric is the distance an index is built and queried under. The harness picks
// it from the dataset registry; an adapter must reject a Build it cannot honor
// rather than silently substituting a different metric, because a cosine index
// answering an L2 ground truth posts garbage recall.
type Metric uint8

const (
	MetricL2           Metric = iota // squared or plain Euclidean; the dataset says which
	MetricInnerProduct               // maximum inner product (MIPS)
	MetricCosine                     // cosine; many engines emulate via normalized IP
)

func (m Metric) String() string {
	switch m {
	case MetricInnerProduct:
		return "ip"
	case MetricCosine:
		return "cosine"
	default:
		return "l2"
	}
}

// ParseMetric maps a dataset/plan metric name onto the enum. Angular is the
// ann-benchmarks name for cosine.
func ParseMetric(s string) (Metric, error) {
	switch s {
	case "l2", "euclidean":
		return MetricL2, nil
	case "ip", "inner", "dot":
		return MetricInnerProduct, nil
	case "cosine", "angular":
		return MetricCosine, nil
	}
	return MetricL2, fmt.Errorf("spi: unknown metric %q", s)
}

// Method names the index family, not a specific engine's spelling. The adapter
// translates: Method "hnsw" becomes faiss.IndexHNSWFlat for FAISS, a CREATE
// INDEX ... USING hnsw for pgvector, a HNSW config for Qdrant. An engine that
// does not implement the requested method declines the Build.
type Method string

const (
	MethodFlat    Method = "flat"    // exact brute force; the recall-1.0 baseline
	MethodHNSW    Method = "hnsw"    // graph
	MethodIVFFlat Method = "ivfflat" // inverted file, uncompressed residuals
	MethodIVFPQ   Method = "ivfpq"   // inverted file with product quantization
	MethodDiskANN Method = "diskann" // Vamana on disk
	MethodScaNN   Method = "scann"   // anisotropic quantization + partitioning
)

// MemoryRegime tells the adapter which of the two configurations from the
// fairness charter it is being built for (doc 07). InMemory means the whole
// index is expected resident; LargerThanRAM means the adapter should pick a
// disk-backed layout and may be slower per query in exchange for fitting.
type MemoryRegime uint8

const (
	RegimeInMemory MemoryRegime = iota
	RegimeLargerThanRAM
)

// Params is a small typed bag for build and effort parameters by engine-neutral
// name. Values arrive as int, int64, float64, or string depending on the source
// (a YAML plan, a JSON result, an adapter literal), so the accessors convert
// without panicking: a bad run plan is a clean error, not a crash.
type Params map[string]any

// Int returns the value for key as an int, and whether the key was present and
// convertible. JSON numbers decode as float64, so that case is handled.
func (p Params) Int(key string) (int, bool) {
	v, ok := p[key]
	if !ok {
		return 0, false
	}
	switch n := v.(type) {
	case int:
		return n, true
	case int64:
		return int(n), true
	case float64:
		return int(n), true
	default:
		return 0, false
	}
}

// Float returns the value for key as a float64, and whether it was present and
// convertible.
func (p Params) Float(key string) (float64, bool) {
	v, ok := p[key]
	if !ok {
		return 0, false
	}
	switch n := v.(type) {
	case float64:
		return n, true
	case int:
		return float64(n), true
	case int64:
		return float64(n), true
	default:
		return 0, false
	}
}

// Str returns the value for key as a string, and whether it was present and a
// string. A few build knobs are rules rather than numbers (FAISS nlist as
// "4*sqrt(N)"), and those ride through as strings the harness resolves.
func (p Params) Str(key string) (string, bool) {
	v, ok := p[key]
	if !ok {
		return "", false
	}
	s, ok := v.(string)
	return s, ok
}

// IntOr is Int with a fallback, for the common build-param case where an absent
// knob means the engine's documented default.
func (p Params) IntOr(key string, def int) int {
	if v, ok := p.Int(key); ok {
		return v
	}
	return def
}

// FloatOr is Float with a fallback.
func (p Params) FloatOr(key string, def float64) float64 {
	if v, ok := p.Float(key); ok {
		return v
	}
	return def
}

// Keys lists the parameter names, so an adapter can reject a key it does not
// understand instead of silently ignoring a plan typo.
func (p Params) Keys() []string {
	out := make([]string, 0, len(p))
	for k := range p {
		out = append(out, k)
	}
	return out
}

// VectorSource streams base vectors in batches. It is rewindable. A batch is a
// flat row-major float32 slice plus the IDs for those rows, so an adapter can
// hand the flat slice straight to a C function or a protobuf builder without a
// per-vector allocation. An adapter that needs every vector at once (FAISS
// train+add) drains it; one that streams (vec inserts, Qdrant upserts) consumes
// it incrementally and may Reset and re-read.
type VectorSource interface {
	// Next fills the next batch into vecs (which has capacity for at least one
	// row of dim floats) and writes the row IDs into ids. It returns the number
	// of rows written and io.EOF when the source is exhausted. The adapter sizes
	// the batch by the capacity of the slices it passes in.
	Next(vecs []float32, ids []ID) (n int, err error)

	// Reset rewinds to the first vector so the source can be read again (IVF
	// train-then-add, or a rebuild).
	Reset() error

	// Len is the total number of vectors, known from the dataset header.
	Len() int

	// Dim is the width of each vector.
	Dim() int
}

// BuildSpec describes one index to build. It is self-contained: an adapter needs
// nothing outside it (and its own pinned config) to build. The harness fills it
// from the dataset registry and the run plan, so a serialized BuildSpec (minus
// the live VectorSource) records exactly how an index was built.
type BuildSpec struct {
	// Vectors is the base set to index, as a rewindable stream.
	Vectors VectorSource

	// Dim is the vector dimensionality, provided up front so an adapter can
	// preallocate and reject a Build whose dim it cannot handle before reading
	// any data.
	Dim int

	// Metric is the distance to build and later query under.
	Metric Metric

	// Method is the index family requested.
	Method Method

	// BuildParams are the method-specific construction knobs, already resolved to
	// concrete values. An adapter must error on a key it does not understand
	// rather than ignoring it, so a typo in a run plan cannot silently fall back
	// to defaults.
	BuildParams Params

	// Regime selects the in-memory or larger-than-RAM configuration.
	Regime MemoryRegime

	// Threads is the build-time thread budget the fairness policy grants. The
	// adapter respects it so build time is comparable across engines on the same
	// box (doc 07).
	Threads int

	// WorkDir is a per-build scratch directory the adapter may use for on-disk
	// index files. The harness creates it and cleans it up after Close. Network
	// and container adapters that hold state server-side ignore it.
	WorkDir string

	// Seed is the run's master seed, passed through so an adapter whose build is
	// randomized can be made deterministic (doc 07).
	Seed int64
}

// EffortKnob is one point on an engine's search-effort axis. The harness sweeps
// it monotonically to trace the recall-vs-QPS curve, but it does not know or
// care whether the adapter reads it as ef_search, nprobe, search_L, or
// num_candidates. The values come from the adapter's own EffortGrid, so the
// harness sweeps numbers the adapter chose and the adapter applies numbers it
// understands; neither side translates the other side's vocabulary.
type EffortKnob struct {
	// Level is the harness's ordinal for this point, 0-based and strictly
	// increasing in effort. The harness plots against it and asserts monotonicity
	// (conformance); the adapter does not interpret it.
	Level int

	// Params are the engine-native effort values for this level.
	Params Params
}

// Engine is the factory for a single engine in a single deployment shape:
// "FAISS in-process via cgo", "Qdrant over gRPC", "vec in-process". It builds
// indexes and answers, up front, what it can and cannot do. Exactly one Engine
// is registered per adapter.
type Engine interface {
	// Name is the stable adapter identifier, e.g. "faiss", "qdrant", "vec". It
	// matches the registry key and the name printed by `vectorbench list
	// adapters`. It never encodes a version.
	Name() string

	// Capabilities is a static, cheap description of what this engine can do. The
	// harness reads it once, before any run, to decide which workloads to
	// schedule and which to skip-with-reason. It must not depend on a built
	// index.
	Capabilities() Capabilities

	// Build constructs an index per spec and returns a handle. It blocks; build
	// time is measured by the harness around it. On failure it returns a non-nil
	// error and a nil Index, and the harness records the failure against this
	// cell rather than crashing the whole run.
	Build(ctx context.Context, spec BuildSpec) (Index, error)
}

// Index is a built, queryable index. The harness obtains one from Build and uses
// it for an entire effort sweep before calling Close. Unless Capabilities says
// otherwise, Search and BatchSearch must be safe for concurrent use by multiple
// goroutines, because the throughput workloads drive it from a pool.
type Index interface {
	// Search returns the k nearest IDs to q, ranked best-first, computed at the
	// given effort. len(q) must equal the build dim. The returned slice has
	// length min(k, vectors); fewer is allowed only when the index genuinely
	// holds fewer than k vectors, never as a silent recall shortcut. The harness
	// times this call. Effort applies for this call only, so one Index serves the
	// whole effort grid without rebuilding.
	Search(ctx context.Context, q []float32, k int, effort EffortKnob) ([]ID, error)

	// BatchSearch answers many queries in one call, one ID slice per query in the
	// same order. For an in-process engine it is a loop over Search and gains
	// nothing; it exists so network and subprocess adapters can amortize per-call
	// overhead. The harness chooses the batch size and the timing boundary; an
	// adapter must not internally reorder or deduplicate queries.
	BatchSearch(ctx context.Context, queries [][]float32, k int, effort EffortKnob) ([][]ID, error)

	// Size reports the current vector count and the index's memory footprint in
	// bytes as the engine best knows it. Returning (n, 0) is allowed when the
	// engine cannot self-report bytes; the harness then relies on its external
	// RSS measurement and notes the absence.
	Size() (vectors int, bytes int64)

	// Close releases the index and any resources behind it. After Close the Index
	// must not be used. Close is idempotent.
	Close() error
}

// Profile is the tuning profile an index is built under. The fairness policy
// requires both to ship in results. Defined fully in doc 07/09; kept here so the
// runner and config can carry it through the SPI without a separate import.
type Profile string

const (
	Defaults Profile = "defaults"
	Tuned    Profile = "tuned"
)

// Drain reads an entire VectorSource into one flat row-major buffer and the
// parallel ID slice, for adapters (FAISS train+add, the oracle) that need every
// vector resident at once. It rewinds the source first so a drained source can
// be drained again.
func Drain(src VectorSource) (data []float32, ids []ID, err error) {
	if err := src.Reset(); err != nil {
		return nil, nil, err
	}
	dim := src.Dim()
	n := src.Len()
	data = make([]float32, n*dim)
	ids = make([]ID, n)
	const batchRows = 8192
	buf := make([]float32, batchRows*dim)
	idbuf := make([]ID, batchRows)
	off := 0
	for {
		m, rerr := src.Next(buf, idbuf)
		if m > 0 {
			copy(data[off*dim:], buf[:m*dim])
			copy(ids[off:], idbuf[:m])
			off += m
		}
		if rerr == io.EOF {
			break
		}
		if rerr != nil {
			return nil, nil, rerr
		}
	}
	return data[:off*dim], ids[:off], nil
}

// SliceSource is a VectorSource backed by a flat row-major float32 slice. It is
// the in-memory source the dataset package hands to adapters. IDs are row
// positions, the same space the ground truth uses.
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

func (s *SliceSource) Reset() error {
	s.cur = 0
	return nil
}

// Next copies up to as many rows as fit in vecs/ids out of the backing slice.
func (s *SliceSource) Next(vecs []float32, ids []ID) (int, error) {
	total := s.Len()
	if s.cur >= total {
		return 0, io.EOF
	}
	rows := len(vecs) / s.dim
	if len(ids) < rows {
		rows = len(ids)
	}
	if rem := total - s.cur; rows > rem {
		rows = rem
	}
	copy(vecs[:rows*s.dim], s.data[s.cur*s.dim:(s.cur+rows)*s.dim])
	for j := 0; j < rows; j++ {
		ids[j] = ID(s.cur + j)
	}
	s.cur += rows
	return rows, nil
}
