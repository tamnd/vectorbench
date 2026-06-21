package spi

import "context"

// The base Index answers an unfiltered dense top-k query, the static-ANN
// workload every engine in scope can run. The filtered, hybrid, and streaming
// workloads need more than the base contract, and not every engine can do them.
// Rather than widen Index and force every adapter to stub methods it cannot
// honor, those workloads live behind optional interfaces. An adapter implements
// one only if its engine really supports it; the harness type-asserts at runtime
// and schedules the workload only against adapters that satisfy the interface.

// Filter is an engine-neutral predicate over scalar attributes attached to base
// vectors. The adapter translates it into the engine's filter language: a Qdrant
// Filter, a pgvector WHERE clause, an Elasticsearch bool filter, a vec WHERE.
type Filter struct {
	// Equal matches base vectors whose attribute[key] == value. Multiple entries
	// are ANDed. value is a string or an int64.
	Equal map[string]any
	// Range matches base vectors whose numeric attribute[key] is within [Lo,Hi].
	Range map[string]RangeBound
}

// RangeBound is an inclusive numeric range for a Filter.
type RangeBound struct {
	Lo, Hi float64
}

// FilteredSearch is implemented by engines that can constrain a vector search by
// a scalar predicate. The adapter must not reimplement filtering on top of a
// plain Search (search wide, drop non-matching client-side): that would measure
// the harness's filter, not the engine's. An engine that cannot filter natively
// declares Filtering false and is skipped for the workload.
type FilteredSearch interface {
	FilteredSearch(ctx context.Context, q []float32, k int, f Filter, effort EffortKnob) ([]ID, error)
}

// SparseVector is a sparse representation (a learned BM25-style or SPLADE
// term-weight vector) used by the hybrid workload. Indices are term ids; Values
// are weights, parallel and equal length.
type SparseVector struct {
	Indices []uint32
	Values  []float32
}

// HybridSearch is implemented by engines that fuse a dense vector query and a
// sparse query into one ranked result, by whatever fusion the engine offers. The
// effort applies to the dense leg; sparse retrieval effort, where the engine
// exposes one, rides in effort.Params under a key the adapter declared. The
// fusion method is part of the engine's tuned profile, recorded in results,
// never chosen by the harness.
type HybridSearch interface {
	HybridSearch(ctx context.Context, qDense []float32, qSparse SparseVector, k int, effort EffortKnob) ([]ID, error)
}

// StreamingIndex is implemented by engines that accept inserts and deletes after
// the initial build, so the streaming workload can churn the index and watch
// recall over time. Engines that cannot delete (most FAISS index types, a frozen
// HNSW) do not implement it and are not scheduled for the streaming workload.
type StreamingIndex interface {
	// Add inserts vectors with the given IDs into the live index and returns once
	// they are queryable. For engines with async indexing the adapter waits for
	// visibility, because the streaming recall measurement requires that an
	// inserted vector is actually findable, not merely accepted.
	Add(ctx context.Context, vecs []float32, ids []ID) error

	// Delete removes the vectors with these IDs. After Delete returns, the IDs
	// must not appear in any search result. Tombstone deletion satisfies this as
	// long as the deleted IDs are excluded; the cost of accumulated tombstones is
	// part of what the workload measures and is not hidden.
	Delete(ctx context.Context, ids []ID) error

	// Searchable reports how many vectors are currently live and findable, so the
	// streaming workload knows when an async engine has caught up before it
	// samples recall.
	Searchable(ctx context.Context) (int, error)
}

// BuildGrid is the set of build-parameter points an adapter wants swept. The
// harness builds one index per point (expensive) and sweeps the EffortGrid
// inside each (cheap). See doc 03 section 5 and the fairness policy in doc 07.
type BuildGrid struct {
	// Default is the single build point that represents "out of the box": the
	// parameters the engine uses if a user does nothing. An adapter that puts
	// anything but the engine's true default here is lying.
	Default Params

	// Tuned is the set of build points for the documented tuned profile, a small
	// grid (typically 2 to 4 points), not an exhaustive sweep, because an
	// exhaustive build sweep is the cherry-pick the policy forbids.
	Tuned []Params
}

// EffortGrid is the set of search-effort points swept to draw the curve, already
// in the engine's own parameter names. It is the same for default and tuned
// builds; only the build differs between the two configurations.
type EffortGrid struct {
	// Points are listed in increasing-effort order. The harness assigns Level
	// 0..n in this order and relies on monotonicity (conformance checks it).
	Points []Params
}

// Tunable is implemented by every Engine. It declares the grids so the harness
// and the fairness review can read them statically, before any run.
type Tunable interface {
	BuildGrid(method Method) BuildGrid
	EffortGrid(method Method) EffortGrid
}
