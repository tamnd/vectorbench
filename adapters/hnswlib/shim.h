// Flat C ABI over hnswlib so the Go cgo adapter can build, add, and search an
// HNSW index without touching C++ types across the boundary. See bench spec
// doc 03 section 4.2 (the cgo bridge).
#ifndef VECTORBENCH_HNSWLIB_SHIM_H
#define VECTORBENCH_HNSWLIB_SHIM_H

#ifdef __cplusplus
extern "C" {
#endif

#include <stddef.h>

typedef void* hnsw_index_t;

// hnsw_new builds an empty index. space is 0 for L2, 1 for inner product. Returns
// NULL on allocation failure.
hnsw_index_t hnsw_new(int dim, size_t max_elements, int M, int ef_construction, int space, size_t seed);

// hnsw_add inserts one vector under the given label. threads is the build thread
// budget the harness grants; hnswlib parallelizes internally only when the caller
// drives addPoint from multiple threads, so this adds one point single-threaded
// and the adapter manages its own parallel add. Returns 0 on success.
int hnsw_add(hnsw_index_t idx, const float* vec, size_t label);

// hnsw_set_ef sets the search-effort knob for subsequent queries.
void hnsw_set_ef(hnsw_index_t idx, int ef);

// hnsw_search writes up to k neighbor labels into out, best first, and returns
// the number written. out must hold k size_t.
int hnsw_search(hnsw_index_t idx, const float* query, int k, size_t* out);

// hnsw_size reports the current element count.
size_t hnsw_size(hnsw_index_t idx);

// hnsw_free releases the index and its space.
void hnsw_free(hnsw_index_t idx);

#ifdef __cplusplus
}
#endif

#endif
