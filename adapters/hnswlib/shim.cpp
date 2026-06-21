// C++ side of the hnswlib shim. It owns the space object alongside the index so
// the two share a lifetime, and translates the searchKnn priority queue into a
// flat label array for Go. See bench spec doc 03 section 4.2.
#include "shim.h"
#include "hnswlib.h"

#include <new>

namespace {
struct Index {
	hnswlib::SpaceInterface<float>* space;
	hnswlib::HierarchicalNSW<float>* alg;
	int dim;
};
}

extern "C" {

hnsw_index_t hnsw_new(int dim, size_t max_elements, int M, int ef_construction, int space_kind, size_t seed) {
	Index* ix = new (std::nothrow) Index();
	if (!ix) return nullptr;
	ix->dim = dim;
	if (space_kind == 1) {
		ix->space = new (std::nothrow) hnswlib::InnerProductSpace(dim);
	} else {
		ix->space = new (std::nothrow) hnswlib::L2Space(dim);
	}
	if (!ix->space) { delete ix; return nullptr; }
	try {
		ix->alg = new hnswlib::HierarchicalNSW<float>(ix->space, max_elements, M, ef_construction, seed);
	} catch (...) {
		delete ix->space;
		delete ix;
		return nullptr;
	}
	return static_cast<hnsw_index_t>(ix);
}

int hnsw_add(hnsw_index_t idx, const float* vec, size_t label) {
	Index* ix = static_cast<Index*>(idx);
	try {
		ix->alg->addPoint(static_cast<const void*>(vec), label);
	} catch (...) {
		return 1;
	}
	return 0;
}

void hnsw_set_ef(hnsw_index_t idx, int ef) {
	Index* ix = static_cast<Index*>(idx);
	ix->alg->setEf(ef);
}

int hnsw_search(hnsw_index_t idx, const float* query, int k, size_t* out) {
	Index* ix = static_cast<Index*>(idx);
	try {
		auto pq = ix->alg->searchKnn(static_cast<const void*>(query), k);
		int n = static_cast<int>(pq.size());
		// searchKnn returns a max-heap by distance; pop fills from the back so the
		// closest neighbor lands at index 0.
		for (int i = n - 1; i >= 0; --i) {
			out[i] = pq.top().second;
			pq.pop();
		}
		return n;
	} catch (...) {
		return 0;
	}
}

size_t hnsw_size(hnsw_index_t idx) {
	Index* ix = static_cast<Index*>(idx);
	return ix->alg->cur_element_count;
}

void hnsw_free(hnsw_index_t idx) {
	Index* ix = static_cast<Index*>(idx);
	if (!ix) return;
	delete ix->alg;
	delete ix->space;
	delete ix;
}

}
