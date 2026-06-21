//go:build hnswlib

// Package hnswlib drives the reference HNSW implementation through the cgo
// in-process bridge. hnswlib is the de facto baseline ANN-Benchmarks itself
// treats as a yardstick. The adapter exercises the cgo build, the C++ toolchain,
// and the call-boundary tax that doc 07 insists on disclosing. It compiles only
// under the hnswlib build tag so the base binary builds with no C toolchain. See
// bench spec doc 03 section 4.2.
package hnswlib

/*
#cgo CXXFLAGS: -std=c++14 -O3 -I${SRCDIR}/cpp
#cgo linux LDFLAGS: -lstdc++
#include <stdlib.h>
#include "shim.h"
*/
import "C"

import (
	"context"
	"fmt"
	"runtime"
	"sync"
	"unsafe"

	"github.com/tamnd/vectorbench/adapters"
	"github.com/tamnd/vectorbench/spi"
)

func init() {
	adapters.Register("hnswlib", func(cfg adapters.Config) (spi.Engine, error) {
		return &engine{}, nil
	})
}

type engine struct{}

func (e *engine) Name() string { return "hnswlib" }

func (e *engine) Capabilities() spi.Capabilities {
	return spi.Capabilities{
		Methods: []spi.Method{spi.MethodHNSW},
		// Cosine is inner product on normalized vectors; the dataset layer
		// normalizes for the cosine workload, so the IP space gives cosine ranking.
		Metrics: []spi.Metric{spi.MetricL2, spi.MetricInnerProduct, spi.MetricCosine},
		Bridge:  spi.BridgeCgo,
	}
}

func (e *engine) BuildGrid(spi.Method) spi.BuildGrid {
	// Default mirrors hnswlib's own example defaults.
	return spi.BuildGrid{
		Default: spi.Params{"M": 16, "ef_construction": 200},
		Tuned: []spi.Params{
			{"M": 16, "ef_construction": 200},
			{"M": 32, "ef_construction": 400},
			{"M": 48, "ef_construction": 500},
		},
	}
}

func (e *engine) EffortGrid(spi.Method) spi.EffortGrid {
	// ef_search swept low to high. Every value is > the largest k in the run
	// (hnswlib requires ef > k).
	return spi.EffortGrid{Points: []spi.Params{
		{"ef_search": 16}, {"ef_search": 32}, {"ef_search": 64},
		{"ef_search": 128}, {"ef_search": 256}, {"ef_search": 512},
	}}
}

func (e *engine) Build(ctx context.Context, spec spi.BuildSpec) (spi.Index, error) {
	if spec.Method != spi.MethodHNSW && spec.Method != "" {
		return nil, fmt.Errorf("hnswlib: only hnsw is supported, got %q", spec.Method)
	}
	space := 0
	if spec.Metric == spi.MetricInnerProduct || spec.Metric == spi.MetricCosine {
		// hnswlib has no cosine space; cosine is inner product on normalized
		// vectors. The dataset layer normalizes for cosine, so inner product here
		// gives the cosine ranking.
		space = 1
	}
	m := spec.BuildParams.IntOr("M", 16)
	efc := spec.BuildParams.IntOr("ef_construction", 200)

	// Drain the stream into one flat buffer so the parallel add can random-access
	// rows. hnswlib copies each point into its own structure during addPoint, so
	// the buffer is free to be reclaimed after the build.
	data, ids, err := spi.Drain(spec.Vectors)
	if err != nil {
		return nil, err
	}
	n := len(ids)
	dim := spec.Dim

	h := C.hnsw_new(C.int(dim), C.size_t(n), C.int(m), C.int(efc), C.int(space), C.size_t(spec.Seed))
	if h == nil {
		return nil, fmt.Errorf("hnswlib: index allocation failed")
	}

	// Parallel add across the build thread budget. hnswlib's addPoint is safe to
	// call concurrently for distinct labels.
	threads := spec.Threads
	if threads < 1 {
		threads = runtime.NumCPU()
	}
	var wg sync.WaitGroup
	var addErr atomic[bool]
	chunk := (n + threads - 1) / threads
	for t := 0; t < threads; t++ {
		lo := t * chunk
		hi := lo + chunk
		if lo >= n {
			break
		}
		if hi > n {
			hi = n
		}
		wg.Add(1)
		go func(lo, hi int) {
			defer wg.Done()
			for i := lo; i < hi; i++ {
				if C.hnsw_add(h, (*C.float)(unsafe.Pointer(&data[i*dim])), C.size_t(ids[i])) != 0 {
					addErr.set(true)
					return
				}
			}
		}(lo, hi)
	}
	wg.Wait()
	runtime.KeepAlive(data)
	if addErr.get() {
		C.hnsw_free(h)
		return nil, fmt.Errorf("hnswlib: addPoint failed")
	}
	return &index{h: h, n: n, dim: dim}, nil
}

type index struct {
	h     C.hnsw_index_t
	n     int
	dim   int
	mu    sync.Mutex
	curEf int
}

func (ix *index) Search(ctx context.Context, q []float32, k int, eff spi.EffortKnob) ([]spi.ID, error) {
	ef := eff.Params.IntOr("ef_search", 64)
	// setEf mutates index state, so guard the ef set plus search as one critical
	// section. The harness drives concurrency at the query level; this keeps the
	// ef each query runs at honest.
	ix.mu.Lock()
	if ef != ix.curEf {
		C.hnsw_set_ef(ix.h, C.int(ef))
		ix.curEf = ef
	}
	out := make([]C.size_t, k)
	got := C.hnsw_search(ix.h, (*C.float)(unsafe.Pointer(&q[0])), C.int(k), &out[0])
	ix.mu.Unlock()
	runtime.KeepAlive(q)

	ids := make([]spi.ID, int(got))
	for i := 0; i < int(got); i++ {
		ids[i] = spi.ID(out[i])
	}
	return ids, nil
}

func (ix *index) BatchSearch(ctx context.Context, queries [][]float32, k int, e spi.EffortKnob) ([][]spi.ID, error) {
	out := make([][]spi.ID, len(queries))
	for i, q := range queries {
		r, err := ix.Search(ctx, q, k, e)
		if err != nil {
			return nil, err
		}
		out[i] = r
	}
	return out, nil
}

func (ix *index) Size() (int, int64) {
	// Self-reported bytes are not available cheaply; the harness measures RSS and
	// notes the absence, per doc 06.
	return int(C.hnsw_size(ix.h)), 0
}

func (ix *index) Close() error {
	if ix.h != nil {
		C.hnsw_free(ix.h)
		ix.h = nil
	}
	return nil
}

// atomic is a tiny mutex-guarded flag the parallel build writes on first error.
// sync/atomic.Bool would also do; this stays local to keep the build loop's one
// shared bit obvious.
type atomic[T any] struct {
	mu sync.Mutex
	v  T
}

func (a *atomic[T]) set(v T) { a.mu.Lock(); a.v = v; a.mu.Unlock() }
func (a *atomic[T]) get() T  { a.mu.Lock(); defer a.mu.Unlock(); return a.v }
