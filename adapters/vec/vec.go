// Package vec drives the tamnd/vec embedded vector database through the in-process
// Go bridge. vec is a pure-Go library linked straight into the harness binary, so
// the adapter is a thin call into its library API. It sits behind the identical
// SPI every other engine uses, which is the structural proof that vec gets no
// home-field advantage. See bench spec doc 03 section 4.1.
package vec

import (
	"context"
	"fmt"
	"io"
	"os"
	"path/filepath"

	vecdb "github.com/tamnd/vec"
	"github.com/tamnd/vectorbench/adapters"
	"github.com/tamnd/vectorbench/spi"
)

func init() {
	// Same registration shape as every other adapter; no special casing.
	adapters.Register("vec", func(cfg adapters.Config) (spi.Engine, error) {
		return &engine{}, nil
	})
}

type engine struct{}

func (e *engine) Name() string { return "vec" }

func (e *engine) Capabilities() spi.Capabilities {
	return spi.Capabilities{
		Methods: []spi.Method{spi.MethodFlat, spi.MethodHNSW, spi.MethodIVFFlat},
		Metrics: []spi.Metric{spi.MetricL2, spi.MetricCosine, spi.MetricInnerProduct},
		Bridge:  spi.BridgeInProcess,
		// Filtering, Hybrid, and Streaming are real vec features but ride workloads
		// (doc 05) that are not wired yet; they are declared when their extension
		// interfaces are implemented on *index, so the runtime assertion in doc 03
		// section 3.4 cannot trip on a declared-but-absent capability.
	}
}

func (e *engine) BuildGrid(m spi.Method) spi.BuildGrid {
	switch m {
	case spi.MethodHNSW:
		return spi.BuildGrid{
			Default: spi.Params{"M": 16, "ef_construction": 200},
			Tuned: []spi.Params{
				{"M": 16, "ef_construction": 200},
				{"M": 32, "ef_construction": 400},
			},
		}
	case spi.MethodIVFFlat:
		return spi.BuildGrid{
			Default: spi.Params{"nlist": 1024},
			Tuned:   []spi.Params{{"nlist": 1024}, {"nlist": 4096}},
		}
	}
	return spi.BuildGrid{}
}

func (e *engine) EffortGrid(m spi.Method) spi.EffortGrid {
	switch m {
	case spi.MethodHNSW:
		return spi.EffortGrid{Points: []spi.Params{
			{"ef_search": 16}, {"ef_search": 32}, {"ef_search": 64},
			{"ef_search": 128}, {"ef_search": 256},
		}}
	case spi.MethodIVFFlat:
		return spi.EffortGrid{Points: []spi.Params{
			{"nprobe": 1}, {"nprobe": 4}, {"nprobe": 16}, {"nprobe": 64}, {"nprobe": 256},
		}}
	}
	// Flat is exact: one degenerate effort point, recall 1.0.
	return spi.EffortGrid{Points: []spi.Params{{}}}
}

func (e *engine) Build(ctx context.Context, spec spi.BuildSpec) (spi.Index, error) {
	dir, err := os.MkdirTemp(spec.WorkDir, "vec-*")
	if err != nil {
		return nil, err
	}
	path := filepath.Join(dir, "bench.vec")
	db, err := vecdb.Open(path)
	if err != nil {
		os.RemoveAll(dir)
		return nil, err
	}

	schema := vecdb.CollectionSchema{
		Name: "bench",
		Columns: []vecdb.ColumnDef{
			{Name: "v", Type: vecdb.TypeVector, Dim: spec.Dim, Metric: metricOf(spec.Metric)},
		},
	}
	if err := db.CreateCollection(ctx, schema); err != nil {
		db.Close()
		os.RemoveAll(dir)
		return nil, fmt.Errorf("create collection: %w", err)
	}
	coll, err := db.Collection("bench")
	if err != nil {
		db.Close()
		os.RemoveAll(dir)
		return nil, err
	}

	// Stream the base set in. The point id is the row position so neighbor ids
	// land in the same id space the ground truth uses. Buffers are reused across
	// batches so the build does not thrash the GC.
	const batchRows = 4096
	buf := make([]float32, batchRows*spec.Dim)
	idbuf := make([]spi.ID, batchRows)
	for {
		n, rerr := spec.Vectors.Next(buf, idbuf)
		if n > 0 {
			pts := make([]vecdb.Point, n)
			for r := 0; r < n; r++ {
				row := append([]float32(nil), buf[r*spec.Dim:(r+1)*spec.Dim]...)
				pts[r] = vecdb.Point{
					ID:      vecdb.IntID(uint64(idbuf[r])),
					Vectors: map[string]vecdb.AnyVector{"v": {Dense: vecdb.Vector(row)}},
				}
			}
			if _, err := coll.UpsertBatch(ctx, pts); err != nil {
				db.Close()
				os.RemoveAll(dir)
				return nil, fmt.Errorf("upsert: %w", err)
			}
		}
		if rerr == io.EOF {
			break
		}
		if rerr != nil {
			db.Close()
			os.RemoveAll(dir)
			return nil, rerr
		}
	}

	method := spec.Method
	if method == "" {
		method = spi.MethodHNSW
	}
	if method != spi.MethodFlat {
		ispec := vecdb.IndexSpec{
			Name:   "v_idx",
			Column: "v",
			Type:   indexTypeOf(method),
			Params: buildParamsOf(method, spec.BuildParams),
		}
		if err := db.CreateIndex(ctx, "bench", ispec); err != nil {
			db.Close()
			os.RemoveAll(dir)
			return nil, fmt.Errorf("create index: %w", err)
		}
	}

	return &index{db: db, coll: coll, dir: dir, n: spec.Vectors.Len(), method: method}, nil
}

type index struct {
	db     *vecdb.DB
	coll   *vecdb.Collection
	dir    string
	n      int
	method spi.Method
	closed bool
}

func (ix *index) Search(ctx context.Context, q []float32, k int, eff spi.EffortKnob) ([]spi.ID, error) {
	qb := ix.coll.Query("v", vecdb.Vector(q)).K(k)
	if ef, ok := eff.Params.Int("ef_search"); ok {
		qb = qb.Ef(ef)
	}
	if np, ok := eff.Params.Int("nprobe"); ok {
		qb = qb.Nprobe(np)
	}
	rows, err := qb.All(ctx)
	if err != nil {
		return nil, err
	}
	out := make([]spi.ID, len(rows))
	for i, r := range rows {
		out[i] = spi.ID(r.ID.N)
	}
	return out, nil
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
	var bytes int64
	if fi, err := os.Stat(filepath.Join(ix.dir, "bench.vec")); err == nil {
		bytes = fi.Size()
	}
	return ix.n, bytes
}

func (ix *index) Close() error {
	if ix.closed {
		return nil
	}
	ix.closed = true
	err := ix.db.Close()
	os.RemoveAll(ix.dir)
	return err
}

func metricOf(m spi.Metric) vecdb.Metric {
	switch m {
	case spi.MetricCosine:
		return vecdb.MetricCosine
	case spi.MetricInnerProduct:
		return vecdb.MetricDot
	default:
		return vecdb.MetricL2
	}
}

func indexTypeOf(m spi.Method) vecdb.IndexType {
	switch m {
	case spi.MethodHNSW:
		return vecdb.IndexHNSW
	case spi.MethodIVFFlat:
		return vecdb.IndexIVFFlat
	default:
		return vecdb.IndexFlat
	}
}

func buildParamsOf(m spi.Method, p spi.Params) vecdb.IndexParams {
	out := vecdb.IndexParams{}
	switch m {
	case spi.MethodHNSW:
		out["m"] = p.IntOr("M", 16)
		out["ef_construction"] = p.IntOr("ef_construction", 200)
	case spi.MethodIVFFlat:
		out["nlist"] = p.IntOr("nlist", 1024)
	}
	return out
}
