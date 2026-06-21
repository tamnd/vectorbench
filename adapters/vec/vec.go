// Package vec drives the tamnd/vec embedded vector database through the in-process
// Go bridge. vec is a pure-Go library linked straight into the harness binary, so
// the adapter is a thin call into its library API. It sits behind the identical
// SPI every other engine uses, which is the structural proof that vec gets no
// home-field advantage. See bench spec doc 03.
package vec

import (
	"context"
	"fmt"
	"os"
	"path/filepath"

	vecdb "github.com/tamnd/vec"
	"github.com/tamnd/vectorbench/adapter"
)

func init() {
	adapter.Register("vec", func() adapter.Engine { return &engine{} })
}

type engine struct{}

func (e *engine) Name() string { return "vec" }

func (e *engine) Capabilities() adapter.Capabilities {
	return adapter.Capabilities{
		Methods:   []adapter.Method{adapter.Flat, adapter.HNSW, adapter.IVF},
		Metrics:   []adapter.Metric{adapter.L2, adapter.Cosine, adapter.InnerProduct},
		Filtering: true,
		Hybrid:    true,
		Bridge:    "in-process-go",
	}
}

func (e *engine) Build(ctx context.Context, spec adapter.BuildSpec) (adapter.Index, error) {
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

	// Load the base set. The point id is the row position so neighbor ids land
	// in the same id space the ground truth uses.
	n := spec.Vectors.Len()
	const batch = 4096
	pts := make([]vecdb.Point, 0, batch)
	for i := 0; i < n; i++ {
		row := append([]float32(nil), spec.Vectors.At(i)...)
		pts = append(pts, vecdb.Point{
			ID:      vecdb.IntID(uint64(i)),
			Vectors: map[string]vecdb.AnyVector{"v": {Dense: vecdb.Vector(row)}},
		})
		if len(pts) == batch {
			if _, err := coll.UpsertBatch(ctx, pts); err != nil {
				db.Close()
				os.RemoveAll(dir)
				return nil, fmt.Errorf("upsert: %w", err)
			}
			pts = pts[:0]
		}
	}
	if len(pts) > 0 {
		if _, err := coll.UpsertBatch(ctx, pts); err != nil {
			db.Close()
			os.RemoveAll(dir)
			return nil, fmt.Errorf("upsert tail: %w", err)
		}
	}

	method := spec.Method
	if method == "" {
		method = adapter.HNSW
	}
	if method != adapter.Flat {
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

	return &index{db: db, coll: coll, dir: dir, n: n, method: method}, nil
}

type index struct {
	db     *vecdb.DB
	coll   *vecdb.Collection
	dir    string
	n      int
	method adapter.Method
	closed bool
}

func (ix *index) Search(ctx context.Context, q []float32, k int, eff adapter.EffortKnob) ([]adapter.ID, error) {
	qb := ix.coll.Query("v", vecdb.Vector(q)).K(k)
	if ef, ok := eff.Params["ef_search"]; ok {
		qb = qb.Ef(ef)
	}
	if np, ok := eff.Params["nprobe"]; ok {
		qb = qb.Nprobe(np)
	}
	rows, err := qb.All(ctx)
	if err != nil {
		return nil, err
	}
	out := make([]adapter.ID, len(rows))
	for i, r := range rows {
		out[i] = uint32(r.ID.N)
	}
	return out, nil
}

func (ix *index) BatchSearch(ctx context.Context, queries [][]float32, k int, e adapter.EffortKnob) ([][]adapter.ID, error) {
	out := make([][]adapter.ID, len(queries))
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

func metricOf(m adapter.Metric) vecdb.Metric {
	switch m {
	case adapter.Cosine:
		return vecdb.MetricCosine
	case adapter.InnerProduct:
		return vecdb.MetricDot
	default:
		return vecdb.MetricL2
	}
}

func indexTypeOf(m adapter.Method) vecdb.IndexType {
	switch m {
	case adapter.HNSW:
		return vecdb.IndexHNSW
	case adapter.IVF:
		return vecdb.IndexIVFFlat
	default:
		return vecdb.IndexFlat
	}
}

func buildParamsOf(m adapter.Method, p adapter.Params) vecdb.IndexParams {
	out := vecdb.IndexParams{}
	switch m {
	case adapter.HNSW:
		out["m"] = p.Int("M", 16)
		out["ef_construction"] = p.Int("ef_construction", 200)
	case adapter.IVF:
		out["nlist"] = p.Int("nlist", 1024)
	}
	return out
}
