package config

import (
	"fmt"

	"github.com/tamnd/vectorbench/dataset"
)

// Materialize turns a dataset spec into an in-memory Data, generating a synthetic
// set or reading a local fvecs/fbin set. The ground truth is computed separately
// by the harness so it is shared across every engine.
func (d DatasetSpec) Materialize() (*dataset.Data, error) {
	switch d.Kind {
	case "synthetic", "":
		clusters := d.Clusters
		if clusters == 0 {
			clusters = 100
		}
		metric := d.Metric
		if metric == "" {
			metric = "l2"
		}
		return dataset.Synthetic(d.Name, d.Count, d.Queries, d.Dim, clusters, metric, d.Seed), nil
	case "fvecs":
		return dataset.LoadFvecsSet(d.Name, d.Metric, d.BaseFile, d.QueryFile, d.BaseLimit)
	case "fbin":
		base, dim, err := dataset.ReadFbin(d.BaseFile, d.BaseLimit)
		if err != nil {
			return nil, err
		}
		query, qdim, err := dataset.ReadFbin(d.QueryFile, 0)
		if err != nil {
			return nil, err
		}
		if qdim != dim {
			return nil, fmt.Errorf("%s: query dim %d != base dim %d", d.Name, qdim, dim)
		}
		out := &dataset.Data{
			Name: d.Name, Metric: d.Metric, Dim: dim,
			Base: base, Query: query,
			Count: len(base) / dim, Queries: len(query) / dim,
		}
		return out, out.Validate()
	case "hdf5":
		// An ann-benchmarks container holds base, query, and its own ground
		// truth in one file. The harness recomputes exact ground truth from
		// base and query so every engine is scored against one consistent set,
		// so the published neighbors are dropped here. The metric comes from the
		// file's `distance` attribute unless the spec overrides it.
		out, _, _, err := dataset.LoadHDF5(d.Name, d.BaseFile)
		if err != nil {
			return nil, err
		}
		if d.Metric != "" {
			out.Metric = d.Metric
		}
		return out, out.Validate()
	}
	return nil, fmt.Errorf("dataset %q: unknown kind %q", d.Name, d.Kind)
}
