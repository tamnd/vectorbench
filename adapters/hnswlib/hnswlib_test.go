//go:build hnswlib

package hnswlib

import (
	"testing"

	"github.com/tamnd/vectorbench/adapter"
	"github.com/tamnd/vectorbench/conformance"
)

func TestConformance(t *testing.T) {
	conformance.Run(t, &engine{}, conformance.Spec{
		Method:      adapter.HNSW,
		Build:       adapter.Params{"M": 16, "ef_construction": 200},
		EffortGrid:  []adapter.Params{{"ef_search": 16}, {"ef_search": 64}, {"ef_search": 256}},
		RecallFloor: 0.90,
	})
}
