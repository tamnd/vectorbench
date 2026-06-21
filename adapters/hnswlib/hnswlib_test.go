//go:build hnswlib

package hnswlib

import (
	"testing"

	"github.com/tamnd/vectorbench/conformance"
	"github.com/tamnd/vectorbench/spi"
)

func TestConformance(t *testing.T) {
	conformance.Run(t, &engine{}, conformance.Spec{
		Method:      spi.MethodHNSW,
		Build:       spi.Params{"M": 16, "ef_construction": 200},
		EffortGrid:  []spi.Params{{"ef_search": 16}, {"ef_search": 64}, {"ef_search": 256}},
		RecallFloor: 0.90,
	})
}
