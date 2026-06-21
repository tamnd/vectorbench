package oracle

import (
	"testing"

	"github.com/tamnd/vectorbench/adapter"
	"github.com/tamnd/vectorbench/conformance"
)

// The oracle is the recall anchor: every effort level must report exactly 1.0,
// which is what proves the harness's recall computation is correct.
func TestConformance(t *testing.T) {
	conformance.Run(t, &engine{}, conformance.Spec{
		Method:     adapter.Flat,
		EffortGrid: []adapter.Params{{}, {}},
		Exact:      true,
	})
}
