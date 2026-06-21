package oracle

import (
	"testing"

	"github.com/tamnd/vectorbench/conformance"
	"github.com/tamnd/vectorbench/spi"
)

// The oracle is the recall anchor: every effort level must report exactly 1.0,
// which is what proves the harness's recall computation is correct.
func TestConformance(t *testing.T) {
	conformance.Run(t, &engine{}, conformance.Spec{
		Method:     spi.MethodFlat,
		EffortGrid: []spi.Params{{}, {}},
		Exact:      true,
	})
}
