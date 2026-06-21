package spi

// Outcome classifies how a (engine, workload, dataset, build-point) cell ended.
// It is recorded in the result file (doc 08); the harness never collapses a
// failure into a missing row or a zero score. The difference between Skipped and
// OOM is the whole point: a skip means "this engine never claimed to do this"
// and is a clean absence; an OOM means "this engine tried and ran out of memory"
// and is a real, interesting limit a reader wants to see. See doc 03 section 9.
type Outcome uint8

const (
	OutcomeOK        Outcome = iota // ran, produced a curve
	OutcomeSkipped                  // capability model declined it
	OutcomeBuildFail                // Build returned an error
	OutcomeOOM                      // killed by the OOM killer / build exceeded mem cap
	OutcomeTimeout                  // build or search exceeded its deadline
	OutcomeSearchFail               // a search returned an error mid-sweep
	OutcomeAdapterBug               // declared a capability it did not satisfy
)

func (o Outcome) String() string {
	switch o {
	case OutcomeSkipped:
		return "skipped"
	case OutcomeBuildFail:
		return "build_fail"
	case OutcomeOOM:
		return "oom"
	case OutcomeTimeout:
		return "timeout"
	case OutcomeSearchFail:
		return "search_fail"
	case OutcomeAdapterBug:
		return "adapter_bug"
	default:
		return "ok"
	}
}
