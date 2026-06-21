package spi

// Capabilities is a static description of one engine's abilities. It does not
// depend on a built index. The harness reads it once to decide which workloads
// to schedule and which to skip-with-reason. Every field defaults to the
// conservative answer (false / empty), so a new adapter that fills in nothing is
// scheduled only for the universal static-ANN workload, never accidentally
// scheduled for something it cannot do.
type Capabilities struct {
	// Methods is the set of index families this engine implements. A run plan
	// asking for a method not in this set is a planning-time skip for this
	// engine, with the reason recorded.
	Methods []Method

	// Metrics is the set of distances this engine supports.
	Metrics []Metric

	// Filtering is true iff the Index returned by Build satisfies FilteredSearch.
	// The harness still type-asserts; this field lets it skip filtered workloads
	// at plan time, before any build.
	Filtering bool

	// Hybrid is true iff the Index will satisfy HybridSearch.
	Hybrid bool

	// Streaming is true iff the Index will satisfy StreamingIndex.
	Streaming bool

	// Sparse is true iff the engine indexes sparse vectors at all (a prerequisite
	// for Hybrid but also reportable on its own).
	Sparse bool

	// GPU is true iff this adapter uses a GPU. It does not change scheduling but
	// it changes disclosure: a GPU result names the card and is never placed on
	// the same plot line as CPU results without a label.
	GPU bool

	// Bridge says how this adapter reaches its engine. It is disclosure, not
	// capability: the harness reports it next to every number so a reader knows
	// whether a result crossed a cgo boundary, a pipe, or a network socket.
	Bridge BridgeKind

	// MaxVectors, if non-zero, is a self-declared ceiling on how many vectors the
	// engine will index in this configuration. A run plan targeting a larger
	// dataset is a plan-time skip with reason "exceeds declared MaxVectors", which
	// is how a small engine opts out of BigANN-1B honestly instead of OOM-ing
	// three hours in.
	MaxVectors int
}

// Supports reports whether the engine offers the given index method.
func (c Capabilities) Supports(m Method) bool {
	for _, x := range c.Methods {
		if x == m {
			return true
		}
	}
	return false
}

// SupportsMetric reports whether the engine offers the given distance.
func (c Capabilities) SupportsMetric(m Metric) bool {
	for _, x := range c.Metrics {
		if x == m {
			return true
		}
	}
	return false
}

// BridgeKind names the five ways an adapter reaches an engine (doc 03 section 4),
// ordered by how far the engine sits from the harness goroutine.
type BridgeKind uint8

const (
	BridgeInProcess BridgeKind = iota // pure Go, same process; the honest floor
	BridgeCgo                         // C/C++ via cgo, same process
	BridgeSubprocess                  // child process over a pipe/socket
	BridgeNetwork                     // network client to a server
	BridgeContainer                   // network client to a container the harness manages
)

func (b BridgeKind) String() string {
	switch b {
	case BridgeCgo:
		return "cgo"
	case BridgeSubprocess:
		return "subprocess"
	case BridgeNetwork:
		return "network"
	case BridgeContainer:
		return "container"
	default:
		return "in-process"
	}
}
