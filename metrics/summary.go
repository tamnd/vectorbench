package metrics

// Recall computes recall@k for one query: the fraction of the true top-k
// neighbors the engine returned. got is the engine's ranked id list, truth is
// the exact top-k from the ground-truth service. Only the first k of each are
// considered. This is the single recall definition the whole suite uses; no
// engine computes its own denominator. See bench spec doc 06.
func Recall(got []uint32, truth []uint32, k int) float64 {
	if k <= 0 {
		return 0
	}
	if len(truth) > k {
		truth = truth[:k]
	}
	if len(got) > k {
		got = got[:k]
	}
	set := make(map[uint32]struct{}, len(truth))
	for _, id := range truth {
		set[id] = struct{}{}
	}
	hit := 0
	for _, id := range got {
		if _, ok := set[id]; ok {
			hit++
		}
	}
	return float64(hit) / float64(k)
}

// MeanRecall averages Recall over a query set.
func MeanRecall(got [][]uint32, truth [][]uint32, k int) float64 {
	if len(got) == 0 {
		return 0
	}
	var sum float64
	for i := range got {
		sum += Recall(got[i], truth[i], k)
	}
	return sum / float64(len(got))
}

// Summary is the rolled-up measurement for one effort point: recall, throughput,
// the latency distribution, and the build and footprint numbers. It is what one
// row of a result record carries.
type Summary struct {
	Recall      float64    `json:"recall"`
	QPS         float64    `json:"qps"`
	P50ms       float64    `json:"p50_ms"`
	P95ms       float64    `json:"p95_ms"`
	P99ms       float64    `json:"p99_ms"`
	P999ms      float64    `json:"p999_ms"`
	Maxms       float64    `json:"max_ms"`
	Meanms      float64    `json:"mean_ms"`
	Queries     int        `json:"queries"`
	Concurrency int        `json:"concurrency"`
	Loop        string     `json:"loop"` // "closed" or "open"
	HDR         *HDRConfig `json:"hdr,omitempty"`
}

// SummaryFrom rolls a latency histogram, a query count, and a wall-clock elapsed
// time (nanoseconds) into a Summary. recall and the run shape are passed in. For
// the closed loop QPS is completed queries over wall time; that is the only
// honest reading of the closed loop, max throughput, not a sustainable rate.
func SummaryFrom(h *Histogram, recall float64, queries int, elapsedNs int64, concurrency int, loop string) Summary {
	const msPerNs = 1.0 / 1e6
	qps := 0.0
	if elapsedNs > 0 {
		qps = float64(queries) / (float64(elapsedNs) / 1e9)
	}
	var hdr *HDRConfig
	if cfg, ok := h.Config(); ok {
		hdr = &cfg
	}
	return Summary{
		Recall:      recall,
		QPS:         qps,
		P50ms:       float64(h.Quantile(0.50)) * msPerNs,
		P95ms:       float64(h.Quantile(0.95)) * msPerNs,
		P99ms:       float64(h.Quantile(0.99)) * msPerNs,
		P999ms:      float64(h.Quantile(0.999)) * msPerNs,
		Maxms:       float64(h.Max()) * msPerNs,
		Meanms:      h.Mean() * msPerNs,
		Queries:     queries,
		Concurrency: concurrency,
		Loop:        loop,
		HDR:         hdr,
	}
}
