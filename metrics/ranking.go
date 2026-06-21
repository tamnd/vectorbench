package metrics

import (
	"math"
	"sort"
)

// Rank-sensitive retrieval metrics for the hybrid and sparse tracks. Recall@k
// answers "is the right answer in the pool"; these answer "is it near the top",
// which is the question fusion and reranking actually care about. They score a
// ranked id list against relevance judgments (qrels), where a relevance of 0
// means not relevant and a positive grade means relevant, larger being more
// relevant. See bench spec doc 05 section 4.5; doc 06 references these formulas.

// gain is the per-document gain in DCG. The exponential form 2^rel - 1 is the
// TREC and ann-benchmarks convention: it reduces to 1 for binary relevance
// (2^1 - 1) and 0 for a non-relevant document (2^0 - 1), and rewards higher
// grades super-linearly.
func gain(rel float64) float64 {
	return math.Exp2(rel) - 1
}

// DCG is the discounted cumulative gain of a ranked id list cut at k, scoring
// each returned id by its relevance discounted by its rank. The discount is
// 1/log2(rank+1) with rank starting at 1, so the first position is undiscounted
// and later positions count for less.
func DCG(ranked []uint32, rel map[uint32]float64, k int) float64 {
	if k > len(ranked) {
		k = len(ranked)
	}
	var dcg float64
	for i := 0; i < k; i++ {
		g := gain(rel[ranked[i]])
		if g == 0 {
			continue
		}
		dcg += g / math.Log2(float64(i+2))
	}
	return dcg
}

// idealDCG is the DCG of the best possible ranking: every relevant document in
// descending grade order. It is the normalizer for nDCG.
func idealDCG(rel map[uint32]float64, k int) float64 {
	grades := make([]float64, 0, len(rel))
	for _, r := range rel {
		if r > 0 {
			grades = append(grades, r)
		}
	}
	sort.Slice(grades, func(i, j int) bool { return grades[i] > grades[j] })
	if k > len(grades) {
		k = len(grades)
	}
	var idcg float64
	for i := 0; i < k; i++ {
		idcg += gain(grades[i]) / math.Log2(float64(i+2))
	}
	return idcg
}

// NDCG is the normalized DCG at k in [0,1]: the ranking's DCG over the DCG of
// the ideal ranking. A query with no relevant documents scores 0, since there
// is nothing to rank well. This is the headline hybrid metric.
func NDCG(ranked []uint32, rel map[uint32]float64, k int) float64 {
	idcg := idealDCG(rel, k)
	if idcg == 0 {
		return 0
	}
	return DCG(ranked, rel, k) / idcg
}

// ReciprocalRank is 1 over the rank of the first relevant document within the
// top k, or 0 if none of the top k is relevant. Averaged over queries this is
// MRR, the metric that cares only about how soon the first good answer shows up.
func ReciprocalRank(ranked []uint32, rel map[uint32]float64, k int) float64 {
	if k > len(ranked) {
		k = len(ranked)
	}
	for i := 0; i < k; i++ {
		if rel[ranked[i]] > 0 {
			return 1.0 / float64(i+1)
		}
	}
	return 0
}

// AP is average precision over a ranked id list and its qrels, cut at k: the
// mean of the precision values taken at each rank where a relevant document
// appears, divided by the number of relevant documents (capped at k). Relevance
// is treated as binary here, so any positive grade counts as relevant.
func AP(ranked []uint32, rel map[uint32]float64, k int) float64 {
	if k > len(ranked) {
		k = len(ranked)
	}
	relevant := 0
	for _, r := range rel {
		if r > 0 {
			relevant++
		}
	}
	if relevant == 0 {
		return 0
	}
	if relevant > k {
		relevant = k
	}
	hits := 0
	var sum float64
	for i := 0; i < k; i++ {
		if rel[ranked[i]] > 0 {
			hits++
			sum += float64(hits) / float64(i+1)
		}
	}
	return sum / float64(relevant)
}

// MeanNDCG, MeanMRR, and MeanAP average their per-query metric over a query set.
// Each query carries its own ranked list and its own relevance map.
func MeanNDCG(ranked [][]uint32, rels []map[uint32]float64, k int) float64 {
	return meanRanking(ranked, rels, k, NDCG)
}

func MeanMRR(ranked [][]uint32, rels []map[uint32]float64, k int) float64 {
	return meanRanking(ranked, rels, k, ReciprocalRank)
}

func MeanAP(ranked [][]uint32, rels []map[uint32]float64, k int) float64 {
	return meanRanking(ranked, rels, k, AP)
}

func meanRanking(ranked [][]uint32, rels []map[uint32]float64, k int, f func([]uint32, map[uint32]float64, int) float64) float64 {
	if len(ranked) == 0 {
		return 0
	}
	var sum float64
	for i := range ranked {
		var rel map[uint32]float64
		if i < len(rels) {
			rel = rels[i]
		}
		sum += f(ranked[i], rel, k)
	}
	return sum / float64(len(ranked))
}
