package metrics

import (
	"math"
	"testing"
)

func close1(a, b float64) bool { return math.Abs(a-b) < 1e-9 }

func TestNDCGPerfectAndReversed(t *testing.T) {
	rel := map[uint32]float64{10: 3, 11: 2, 12: 1}
	// Ideal order is the most relevant first.
	ideal := []uint32{10, 11, 12}
	if got := NDCG(ideal, rel, 3); !close1(got, 1.0) {
		t.Errorf("nDCG of ideal ranking = %v, want 1.0", got)
	}
	// A ranking with no relevant docs scores 0.
	if got := NDCG([]uint32{99, 98}, rel, 3); got != 0 {
		t.Errorf("nDCG with no relevant docs = %v, want 0", got)
	}
	// A worse order scores below the ideal.
	worse := []uint32{12, 11, 10}
	if got := NDCG(worse, rel, 3); got >= 1.0 {
		t.Errorf("nDCG of reversed ranking = %v, should be < 1", got)
	}
}

func TestDCGDiscount(t *testing.T) {
	rel := map[uint32]float64{1: 1}
	// One binary-relevant doc at rank 1: gain 1, discount 1/log2(2) = 1.
	if got := DCG([]uint32{1}, rel, 1); !close1(got, 1.0) {
		t.Errorf("DCG at rank 1 = %v, want 1", got)
	}
	// Same doc at rank 2: discount 1/log2(3).
	want := 1.0 / math.Log2(3)
	if got := DCG([]uint32{9, 1}, rel, 2); !close1(got, want) {
		t.Errorf("DCG at rank 2 = %v, want %v", got, want)
	}
}

func TestReciprocalRank(t *testing.T) {
	rel := map[uint32]float64{5: 1}
	if got := ReciprocalRank([]uint32{9, 8, 5, 7}, rel, 4); !close1(got, 1.0/3.0) {
		t.Errorf("RR = %v, want 1/3", got)
	}
	if got := ReciprocalRank([]uint32{9, 8}, rel, 2); got != 0 {
		t.Errorf("RR with no relevant in top-k = %v, want 0", got)
	}
}

func TestAveragePrecision(t *testing.T) {
	// Two relevant docs (1 and 3) ranked at positions 1 and 3.
	// Precision at the hits: 1/1 and 2/3; AP = (1 + 0.6667)/2.
	rel := map[uint32]float64{1: 1, 3: 1}
	want := (1.0 + 2.0/3.0) / 2.0
	if got := AP([]uint32{1, 9, 3, 8}, rel, 4); !close1(got, want) {
		t.Errorf("AP = %v, want %v", got, want)
	}
	if got := AP([]uint32{9, 8}, rel, 2); got != 0 {
		t.Errorf("AP with no hits = %v, want 0", got)
	}
}

func TestMeanRankingMetrics(t *testing.T) {
	ranked := [][]uint32{{1, 2}, {9, 1}}
	rels := []map[uint32]float64{{1: 1}, {1: 1}}
	// Query 1: RR 1; query 2: RR 1/2; mean 0.75.
	if got := MeanMRR(ranked, rels, 2); !close1(got, 0.75) {
		t.Errorf("MeanMRR = %v, want 0.75", got)
	}
}
