package groundtruth

import (
	"bytes"
	"testing"
)

func TestBigANNRoundTrip(t *testing.T) {
	in := &Truth{
		K: 3,
		Neighbors: [][]uint32{
			{5, 1, 9},
			{0, 2, 4},
		},
		Distances: [][]float32{
			{0.1, 0.2, 0.3},
			{1.0, 1.5, 2.0},
		},
	}
	var buf bytes.Buffer
	if err := WriteBigANN(&buf, in); err != nil {
		t.Fatal(err)
	}
	out, err := ReadBigANN(&buf)
	if err != nil {
		t.Fatal(err)
	}
	if out.K != 3 || len(out.Neighbors) != 2 {
		t.Fatalf("K=%d rows=%d", out.K, len(out.Neighbors))
	}
	for qi := range in.Neighbors {
		for j := range in.Neighbors[qi] {
			if out.Neighbors[qi][j] != in.Neighbors[qi][j] {
				t.Errorf("id[%d][%d]=%d want %d", qi, j, out.Neighbors[qi][j], in.Neighbors[qi][j])
			}
			if out.Distances[qi][j] != in.Distances[qi][j] {
				t.Errorf("dist[%d][%d]=%v want %v", qi, j, out.Distances[qi][j], in.Distances[qi][j])
			}
		}
	}
}

func TestWriteBigANNRejectsRagged(t *testing.T) {
	bad := &Truth{
		K:         2,
		Neighbors: [][]uint32{{1}}, // only one id for K=2
		Distances: [][]float32{{0.1}},
	}
	var buf bytes.Buffer
	if err := WriteBigANN(&buf, bad); err == nil {
		t.Fatal("expected ragged neighbor row to be rejected")
	}
}

// TestBoundaryTieCredit checks the distance-tie rule: two base points sit at the
// exact same distance on the k-th boundary, the deterministic top-k keeps the
// smaller id, and an engine that returns the other one still scores full recall.
func TestBoundaryTieCredit(t *testing.T) {
	// Query at origin. ids 1 and 2 are both at distance 1 (the k=2 boundary after
	// id 0 at distance 0). id 0 strictly inside, then a tie for the second slot.
	base := []float32{
		0, 0, // id 0, dist 0
		1, 0, // id 1, dist 1
		0, 1, // id 2, dist 1
		3, 0, // id 3, dist 9
	}
	query := []float32{0, 0}
	tr := Compute(base, query, 2, 2, "l2")
	// Deterministic top-2 keeps the smaller-id tie member (id 1), id 2 goes to accept.
	if tr.Neighbors[0][0] != 0 || tr.Neighbors[0][1] != 1 {
		t.Fatalf("neighbors = %v, want [0 1]", tr.Neighbors[0])
	}
	if len(tr.Accept[0]) != 1 || tr.Accept[0][0] != 2 {
		t.Fatalf("accept = %v, want [2]", tr.Accept[0])
	}
	// An engine returning {0, 2} instead of {0, 1} still gets full credit because
	// id 2 ties the boundary distance.
	if r := tr.RecallAt([]uint32{0, 2}, 0, 2); r != 1.0 {
		t.Errorf("recall with tied id = %v, want 1.0", r)
	}
	// Returning a genuine miss (id 3) scores 0.5.
	if r := tr.RecallAt([]uint32{0, 3}, 0, 2); r != 0.5 {
		t.Errorf("recall with one miss = %v, want 0.5", r)
	}
}

// TestRecallDenominatorIsK checks that returning fewer ids than k lowers recall.
func TestRecallDenominatorIsK(t *testing.T) {
	tr := &Truth{
		K:         4,
		Neighbors: [][]uint32{{1, 2, 3, 4}},
		Accept:    [][]uint32{nil},
	}
	if r := tr.RecallAt([]uint32{1, 2}, 0, 4); r != 0.5 {
		t.Errorf("recall = %v, want 0.5 (2 hits over k=4)", r)
	}
}

// TestAtKReslice checks that a stored top-K truth reslices to a smaller report k
// and pulls boundary ties into the accept set from the stored distances.
func TestAtKReslice(t *testing.T) {
	stored := &Truth{
		K:         4,
		Neighbors: [][]uint32{{10, 11, 12, 13}},
		Distances: [][]float32{{0.0, 1.0, 2.0, 2.0}}, // ids 12 and 13 tie at the k=3 boundary
	}
	at3 := stored.AtK(3)
	if at3.K != 3 || len(at3.Neighbors[0]) != 3 {
		t.Fatalf("K=%d row=%v", at3.K, at3.Neighbors[0])
	}
	if len(at3.Accept[0]) != 1 || at3.Accept[0][0] != 13 {
		t.Errorf("accept = %v, want [13]", at3.Accept[0])
	}
	// Reslicing to the full stored K is a no-op with no accept set.
	if same := stored.AtK(4); len(same.Accept) != 0 && same.Accept[0] != nil {
		t.Errorf("AtK(K) should not add accept ids")
	}
}
