package groundtruth

import "testing"

// A tiny hand-checkable set: four base points on a line, one query. Brute force
// must return them ordered by distance.
func TestComputeL2(t *testing.T) {
	base := []float32{
		0, 0,
		1, 0,
		5, 0,
		10, 0,
	}
	query := []float32{2, 0}
	tr := Compute(base, query, 2, 3, "l2")
	if tr.K != 3 {
		t.Fatalf("K=%d want 3", tr.K)
	}
	got := tr.Neighbors[0]
	// distances from (2,0): id1=1, id0=4, id2=9, id3=64 -> top3 is 1,0,2.
	want := []uint32{1, 0, 2}
	for i := range want {
		if got[i] != want[i] {
			t.Fatalf("neighbor %d = %d, want %d (full %v)", i, got[i], want[i], got)
		}
	}
}

func TestComputeIP(t *testing.T) {
	// Inner product ranks by descending dot. Query (1,0) favors larger x.
	base := []float32{
		1, 0,
		3, 0,
		2, 0,
	}
	query := []float32{1, 0}
	tr := Compute(base, query, 2, 2, "ip")
	want := []uint32{1, 2} // dots 3, 2
	for i := range want {
		if tr.Neighbors[0][i] != want[i] {
			t.Fatalf("neighbor %d = %d, want %d", i, tr.Neighbors[0][i], want[i])
		}
	}
}

func TestEqual(t *testing.T) {
	base := []float32{0, 0, 1, 1, 2, 2, 3, 3}
	query := []float32{0, 0, 3, 3}
	a := Compute(base, query, 2, 2, "l2")
	b := Compute(base, query, 2, 2, "l2")
	if !a.Equal(b) {
		t.Fatal("two identical brute-force runs disagree")
	}
}
