package metrics

import "testing"

func TestRecall(t *testing.T) {
	cases := []struct {
		name  string
		got   []uint32
		truth []uint32
		k     int
		want  float64
	}{
		{"perfect", []uint32{1, 2, 3}, []uint32{1, 2, 3}, 3, 1.0},
		{"half", []uint32{1, 2, 9, 8}, []uint32{1, 2, 3, 4}, 4, 0.5},
		{"none", []uint32{7, 8, 9}, []uint32{1, 2, 3}, 3, 0.0},
		{"order does not matter", []uint32{3, 1, 2}, []uint32{1, 2, 3}, 3, 1.0},
		{"truncates got past k", []uint32{1, 2, 3, 4, 5}, []uint32{1, 2, 3}, 3, 1.0},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			if r := Recall(c.got, c.truth, c.k); r != c.want {
				t.Fatalf("Recall=%v want %v", r, c.want)
			}
		})
	}
}

func TestMeanRecall(t *testing.T) {
	got := [][]uint32{{1, 2}, {3, 9}}
	truth := [][]uint32{{1, 2}, {3, 4}}
	if r := MeanRecall(got, truth, 2); r != 0.75 {
		t.Fatalf("MeanRecall=%v want 0.75", r)
	}
}

func TestSummaryFromQPS(t *testing.T) {
	h := NewHistogram(3)
	for i := 0; i < 1000; i++ {
		h.Record(1_000_000) // 1ms each
	}
	// 1000 queries in 1 second of wall time = 1000 QPS.
	s := SummaryFrom(h, 0.95, 1000, 1_000_000_000, 1, "closed")
	if s.QPS < 999 || s.QPS > 1001 {
		t.Errorf("QPS=%v want ~1000", s.QPS)
	}
	if s.Recall != 0.95 {
		t.Errorf("Recall=%v want 0.95", s.Recall)
	}
	if s.P50ms < 0.9 || s.P50ms > 1.2 {
		t.Errorf("p50=%vms want ~1ms", s.P50ms)
	}
}
