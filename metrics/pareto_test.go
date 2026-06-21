package metrics

import "testing"

func TestFrontierDropsDominated(t *testing.T) {
	cloud := []Point{
		{Label: "a", Recall: 0.80, QPS: 10000},
		{Label: "b", Recall: 0.90, QPS: 6000},
		{Label: "c", Recall: 0.95, QPS: 3000},
		{Label: "dominated", Recall: 0.85, QPS: 4000}, // below b on both axes
		{Label: "also-dominated", Recall: 0.70, QPS: 5000},
	}
	front := Frontier(cloud)
	got := map[string]bool{}
	for _, p := range front {
		got[p.Label] = true
	}
	if got["dominated"] || got["also-dominated"] {
		t.Errorf("dominated point survived: %v", got)
	}
	for _, want := range []string{"a", "b", "c"} {
		if !got[want] {
			t.Errorf("non-dominated point %q dropped", want)
		}
	}
	// Sorted by descending recall.
	for i := 1; i < len(front); i++ {
		if front[i-1].Recall < front[i].Recall {
			t.Errorf("frontier not sorted by descending recall: %v", front)
		}
	}
}

func TestDominates(t *testing.T) {
	a := Point{Recall: 0.9, QPS: 1000}
	b := Point{Recall: 0.8, QPS: 900}
	if !a.Dominates(b) {
		t.Error("a should dominate b")
	}
	if b.Dominates(a) {
		t.Error("b should not dominate a")
	}
	// Equal points do not dominate each other.
	if a.Dominates(a) {
		t.Error("a point should not dominate itself")
	}
	// Better on one axis, worse on the other: neither dominates.
	c := Point{Recall: 0.95, QPS: 500}
	if a.Dominates(c) || c.Dominates(a) {
		t.Error("crossing points must not dominate")
	}
}

func TestAssessFrontierUnderSampled(t *testing.T) {
	thin := []Point{{Recall: 0.7, QPS: 9000}, {Recall: 0.8, QPS: 5000}}
	q := AssessFrontier(thin, 5, 0.99)
	if !q.UnderSampled {
		t.Error("a two-point frontier should be flagged under-sampled")
	}

	narrow := []Point{
		{Recall: 0.50, QPS: 9000}, {Recall: 0.60, QPS: 8000},
		{Recall: 0.70, QPS: 7000}, {Recall: 0.80, QPS: 6000},
		{Recall: 0.85, QPS: 5000},
	}
	q = AssessFrontier(narrow, 5, 0.99)
	if !q.UnderSampled || q.MaxRecall != 0.85 {
		t.Errorf("frontier that never reaches 0.99 should be flagged: %+v", q)
	}

	good := append(narrow, Point{Recall: 0.99, QPS: 2000})
	q = AssessFrontier(good, 5, 0.99)
	if q.UnderSampled {
		t.Errorf("a wide six-point frontier should pass: %+v", q)
	}
}
