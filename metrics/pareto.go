package metrics

import "sort"

// Point is one operating point on the accuracy-vs-speed plane: the recall and
// the QPS measured at one effort setting, with the label that produced it. The
// frontier is built from a cloud of these. See bench spec doc 06 section 2.
type Point struct {
	Label  string  `json:"label"`
	Recall float64 `json:"recall"`
	QPS    float64 `json:"qps"`
}

// Dominates reports whether a is at least as good as b on both axes and strictly
// better on at least one. A dominated point is one no rational operator would
// pick, since some other point beats it on recall and QPS at once.
func (a Point) Dominates(b Point) bool {
	if a.Recall < b.Recall || a.QPS < b.QPS {
		return false
	}
	return a.Recall > b.Recall || a.QPS > b.QPS
}

// Frontier returns the non-dominated points sorted by descending recall, the
// staircase that is the engine's true tradeoff. Dominated points are dropped
// from this set but the caller keeps the full cloud in the raw output, since
// seeing the dominated points is how a reader confirms the sweep found the knee
// rather than sampling one corner. Ties at the same (recall, QPS) collapse to
// one point.
func Frontier(cloud []Point) []Point {
	var front []Point
	for i, p := range cloud {
		dominated := false
		for j, q := range cloud {
			if i == j {
				continue
			}
			if q.Dominates(p) {
				dominated = true
				break
			}
			// An exact duplicate keeps only its first occurrence.
			if q.Recall == p.Recall && q.QPS == p.QPS && j < i {
				dominated = true
				break
			}
		}
		if !dominated {
			front = append(front, p)
		}
	}
	sort.Slice(front, func(i, j int) bool {
		if front[i].Recall != front[j].Recall {
			return front[i].Recall > front[j].Recall
		}
		return front[i].QPS > front[j].QPS
	})
	return front
}

// FrontierQuality flags a frontier that is too thin or too narrow to be read as
// a curve. A sweep that lands only a couple of non-dominated points, or never
// reaches the high-recall end, has sampled the engine rather than characterized
// it, and the report says so instead of drawing a two-point line and calling it
// a frontier. See doc 06 section 2.2.
type FrontierQuality struct {
	Points       int     `json:"points"`
	MaxRecall    float64 `json:"max_recall"`
	UnderSampled bool    `json:"under_sampled"`
	Reason       string  `json:"reason,omitempty"`
}

// AssessFrontier checks a frontier against a minimum point count and a minimum
// top recall it must reach.
func AssessFrontier(front []Point, minPoints int, minTopRecall float64) FrontierQuality {
	q := FrontierQuality{Points: len(front)}
	for _, p := range front {
		if p.Recall > q.MaxRecall {
			q.MaxRecall = p.Recall
		}
	}
	switch {
	case len(front) < minPoints:
		q.UnderSampled = true
		q.Reason = "too few non-dominated points to read as a curve"
	case q.MaxRecall < minTopRecall:
		q.UnderSampled = true
		q.Reason = "frontier never reaches the required high-recall end"
	}
	return q
}
