package dataset

import (
	"math"
	"testing"
)

// The four fixtures hold the same logical content but exercise different
// container encodings: superblock v0 with a contiguous layout, superblock v0
// with a chunked gzip+shuffle layout, and the v2/v3 "latest" superblock in
// both contiguous and chunked forms. The reader must produce identical numbers
// from all of them.
var hdf5Fixtures = []string{
	"testdata/ann_contig.hdf5",
	"testdata/ann_gzip.hdf5",
	"testdata/ann_latest.hdf5",
	"testdata/ann_latest_gzip.hdf5",
}

var wantTrain = []float32{
	0.0, 0.5, 1.0, 1.5,
	2.0, 2.5, 3.0, 3.5,
	4.0, 4.5, 5.0, 5.5,
	6.0, 6.5, 7.0, 7.5,
	8.0, 8.5, 9.0, 9.5,
}

var wantTest = []float32{
	1.0, 2.0, 3.0, 4.0,
	5.0, 6.0, 7.0, 8.0,
}

var wantNeighbors = [][]uint32{{0, 2, 1}, {3, 4, 0}}

var wantDistances = [][]float32{
	{0.0, 0.5, 1.0},
	{0.1, 0.2, 0.3},
}

func eqF32(a, b []float32, eps float32) bool {
	if len(a) != len(b) {
		return false
	}
	for i := range a {
		if float32(math.Abs(float64(a[i]-b[i]))) > eps {
			return false
		}
	}
	return true
}

func TestLoadHDF5AllFixtures(t *testing.T) {
	for _, path := range hdf5Fixtures {
		t.Run(path, func(t *testing.T) {
			d, neighbors, dists, err := LoadHDF5("fixture", path)
			if err != nil {
				t.Fatal(err)
			}
			if d.Dim != 4 || d.Count != 5 || d.Queries != 2 {
				t.Fatalf("shape: dim=%d count=%d queries=%d", d.Dim, d.Count, d.Queries)
			}
			if d.Metric != "l2" {
				t.Errorf("metric = %q, want l2 (euclidean)", d.Metric)
			}
			if !eqF32(d.Base, wantTrain, 1e-6) {
				t.Errorf("base = %v, want %v", d.Base, wantTrain)
			}
			if !eqF32(d.Query, wantTest, 1e-6) {
				t.Errorf("query = %v, want %v", d.Query, wantTest)
			}
			if len(neighbors) != 2 {
				t.Fatalf("neighbors rows = %d", len(neighbors))
			}
			for r := range wantNeighbors {
				for c := range wantNeighbors[r] {
					if neighbors[r][c] != wantNeighbors[r][c] {
						t.Errorf("neighbors[%d][%d] = %d, want %d", r, c, neighbors[r][c], wantNeighbors[r][c])
					}
				}
			}
			if len(dists) != 2 {
				t.Fatalf("distances rows = %d", len(dists))
			}
			for r := range wantDistances {
				if !eqF32(dists[r], wantDistances[r], 1e-6) {
					t.Errorf("distances[%d] = %v, want %v", r, dists[r], wantDistances[r])
				}
			}
		})
	}
}

func TestHDF5AttrDistance(t *testing.T) {
	h, err := openHDF5("testdata/ann_contig.hdf5")
	if err != nil {
		t.Fatal(err)
	}
	got, ok := h.Attr("distance")
	if !ok || got != "euclidean" {
		t.Errorf("distance attr = %q (ok=%v), want euclidean", got, ok)
	}
}
