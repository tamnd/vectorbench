package annh5_test

import (
	"math"
	"path/filepath"
	"testing"

	"github.com/tamnd/vectorbench/dataset"
	"github.com/tamnd/vectorbench/interop/annh5"
)

// TestWriteReadsBackThroughDatasetParser writes a file with one attribute of each
// supported scalar type and the three ann-benchmarks datasets, then reads it back
// with the dataset package's HDF5 parser, the same parser that opens real
// ann-benchmarks files. A file that does not round-trip here would not open in
// h5py either.
func TestWriteReadsBackThroughDatasetParser(t *testing.T) {
	dir := t.TempDir()
	path := filepath.Join(dir, "out.hdf5")

	attrs := map[string]any{
		"algo":             "vec",
		"distance":         "angular",
		"count":            int64(10),
		"run_count":        int64(3),
		"batch_mode":       false,
		"best_search_time": 0.002,
		"index_size":       128.5,
		"build_time":       12.25,
	}
	times := []float32{0.001, 0.002, 0.0015, 0.003}
	neighbors := []int32{
		1, 2, 3,
		4, 5, -1,
	}
	distances := []float32{
		0.1, 0.2, 0.3,
		0.4, 0.5, float32(math.Inf(1)),
	}
	datasets := []annh5.Dataset{
		{Name: "times", Shape: []int{len(times)}, Kind: annh5.F32, F32: times},
		{Name: "neighbors", Shape: []int{2, 3}, Kind: annh5.I32, I32: neighbors},
		{Name: "distances", Shape: []int{2, 3}, Kind: annh5.F32, F32: distances},
	}

	if err := annh5.Write(path, attrs, datasets); err != nil {
		t.Fatalf("write: %v", err)
	}

	f, err := dataset.OpenResultHDF5(path)
	if err != nil {
		t.Fatalf("open: %v", err)
	}

	if s, ok := f.StringAttr("algo"); !ok || s != "vec" {
		t.Errorf("algo attr = %q, %v; want vec", s, ok)
	}
	if s, ok := f.StringAttr("distance"); !ok || s != "angular" {
		t.Errorf("distance attr = %q, %v; want angular", s, ok)
	}
	if v, ok := f.NumberAttr("count"); !ok || v != 10 {
		t.Errorf("count attr = %v, %v; want 10", v, ok)
	}
	if v, ok := f.NumberAttr("run_count"); !ok || v != 3 {
		t.Errorf("run_count attr = %v, %v; want 3", v, ok)
	}
	if v, ok := f.NumberAttr("batch_mode"); !ok || v != 0 {
		t.Errorf("batch_mode attr = %v, %v; want 0", v, ok)
	}
	if v, ok := f.NumberAttr("best_search_time"); !ok || math.Abs(v-0.002) > 1e-9 {
		t.Errorf("best_search_time attr = %v, %v; want 0.002", v, ok)
	}
	if v, ok := f.NumberAttr("index_size"); !ok || math.Abs(v-128.5) > 1e-9 {
		t.Errorf("index_size attr = %v, %v; want 128.5", v, ok)
	}
	if v, ok := f.NumberAttr("build_time"); !ok || math.Abs(v-12.25) > 1e-9 {
		t.Errorf("build_time attr = %v, %v; want 12.25", v, ok)
	}

	gotTimes, err := f.Float32Vector("times")
	if err != nil {
		t.Fatalf("times: %v", err)
	}
	if len(gotTimes) != len(times) {
		t.Fatalf("times len = %d, want %d", len(gotTimes), len(times))
	}
	for i := range times {
		if math.Abs(float64(gotTimes[i]-times[i])) > 1e-9 {
			t.Errorf("times[%d] = %v, want %v", i, gotTimes[i], times[i])
		}
	}

	gotN, err := f.Int32Matrix("neighbors")
	if err != nil {
		t.Fatalf("neighbors: %v", err)
	}
	wantN := [][]int32{{1, 2, 3}, {4, 5, -1}}
	for r := range wantN {
		for c := range wantN[r] {
			if gotN[r][c] != wantN[r][c] {
				t.Errorf("neighbors[%d][%d] = %d, want %d", r, c, gotN[r][c], wantN[r][c])
			}
		}
	}

	gotD, _, cols, err := f.Float32Matrix("distances")
	if err != nil {
		t.Fatalf("distances: %v", err)
	}
	if cols != 3 {
		t.Fatalf("distances cols = %d, want 3", cols)
	}
	if math.Abs(float64(gotD[0])-0.1) > 1e-6 {
		t.Errorf("distances[0] = %v, want 0.1", gotD[0])
	}
	if !math.IsInf(float64(gotD[5]), 1) {
		t.Errorf("distances[5] = %v, want +inf", gotD[5])
	}
}
