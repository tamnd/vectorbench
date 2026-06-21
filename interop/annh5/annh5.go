// Package annh5 writes the small subset of HDF5 that ann-benchmarks result files
// use: a root group carrying scalar attributes and a few contiguous datasets.
// It is a writer, not a general HDF5 library; it emits old-style symbol-table
// groups, version 1 object headers, contiguous uncompressed data layout, and
// scalar fixed-length-string, integer, and IEEE float attributes. That is exactly
// what ann_benchmarks/results.py produces and reads, so a file written here opens
// in h5py and plots in the published ann-benchmarks tooling unchanged. Reading is
// handled by the full HDF5 parser in the dataset package, which already decodes
// the chunked, gzipped, h5py-written files ann-benchmarks ships. No cgo. See bench
// spec doc 08 section 4.
package annh5

import (
	"fmt"
	"sort"
)

// Kind is a dataset element type. ann-benchmarks result files use float32 for the
// times and distances datasets and int32 for the neighbors dataset.
type Kind int

const (
	// F32 is IEEE single-precision float, stored little-endian.
	F32 Kind = iota
	// I32 is a signed 32-bit integer, stored little-endian.
	I32
)

// Dataset is one named array written into the file as a contiguous block. Shape
// is row-major; F32 or I32 holds the flattened data depending on Kind, and its
// length must equal the product of Shape.
type Dataset struct {
	Name  string
	Shape []int
	Kind  Kind
	F32   []float32
	I32   []int32
}

func (d Dataset) elemSize() int {
	if d.Kind == I32 {
		return 4
	}
	return 4
}

func (d Dataset) count() int {
	n := 1
	for _, s := range d.Shape {
		n *= s
	}
	return n
}

func (d Dataset) validate() error {
	n := d.count()
	switch d.Kind {
	case F32:
		if len(d.F32) != n {
			return fmt.Errorf("annh5: dataset %q has %d float32 values, shape %v wants %d", d.Name, len(d.F32), d.Shape, n)
		}
	case I32:
		if len(d.I32) != n {
			return fmt.Errorf("annh5: dataset %q has %d int32 values, shape %v wants %d", d.Name, len(d.I32), d.Shape, n)
		}
	default:
		return fmt.Errorf("annh5: dataset %q has unknown kind %d", d.Name, d.Kind)
	}
	return nil
}

// sortDatasets returns the datasets ordered by name, the order their symbol-table
// entries and heap names must take for a valid group B-tree.
func sortDatasets(in []Dataset) []Dataset {
	out := append([]Dataset(nil), in...)
	sort.Slice(out, func(i, j int) bool { return out[i].Name < out[j].Name })
	return out
}
