package dataset

import (
	"bytes"
	"encoding/binary"
	"io"
	"math"
	"os"
	"path/filepath"
	"testing"
)

// drainReader reads every row out of a RowReader into a flat slice for checking.
func drainReader(t *testing.T, rd RowReader) ([][]float32, int) {
	t.Helper()
	var rows [][]float32
	scratch := make([]float32, 0, 8)
	for {
		row, idx, err := rd.Next(scratch)
		if err == io.EOF {
			break
		}
		if err != nil {
			t.Fatalf("Next: %v", err)
		}
		if idx != len(rows) {
			t.Fatalf("row index %d, want %d", idx, len(rows))
		}
		cp := make([]float32, len(row))
		copy(cp, row)
		rows = append(rows, cp)
	}
	return rows, rd.Dim()
}

func writeTemp(t *testing.T, name string, b []byte) string {
	t.Helper()
	p := filepath.Join(t.TempDir(), name)
	if err := os.WriteFile(p, b, 0o644); err != nil {
		t.Fatal(err)
	}
	return p
}

func TestFvecsRoundTrip(t *testing.T) {
	want := [][]float32{{1, 2, 3}, {4, 5, 6}}
	var buf bytes.Buffer
	for _, row := range want {
		binary.Write(&buf, binary.LittleEndian, int32(len(row)))
		for _, v := range row {
			binary.Write(&buf, binary.LittleEndian, math.Float32bits(v))
		}
	}
	rd, err := OpenRowReader(writeTemp(t, "x.fvecs", buf.Bytes()))
	if err != nil {
		t.Fatal(err)
	}
	defer rd.Close()
	got, dim := drainReader(t, rd)
	if dim != 3 || len(got) != 2 {
		t.Fatalf("dim=%d rows=%d", dim, len(got))
	}
	for i := range want {
		for j := range want[i] {
			if got[i][j] != want[i][j] {
				t.Errorf("row %d col %d: got %v want %v", i, j, got[i][j], want[i][j])
			}
		}
	}
}

func TestBvecsRoundTrip(t *testing.T) {
	want := [][]byte{{10, 20, 30, 40}, {50, 60, 70, 80}}
	var buf bytes.Buffer
	for _, row := range want {
		binary.Write(&buf, binary.LittleEndian, int32(len(row)))
		buf.Write(row)
	}
	rd, err := OpenRowReader(writeTemp(t, "x.bvecs", buf.Bytes()))
	if err != nil {
		t.Fatal(err)
	}
	defer rd.Close()
	got, dim := drainReader(t, rd)
	if dim != 4 || len(got) != 2 {
		t.Fatalf("dim=%d rows=%d", dim, len(got))
	}
	if got[1][3] != 80 {
		t.Errorf("got %v want 80", got[1][3])
	}
}

func TestBigAnnFamily(t *testing.T) {
	cases := []struct {
		suffix string
		write  func(buf *bytes.Buffer, v float32)
	}{
		{"fbin", func(b *bytes.Buffer, v float32) { binary.Write(b, binary.LittleEndian, math.Float32bits(v)) }},
		{"u8bin", func(b *bytes.Buffer, v float32) { b.WriteByte(byte(v)) }},
		{"i8bin", func(b *bytes.Buffer, v float32) { b.WriteByte(byte(int8(v))) }},
		{"ibin", func(b *bytes.Buffer, v float32) { binary.Write(b, binary.LittleEndian, uint32(int32(v))) }},
	}
	for _, tc := range cases {
		t.Run(tc.suffix, func(t *testing.T) {
			rows := [][]float32{{1, 2, 3}, {-4, 5, 6}}
			if tc.suffix == "u8bin" {
				rows[1][0] = 4 // unsigned, no negatives
			}
			var buf bytes.Buffer
			binary.Write(&buf, binary.LittleEndian, uint32(len(rows)))
			binary.Write(&buf, binary.LittleEndian, uint32(len(rows[0])))
			for _, row := range rows {
				for _, v := range row {
					tc.write(&buf, v)
				}
			}
			rd, err := OpenRowReader(writeTemp(t, "x."+tc.suffix, buf.Bytes()))
			if err != nil {
				t.Fatal(err)
			}
			defer rd.Close()
			got, dim := drainReader(t, rd)
			if dim != 3 || len(got) != 2 {
				t.Fatalf("dim=%d rows=%d", dim, len(got))
			}
			for i := range rows {
				for j := range rows[i] {
					if got[i][j] != rows[i][j] {
						t.Errorf("%s row %d col %d: got %v want %v", tc.suffix, i, j, got[i][j], rows[i][j])
					}
				}
			}
		})
	}
}

func TestNpyFloat32(t *testing.T) {
	rows := [][]float32{{1.5, 2.5}, {3.5, 4.5}, {5.5, 6.5}}
	header := "{'descr': '<f4', 'fortran_order': False, 'shape': (3, 2), }"
	rd, err := OpenRowReader(writeTemp(t, "x.npy", buildNpy(header, func(b *bytes.Buffer) {
		for _, row := range rows {
			for _, v := range row {
				binary.Write(b, binary.LittleEndian, math.Float32bits(v))
			}
		}
	})))
	if err != nil {
		t.Fatal(err)
	}
	defer rd.Close()
	got, dim := drainReader(t, rd)
	if dim != 2 || len(got) != 3 {
		t.Fatalf("dim=%d rows=%d", dim, len(got))
	}
	if got[2][1] != 6.5 {
		t.Errorf("got %v want 6.5", got[2][1])
	}
}

func TestNpyFloat64(t *testing.T) {
	header := "{'descr': '<f8', 'fortran_order': False, 'shape': (1, 2), }"
	rd, err := OpenRowReader(writeTemp(t, "x.npy", buildNpy(header, func(b *bytes.Buffer) {
		binary.Write(b, binary.LittleEndian, math.Float64bits(1.25))
		binary.Write(b, binary.LittleEndian, math.Float64bits(2.75))
	})))
	if err != nil {
		t.Fatal(err)
	}
	defer rd.Close()
	got, _ := drainReader(t, rd)
	if got[0][0] != 1.25 || got[0][1] != 2.75 {
		t.Errorf("got %v", got[0])
	}
}

func TestNpyRejectsFortran(t *testing.T) {
	header := "{'descr': '<f4', 'fortran_order': True, 'shape': (2, 2), }"
	_, err := OpenRowReader(writeTemp(t, "x.npy", buildNpy(header, func(b *bytes.Buffer) {
		for i := 0; i < 4; i++ {
			binary.Write(b, binary.LittleEndian, math.Float32bits(float32(i)))
		}
	})))
	if err == nil {
		t.Fatal("expected fortran_order to be rejected")
	}
}

// buildNpy assembles a v1.0 .npy file: magic, version, padded header, body.
func buildNpy(header string, body func(*bytes.Buffer)) []byte {
	var out bytes.Buffer
	out.WriteString("\x93NUMPY")
	out.WriteByte(1)
	out.WriteByte(0)
	// pad header so total preamble is a multiple of 64
	pre := 6 + 2 + 2 + len(header) + 1 // +1 for trailing newline
	pad := (64 - pre%64) % 64
	h := header + string(bytes.Repeat([]byte(" "), pad)) + "\n"
	binary.Write(&out, binary.LittleEndian, uint16(len(h)))
	out.WriteString(h)
	body(&out)
	return out.Bytes()
}

func TestRaggedFvecsFails(t *testing.T) {
	var buf bytes.Buffer
	binary.Write(&buf, binary.LittleEndian, int32(3))
	for i := 0; i < 3; i++ {
		binary.Write(&buf, binary.LittleEndian, math.Float32bits(1))
	}
	binary.Write(&buf, binary.LittleEndian, int32(2)) // changed dim
	for i := 0; i < 2; i++ {
		binary.Write(&buf, binary.LittleEndian, math.Float32bits(1))
	}
	rd, err := OpenRowReader(writeTemp(t, "x.fvecs", buf.Bytes()))
	if err != nil {
		t.Fatal(err)
	}
	defer rd.Close()
	scratch := make([]float32, 0, 8)
	rd.Next(scratch)
	if _, _, err := rd.Next(scratch); err == nil {
		t.Fatal("expected ragged dim to fail")
	}
}

func TestTruncatedBinFails(t *testing.T) {
	var buf bytes.Buffer
	binary.Write(&buf, binary.LittleEndian, uint32(2)) // claims 2 rows
	binary.Write(&buf, binary.LittleEndian, uint32(3))
	for i := 0; i < 3; i++ { // only one row of data
		binary.Write(&buf, binary.LittleEndian, math.Float32bits(1))
	}
	rd, err := OpenRowReader(writeTemp(t, "x.fbin", buf.Bytes()))
	if err != nil {
		t.Fatal(err)
	}
	defer rd.Close()
	scratch := make([]float32, 0, 8)
	rd.Next(scratch)
	if _, _, err := rd.Next(scratch); err == nil {
		t.Fatal("expected truncated file to fail")
	}
}

func TestReadCSR(t *testing.T) {
	// 3x4 matrix, rows: [0:1.0, 2:2.0], [1:3.0], []
	nrow, ncol, nnz := 3, 4, 3
	indptr := []int64{0, 2, 3, 3}
	indices := []int32{0, 2, 1}
	data := []float32{1.0, 2.0, 3.0}
	var buf bytes.Buffer
	binary.Write(&buf, binary.LittleEndian, int64(nrow))
	binary.Write(&buf, binary.LittleEndian, int64(ncol))
	binary.Write(&buf, binary.LittleEndian, int64(nnz))
	for _, v := range indptr {
		binary.Write(&buf, binary.LittleEndian, v)
	}
	for _, v := range indices {
		binary.Write(&buf, binary.LittleEndian, v)
	}
	for _, v := range data {
		binary.Write(&buf, binary.LittleEndian, math.Float32bits(v))
	}
	m, err := ReadCSR(&buf)
	if err != nil {
		t.Fatal(err)
	}
	if m.NRow != 3 || m.NCol != 4 || m.NNZ != 3 {
		t.Fatalf("dims nrow=%d ncol=%d nnz=%d", m.NRow, m.NCol, m.NNZ)
	}
	r0 := m.Row(0)
	if len(r0.Indices) != 2 || r0.Indices[1] != 2 || r0.Values[1] != 2.0 {
		t.Errorf("row 0 = %+v", r0)
	}
	if len(m.Row(2).Indices) != 0 {
		t.Errorf("row 2 should be empty")
	}
}

func TestSparseDotAndJaccard(t *testing.T) {
	a := SparseRow{Indices: []int32{0, 2, 5}, Values: []float32{1, 2, 3}}
	b := SparseRow{Indices: []int32{2, 3, 5}, Values: []float32{4, 5, 6}}
	if got := SparseDot(a, b); got != 2*4+3*6 {
		t.Errorf("dot = %v want %v", got, 2*4+3*6)
	}
	// intersection {2,5} = 2, union {0,2,3,5} = 4
	if got := SparseJaccard(a, b); got != 0.5 {
		t.Errorf("jaccard = %v want 0.5", got)
	}
}

func TestCSRRejectsUnsorted(t *testing.T) {
	var buf bytes.Buffer
	binary.Write(&buf, binary.LittleEndian, int64(1))
	binary.Write(&buf, binary.LittleEndian, int64(4))
	binary.Write(&buf, binary.LittleEndian, int64(2))
	for _, v := range []int64{0, 2} {
		binary.Write(&buf, binary.LittleEndian, v)
	}
	for _, v := range []int32{2, 1} { // descending, invalid
		binary.Write(&buf, binary.LittleEndian, v)
	}
	for _, v := range []float32{1, 1} {
		binary.Write(&buf, binary.LittleEndian, math.Float32bits(v))
	}
	if _, err := ReadCSR(&buf); err == nil {
		t.Fatal("expected unsorted columns to fail")
	}
}
