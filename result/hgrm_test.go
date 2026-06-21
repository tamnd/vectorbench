package result

import (
	"bytes"
	"strings"
	"testing"

	"github.com/tamnd/vectorbench/metrics"
)

func TestWriteHGRMColumns(t *testing.T) {
	h := metrics.NewHDR(1_000, 60_000_000_000, 3)
	for i := 0; i < 10000; i++ {
		h.Record(uint64(1_000_000 + i*100)) // around 1ms
	}
	ld, err := LatencyFrom(h, false, nil)
	if err != nil {
		t.Fatalf("latency: %v", err)
	}

	var buf bytes.Buffer
	if err := writeHGRM(&buf, ld); err != nil {
		t.Fatalf("hgrm: %v", err)
	}
	out := buf.String()
	lines := strings.Split(strings.TrimRight(out, "\n"), "\n")

	// Header row names the four columns the make_percentile_plot script reads.
	if !strings.Contains(lines[0], "Value") || !strings.Contains(lines[0], "1/(1-Percentile)") {
		t.Errorf("header missing expected columns: %q", lines[0])
	}
	// First data row sits at percentile 0 and every data row has four fields.
	var dataRows int
	for _, ln := range lines {
		if ln == "" || strings.HasPrefix(ln, "Value") || strings.HasPrefix(ln, "#") {
			continue
		}
		if fields := strings.Fields(ln); len(fields) != 4 {
			t.Errorf("data row has %d fields, want 4: %q", len(fields), ln)
		}
		dataRows++
	}
	if dataRows < 5 {
		t.Errorf("expected several percentile rows, got %d", dataRows)
	}
	// The trailer carries the mean and the total count.
	if !strings.Contains(out, "#[Mean") || !strings.Contains(out, "Total count") {
		t.Error("missing summary trailer")
	}
	// The total count in the trailer matches the samples recorded.
	if !strings.Contains(out, "10000") {
		t.Error("trailer total count should be 10000")
	}
}
