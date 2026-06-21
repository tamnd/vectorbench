package result

import (
	"fmt"
	"io"
	"os"
	"strings"
)

// hgrmScaleMS scales the histogram's nanosecond values to milliseconds for the
// exported .hgrm, the unit the HdrHistogram latency-by-percentile plots use.
const hgrmScaleMS = 1.0 / 1e6

// WriteHGRM writes the percentile-distribution text companion for a record's
// latency histogram to path, the format the HdrHistogram gnuplot tooling and Gil
// Tene's web plotter read. This is an export, not the storage format (the HDRBlob
// is): emitting .hgrm drops a vectorbench latency distribution straight into the
// standard latency-by-percentile plot with no vectorbench-specific tooling. The
// four columns are value (milliseconds), percentile (fraction), the total count
// up to that value, and 1/(1-percentile), the column the make_percentile_plot
// script keys on for the logarithmic percentile axis. See bench spec doc 08
// section 3.4.
func WriteHGRM(path string, ld LatencyDistribution) error {
	f, err := os.Create(path)
	if err != nil {
		return err
	}
	defer f.Close()
	return writeHGRM(f, ld)
}

func writeHGRM(w io.Writer, ld LatencyDistribution) error {
	hh, err := DecodeHDR(ld.HDR)
	if err != nil {
		return err
	}
	var b strings.Builder
	fmt.Fprintf(&b, "%12s %14s %10s %14s\n\n", "Value", "Percentile", "TotalCount", "1/(1-Percentile)")
	// Five ticks per halving of the distance to 100% is the HdrHistogram default
	// resolution for this plot.
	for _, br := range hh.CumulativeDistributionWithTicks(5) {
		frac := br.Quantile / 100.0
		value := float64(br.ValueAt) * hgrmScaleMS
		var inv float64
		if frac < 1.0 {
			inv = 1.0 / (1.0 - frac)
		} else {
			inv = float64(hh.TotalCount() + 1) // the 100th percentile row, the plot's right edge
		}
		fmt.Fprintf(&b, "%12.3f %14.9f %10d %14.2f\n", value, frac, br.Count, inv)
	}
	// The trailer carries the summary stats the HdrHistogram tools print and ignore
	// for the plot but humans read, all scaled to milliseconds.
	fmt.Fprintf(&b, "#[Mean    = %14.3f, StdDeviation   = %14.3f]\n", hh.Mean()*hgrmScaleMS, hh.StdDev()*hgrmScaleMS)
	fmt.Fprintf(&b, "#[Max     = %14.3f, Total count    = %14d]\n", float64(hh.Max())*hgrmScaleMS, hh.TotalCount())
	_, err = io.WriteString(w, b.String())
	return err
}
