package plot

import (
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
)

// JSON marshals the PlotData to the indented data-file form (doc 08 section 6.7).
// The reference lines and effort maps round-trip, so a reader can rebuild the exact
// image from the JSON alone.
func (pd PlotData) JSON() ([]byte, error) {
	return json.MarshalIndent(pd, "", "  ")
}

// WriteAll writes <plot>.svg, <plot>.json, and <plot>.csv into outDir, where
// <plot> is the plot kind. It honors the section 6.7 rule that no plot is
// published without its data file: the SVG and both data files are written
// together, and a failure to write any one is returned so a half-published plot is
// never left on disk silently. title is the SVG title.
func (pd PlotData) WriteAll(outDir, title string) error {
	if err := os.MkdirAll(outDir, 0o755); err != nil {
		return err
	}
	base := pd.Plot
	if base == "" {
		base = "plot"
	}
	data, err := pd.JSON()
	if err != nil {
		return fmt.Errorf("marshal plot data: %w", err)
	}
	files := []struct {
		name    string
		content []byte
	}{
		{base + ".svg", []byte(pd.SVG(title))},
		{base + ".json", data},
		{base + ".csv", []byte(pd.CSV())},
	}
	for _, f := range files {
		if err := os.WriteFile(filepath.Join(outDir, f.name), f.content, 0o644); err != nil {
			return fmt.Errorf("write %s: %w", f.name, err)
		}
	}
	return nil
}
