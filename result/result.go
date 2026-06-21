// Package result defines the self-describing result record every run writes and
// the writer that lands one JSON file per cell. The schema carries enough
// provenance that a number can be re-run: engine and version, bridge, dataset
// and checksum, the swept points, build cost, footprint, the seed, and the host.
// See bench spec doc 08.
package result

import (
	"encoding/json"
	"os"
	"path/filepath"
	"runtime"
	"time"

	"github.com/tamnd/vectorbench/metrics"
)

// SchemaVersionV0 is bumped on a breaking change to the V0 Record. Readers
// check it. The full V1 MeasurementRecord schema carries its own semver
// SchemaVersion constant; see schema.go and bench spec doc 08 section 1.9 for
// why the walking-skeleton Record is a deliberate subset of that target.
const SchemaVersionV0 = 1

// Point is one swept effort level: the effort params the adapter applied and the
// measured summary at that level.
type Point struct {
	Level   int             `json:"level"`
	Effort  map[string]any  `json:"effort"`
	Summary metrics.Summary `json:"summary"`
}

// Record is the result for one (engine, dataset, workload, profile) cell: the
// whole recall-vs-QPS curve plus build cost, footprint, and provenance.
type Record struct {
	Schema      int            `json:"schema"`
	RunID       string         `json:"run_id"`
	Timestamp   string         `json:"timestamp"`
	Tool        ToolInfo       `json:"tool"`
	Engine      string         `json:"engine"`
	EngineVer   string         `json:"engine_version"`
	Bridge      string         `json:"bridge"`
	Profile     string         `json:"profile"`
	Dataset     string         `json:"dataset"`
	Checksum    string         `json:"dataset_checksum"`
	Synthetic   bool           `json:"dataset_synthetic"`
	Metric      string         `json:"metric"`
	Dim         int            `json:"dim"`
	Count       int            `json:"count"`
	Queries     int            `json:"queries"`
	Workload    string         `json:"workload"`
	K           int            `json:"k"`
	Method      string         `json:"method"`
	BuildParams map[string]any `json:"build_params"`
	BuildMs     float64        `json:"build_ms"`
	IndexBytes  int64          `json:"index_bytes"`
	PeakRSSMB   float64        `json:"peak_rss_mb"`
	Seed        int64          `json:"seed"`
	Points      []Point        `json:"points"`
	Host        Host           `json:"host"`
	Notes       []string       `json:"notes"`
}

// ToolInfo identifies the harness build that produced a record.
type ToolInfo struct {
	Name    string `json:"name"`
	Version string `json:"version"`
	Commit  string `json:"commit"`
}

// Host captures the machine a record was measured on.
type Host struct {
	OS     string `json:"os"`
	Arch   string `json:"arch"`
	NumCPU int    `json:"num_cpu"`
	GoVer  string `json:"go_version"`
}

// CaptureHost reads the host facts available without shelling out.
func CaptureHost() Host {
	return Host{
		OS:     runtime.GOOS,
		Arch:   runtime.GOARCH,
		NumCPU: runtime.NumCPU(),
		GoVer:  runtime.Version(),
	}
}

// NowStamp returns an RFC3339 timestamp. It is a function so callers that must
// stay deterministic can stamp after the fact.
func NowStamp() string { return time.Now().UTC().Format(time.RFC3339) }

// Write marshals a record to dir as <engine>_<dataset>_<workload>_<profile>.json,
// indented for readability and diffability. The directory is created if absent.
func Write(dir string, r *Record) (string, error) {
	if err := os.MkdirAll(dir, 0o755); err != nil {
		return "", err
	}
	name := r.Engine + "_" + r.Dataset + "_" + r.Workload + "_" + r.Profile + ".json"
	path := filepath.Join(dir, name)
	b, err := json.MarshalIndent(r, "", "  ")
	if err != nil {
		return "", err
	}
	b = append(b, '\n')
	if err := os.WriteFile(path, b, 0o644); err != nil {
		return "", err
	}
	return path, nil
}

// Read loads every result JSON in dir.
func Read(dir string) ([]*Record, error) {
	entries, err := os.ReadDir(dir)
	if err != nil {
		return nil, err
	}
	var out []*Record
	for _, e := range entries {
		if e.IsDir() || filepath.Ext(e.Name()) != ".json" {
			continue
		}
		b, err := os.ReadFile(filepath.Join(dir, e.Name()))
		if err != nil {
			return nil, err
		}
		var r Record
		if err := json.Unmarshal(b, &r); err != nil {
			return nil, err
		}
		out = append(out, &r)
	}
	return out, nil
}
