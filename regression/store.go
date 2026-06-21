// Package regression stores historical vectorbench runs and diffs a new run
// against a stored baseline. A benchmark suite that only ever shows the latest
// numbers cannot catch a regression, so the history store keeps past results and
// the diff aligns a candidate curve against a baseline curve on a shared recall
// grid. This package owns the data the gate reads, not the gate policy itself:
// the tolerances, the statistical-significance band, and the recall_reachable
// hard fail live in bench spec doc 10 and consume the RegressionDiff produced
// here. See bench spec doc 08 section 8.
package regression

import (
	"fmt"
	"os"
	"path/filepath"
	"sort"
	"strings"

	"github.com/tamnd/vectorbench/result"
)

// Key identifies a stored run by the dimensions that make two runs comparable.
// Pinning on both vectorbench_sha and engine_version is the point: a number
// changed because the harness changed or because the engine changed, and the key
// lets the diff attribute the change to one or the other. A run where
// vectorbench_sha moved but engine_version did not is a measurement-methodology
// change; one where engine_version moved is a real engine regression.
//
// EngineVersion is carried on the Key explicitly because RunResult does not hold
// a per-engine version field at the run level (a run can cover several engines).
// The caller threads the engine version in from the curve or build context.
type Key struct {
	DatasetID      string
	WorkloadID     string
	EngineID       string
	VectorbenchSHA string
	EngineVersion  string
}

// dir returns the key's subtree relative to the store root,
// history/{dataset_id}/{workload_id}/{engine_id}. The run-specific leaf
// ({vectorbench_sha}_{engine_version}_{run_id}) is added by runDir.
func (k Key) dir() string {
	return filepath.Join("history", enc(k.DatasetID), enc(k.WorkloadID), enc(k.EngineID))
}

// leafPrefix is the {vectorbench_sha}_{engine_version}_ prefix shared by every
// run stored under this key. The run_id completes the leaf name.
func (k Key) leafPrefix() string {
	return enc(k.VectorbenchSHA) + "_" + enc(k.EngineVersion) + "_"
}

// runDir returns the full leaf directory for one run under this key.
func (k Key) runDir(runID string) string {
	return filepath.Join(k.dir(), k.leafPrefix()+enc(runID))
}

// enc makes one path segment safe and reversible. A vectorbench_sha is hex and an
// engine_version like "vec 0.8.0" carries a space and dots that are fine in a path
// but the underscore is the field separator in the leaf name, so an underscore in
// a value is escaped to keep the three fields splittable again.
func enc(s string) string {
	if s == "" {
		return "-"
	}
	s = strings.ReplaceAll(s, "%", "%25")
	s = strings.ReplaceAll(s, "_", "%5F")
	s = strings.ReplaceAll(s, "/", "%2F")
	s = strings.ReplaceAll(s, " ", "%20")
	return s
}

// dec reverses enc.
func dec(s string) string {
	if s == "-" {
		return ""
	}
	s = strings.ReplaceAll(s, "%20", " ")
	s = strings.ReplaceAll(s, "%2F", "/")
	s = strings.ReplaceAll(s, "%5F", "_")
	s = strings.ReplaceAll(s, "%25", "%")
	return s
}

// Store is a history rooted at a directory. The layout is
// history/{dataset_id}/{workload_id}/{engine_id}/{vectorbench_sha}_{engine_version}_{run_id}/
// with summary.json and an optional records.jsonl in each run leaf.
type Store struct {
	root string
}

// Open returns a Store rooted at root. The directory is created on first Put, so
// Open never touches the filesystem.
func Open(root string) *Store {
	return &Store{root: root}
}

// Put writes a run's summary.json under the key derived from r and engineVersion.
// recordsPath, when not empty, names a records.jsonl to copy into the run leaf;
// when empty, only the summary is stored. Put is honest about what it keeps: it
// writes the summary it is given and copies records only when handed a path, it
// does not regenerate records from the summary.
//
// The key's engine fields come from the matching BuildResult in r plus the
// caller-supplied engineVersion, since RunResult has no run-level engine id.
func (s *Store) Put(r *result.RunResult, engineID, engineVersion, recordsPath string) error {
	datasetID, workloadID := datasetWorkloadFor(r, engineID)
	key := Key{
		DatasetID:      datasetID,
		WorkloadID:     workloadID,
		EngineID:       engineID,
		VectorbenchSHA: r.VectorbenchSHA,
		EngineVersion:  engineVersion,
	}
	leaf := filepath.Join(s.root, key.runDir(r.RunID))
	if err := os.MkdirAll(leaf, 0o755); err != nil {
		return err
	}
	if err := result.WriteSummary(filepath.Join(leaf, "summary.json"), r); err != nil {
		return err
	}
	if recordsPath != "" {
		if err := copyFile(recordsPath, filepath.Join(leaf, "records.jsonl")); err != nil {
			return err
		}
	}
	return nil
}

// datasetWorkloadFor reads the dataset and workload for engineID out of r's
// builds, falling back to the first curve and then to empty strings. A run leaf
// is keyed by one (dataset, workload, engine), so the store needs the dataset and
// workload that go with the engine being stored.
func datasetWorkloadFor(r *result.RunResult, engineID string) (dataset, workload string) {
	for _, b := range r.Builds {
		if b.EngineID == engineID {
			return b.DatasetID, b.WorkloadID
		}
	}
	for _, c := range r.Curves {
		if c.EngineID == engineID {
			return c.DatasetID, c.WorkloadID
		}
	}
	return "", ""
}

// List returns the run_ids stored under key, newest first. UUIDv7 run ids are
// time-ordered, so a descending string sort lists them newest first; ids that are
// not UUIDv7 still sort deterministically, just not by time.
func (s *Store) List(key Key) ([]string, error) {
	dir := filepath.Join(s.root, key.dir())
	ents, err := os.ReadDir(dir)
	if err != nil {
		if os.IsNotExist(err) {
			return nil, nil
		}
		return nil, err
	}
	prefix := key.leafPrefix()
	var runIDs []string
	for _, e := range ents {
		if !e.IsDir() {
			continue
		}
		name := e.Name()
		if !strings.HasPrefix(name, prefix) {
			continue
		}
		runIDs = append(runIDs, dec(strings.TrimPrefix(name, prefix)))
	}
	sort.Sort(sort.Reverse(sort.StringSlice(runIDs)))
	return runIDs, nil
}

// Lookup loads the stored run for one run_id under key.
func (s *Store) Lookup(key Key, runID string) (*result.RunResult, error) {
	leaf := filepath.Join(s.root, key.runDir(runID))
	return result.ReadSummary(filepath.Join(leaf, "summary.json"))
}

// Baseline selects the stored run to diff against. With runID empty it returns
// the most recent run under key; with runID set it returns that exact run. It is
// an error if no run matches.
func (s *Store) Baseline(key Key, runID string) (*result.RunResult, error) {
	if runID != "" {
		return s.Lookup(key, runID)
	}
	runIDs, err := s.List(key)
	if err != nil {
		return nil, err
	}
	if len(runIDs) == 0 {
		return nil, fmt.Errorf("regression: no stored run for key %v", key)
	}
	return s.Lookup(key, runIDs[0])
}

// copyFile copies src to dst, creating dst's parent directory.
func copyFile(src, dst string) error {
	b, err := os.ReadFile(src)
	if err != nil {
		return err
	}
	if err := os.MkdirAll(filepath.Dir(dst), 0o755); err != nil {
		return err
	}
	return os.WriteFile(dst, b, 0o644)
}
