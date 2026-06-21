package main

import (
	"bytes"
	"fmt"
	"os"
	"path/filepath"
	"sort"
	"strings"

	"github.com/tamnd/vectorbench/config"
)

// parseDur parses a duration flag string into a config.Duration, returning false
// when the flag was empty so the caller leaves the plan value alone.
func parseDur(s string) (config.Duration, bool) {
	if strings.TrimSpace(s) == "" {
		return 0, false
	}
	var d config.Duration
	if err := d.UnmarshalJSON([]byte(`"` + s + `"`)); err != nil {
		return 0, false
	}
	return d, true
}

// defaultLockPath returns the lockfile path next to a plan: plan.yaml -> plan.lock.
func defaultLockPath(planPath string) string {
	ext := filepath.Ext(planPath)
	return planPath[:len(planPath)-len(ext)] + ".lock"
}

// copyFileIfExists copies src to dst, doing nothing if src does not exist.
func copyFileIfExists(src, dst string) error {
	b, err := os.ReadFile(src)
	if err != nil {
		if os.IsNotExist(err) {
			return nil
		}
		return err
	}
	if err := os.MkdirAll(filepath.Dir(dst), 0o755); err != nil {
		return err
	}
	return os.WriteFile(dst, b, 0o644)
}

// applySelect narrows the task list by a glob over the four-part task path. An
// empty glob keeps every task.
func applySelect(tasks []config.Task, glob string) []config.Task {
	if strings.TrimSpace(glob) == "" {
		return tasks
	}
	var out []config.Task
	for _, t := range tasks {
		if matchGlob(glob, t.Path()) {
			out = append(out, t)
		}
	}
	return out
}

// matchGlob matches a path against a slash-separated glob where each segment
// supports a single trailing or standalone wildcard. A "*" segment matches any
// one segment, and a "*" inside a segment matches any substring.
func matchGlob(pattern, path string) bool {
	pp := strings.Split(pattern, "/")
	sp := strings.Split(path, "/")
	if len(pp) != len(sp) {
		return false
	}
	for i := range pp {
		if !matchSegment(pp[i], sp[i]) {
			return false
		}
	}
	return true
}

func matchSegment(pat, seg string) bool {
	if pat == "*" || pat == seg {
		return true
	}
	if !strings.Contains(pat, "*") {
		return false
	}
	parts := strings.Split(pat, "*")
	pos := 0
	for i, part := range parts {
		if part == "" {
			continue
		}
		idx := strings.Index(seg[pos:], part)
		if idx < 0 {
			return false
		}
		if i == 0 && idx != 0 {
			return false
		}
		pos += idx + len(part)
	}
	if last := parts[len(parts)-1]; last != "" {
		return strings.HasSuffix(seg, last)
	}
	return true
}

// groupByDataset buckets tasks by their dataset id, preserving task order within
// each bucket.
func groupByDataset(tasks []config.Task) map[string][]config.Task {
	out := map[string][]config.Task{}
	for _, t := range tasks {
		out[t.Dataset] = append(out[t.Dataset], t)
	}
	return out
}

func sortedDatasetIDs(m map[string][]config.Task) []string {
	keys := make([]string, 0, len(m))
	for k := range m {
		keys = append(keys, k)
	}
	sort.Strings(keys)
	return keys
}

// datasetSpecFor resolves a dataset id in the plan to its materializable spec.
func datasetSpecFor(plan *config.Plan, id string) (config.DatasetSpec, error) {
	for _, d := range plan.Datasets {
		if d.ID == id {
			return d.ResolveDataset()
		}
	}
	return config.DatasetSpec{}, fmt.Errorf("dataset %q is not in the plan", id)
}

// maxK returns the largest k across a task group, the k to compute ground truth
// at so every cell reads its recall from one exact set.
func maxK(tasks []config.Task) int {
	k := 0
	for _, t := range tasks {
		if t.Cell.K > k {
			k = t.Cell.K
		}
	}
	if k == 0 {
		k = 10
	}
	return k
}

func short(sha string) string {
	if len(sha) > 8 {
		return sha[:8]
	}
	return sha
}

func join(items []string) string {
	return strings.Join(items, ", ")
}

func engineIDs(plan *config.Plan) []string {
	out := make([]string, 0, len(plan.Engines))
	for _, e := range plan.Engines {
		out = append(out, e.ID)
	}
	return out
}

func datasetIDs(plan *config.Plan) []string {
	out := make([]string, 0, len(plan.Datasets))
	for _, d := range plan.Datasets {
		out = append(out, d.ID)
	}
	return out
}

func workloadIDs(plan *config.Plan) []string {
	out := make([]string, 0, len(plan.Workloads))
	for _, w := range plan.Workloads {
		out = append(out, w.ID)
	}
	return out
}

func splitLines(b []byte) [][]byte {
	return bytes.Split(b, []byte{'\n'})
}
