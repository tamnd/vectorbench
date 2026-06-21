package result

import (
	"bufio"
	"encoding/json"
	"os"
	"path/filepath"
	"sync"
)

// RecordWriter appends MeasurementRecords to a .jsonl file, fsyncing on an
// interval. The guiding rule is write-early, append-only: the harness must never
// buffer a whole run in memory and flush once at the end, because runs are long
// and a crash at hour three must not lose the first three hours. The writer is
// safe for a single producer goroutine; the run loop owns it. See bench spec doc
// 08 section 3.1.
type RecordWriter struct {
	f        *os.File
	bw       *bufio.Writer
	enc      *json.Encoder
	mu       sync.Mutex
	pending  int
	syncEach int
	closed   bool
}

// NewRecordWriter opens path for append and returns a writer that fsyncs every
// syncEach records. A syncEach of 0 or less fsyncs on every record, the safest
// and slowest setting. HTML escaping is turned off so failure messages and engine
// version strings keep their literal < > & instead of < noise that would
// break byte-level diffing for no benefit.
func NewRecordWriter(path string, syncEach int) (*RecordWriter, error) {
	if err := os.MkdirAll(filepath.Dir(path), 0o755); err != nil {
		return nil, err
	}
	f, err := os.OpenFile(path, os.O_CREATE|os.O_WRONLY|os.O_APPEND, 0o644)
	if err != nil {
		return nil, err
	}
	bw := bufio.NewWriter(f)
	enc := json.NewEncoder(bw)
	enc.SetEscapeHTML(false)
	if syncEach < 1 {
		syncEach = 1
	}
	return &RecordWriter{f: f, bw: bw, enc: enc, syncEach: syncEach}, nil
}

// Append writes one record as a single line and fsyncs every syncEach records.
// json.Encoder.Encode appends the trailing newline, so each record is exactly one
// JSON Lines record.
func (w *RecordWriter) Append(r *MeasurementRecord) error {
	w.mu.Lock()
	defer w.mu.Unlock()
	if err := r.Validate(); err != nil {
		return err // a malformed record never reaches disk; fail fast, near where it happened
	}
	if err := w.enc.Encode(r); err != nil {
		return err
	}
	w.pending++
	if w.pending >= w.syncEach {
		if err := w.bw.Flush(); err != nil {
			return err
		}
		if err := w.f.Sync(); err != nil {
			return err
		}
		w.pending = 0
	}
	return nil
}

// AppendAll writes a slice of records in order, stopping at the first that fails
// to validate or write. It is the per-cell convenience over Append: a cell's
// whole effort sweep lands in one call.
func (w *RecordWriter) AppendAll(recs []MeasurementRecord) error {
	for i := range recs {
		if err := w.Append(&recs[i]); err != nil {
			return err
		}
	}
	return nil
}

// Close flushes and fsyncs any buffered records, then closes the file. It is safe
// to call twice; the second call is a no-op so a deferred Close after an explicit
// one does not error.
func (w *RecordWriter) Close() error {
	w.mu.Lock()
	defer w.mu.Unlock()
	if w.closed {
		return nil
	}
	w.closed = true
	if err := w.bw.Flush(); err != nil {
		return err
	}
	if err := w.f.Sync(); err != nil {
		return err
	}
	return w.f.Close()
}

// ReadRecords reads every MeasurementRecord from a .jsonl file, one per line. A
// single line cut out of the file is still a valid, interpretable result because
// each line carries its own schema_version, ids, and provenance.
func ReadRecords(path string) ([]MeasurementRecord, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	defer f.Close()
	var out []MeasurementRecord
	sc := bufio.NewScanner(f)
	sc.Buffer(make([]byte, 0, 64*1024), 16*1024*1024) // a record with a large HDR payload can exceed the default 64k line cap
	for sc.Scan() {
		line := sc.Bytes()
		if len(line) == 0 {
			continue
		}
		var r MeasurementRecord
		if err := json.Unmarshal(line, &r); err != nil {
			return nil, err
		}
		out = append(out, r)
	}
	return out, sc.Err()
}

// WriteSummary writes a RunResult as a single pretty-printed JSON document so a
// person can read it and it diffs cleanly in version control. It does not
// duplicate the per-query latency samples; the records.jsonl is the durable
// source for the full records, referenced by RunResult.RecordsRef.
func WriteSummary(path string, r *RunResult) error {
	if err := os.MkdirAll(filepath.Dir(path), 0o755); err != nil {
		return err
	}
	b, err := json.MarshalIndent(r, "", "  ")
	if err != nil {
		return err
	}
	b = append(b, '\n')
	return os.WriteFile(path, b, 0o644)
}

// ReadSummary loads a RunResult summary.json.
func ReadSummary(path string) (*RunResult, error) {
	b, err := os.ReadFile(path)
	if err != nil {
		return nil, err
	}
	var r RunResult
	if err := json.Unmarshal(b, &r); err != nil {
		return nil, err
	}
	return &r, nil
}
