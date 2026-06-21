package result

import (
	"crypto/sha256"
	"encoding/hex"
	"fmt"
	"sort"
	"strconv"
	"strings"

	"github.com/google/uuid"
)

// NewRunID mints a UUIDv7 for a run. UUIDv7 is time-ordered, so listing runs by
// id is listing them by start time. It is returned as the canonical hyphenated
// string. See bench spec doc 08 section 1.2.
func NewRunID() (string, error) {
	id, err := uuid.NewV7()
	if err != nil {
		return "", err
	}
	return id.String(), nil
}

// BuildID is the deterministic content hash that names a build: sha256 over the
// tuple (engine_id, adapter_version, dataset_id, dataset_checksum,
// build_params_canonical_json, workload_id), truncated to 16 hex chars. Two
// builds with identical inputs get the same id, which is what lets the harness
// skip rebuilding and lets the reporter recognize that two runs built the same
// index.
func BuildID(engineID, adapterVersion, datasetID, datasetChecksum string, buildParams map[string]any, workloadID string) string {
	return hash16(
		engineID,
		adapterVersion,
		datasetID,
		datasetChecksum,
		canonicalJSON(buildParams),
		workloadID,
	)
}

// RecordID names one observation: sha256 over (build_id,
// effort_knob_canonical_json, run_id), truncated to 16 hex. The run_id is in the
// hash so re-running the same point in a new run produces a distinct record (two
// observations, not one overwrite) while staying reproducible within a run.
func RecordID(buildID string, effortKnob map[string]any, runID string) string {
	return hash16(buildID, canonicalJSON(effortKnob), runID)
}

// CurveID names a logical curve: sha256 over (build_id, k, client_count,
// workload_id) truncated to 16 hex, so the same curve from two runs is
// recognizable across them, which the regression gate relies on.
func CurveID(buildID string, k, clientCount int, workloadID string) string {
	return hash16(buildID, strconv.Itoa(k), strconv.Itoa(clientCount), workloadID)
}

// hash16 joins its parts with a separator that cannot occur in canonical JSON or
// a hex id, hashes with sha256, and returns the first 16 hex chars. The separator
// keeps ("ab","c") distinct from ("a","bc").
func hash16(parts ...string) string {
	h := sha256.Sum256([]byte(strings.Join(parts, "\x00")))
	return hex.EncodeToString(h[:])[:16]
}

// canonicalJSON renders a value as RFC 8785 JCS: object keys sorted, no
// insignificant whitespace, numbers in shortest round-trip form. The same
// canonicalization is used everywhere a hash is taken so the ids are stable
// across machines and Go versions. It covers the value shapes that appear in
// build_params, effort_knob, and workload_params: maps, slices, strings, bools,
// nil, and numbers (Go decodes JSON numbers as float64, integers as int when
// constructed in code).
func canonicalJSON(v any) string {
	var b strings.Builder
	writeCanonical(&b, v)
	return b.String()
}

func writeCanonical(b *strings.Builder, v any) {
	switch val := v.(type) {
	case nil:
		b.WriteString("null")
	case bool:
		if val {
			b.WriteString("true")
		} else {
			b.WriteString("false")
		}
	case string:
		writeCanonicalString(b, val)
	case float64:
		b.WriteString(canonicalNumber(val))
	case float32:
		b.WriteString(canonicalNumber(float64(val)))
	case int:
		b.WriteString(strconv.FormatInt(int64(val), 10))
	case int8:
		b.WriteString(strconv.FormatInt(int64(val), 10))
	case int16:
		b.WriteString(strconv.FormatInt(int64(val), 10))
	case int32:
		b.WriteString(strconv.FormatInt(int64(val), 10))
	case int64:
		b.WriteString(strconv.FormatInt(val, 10))
	case uint:
		b.WriteString(strconv.FormatUint(uint64(val), 10))
	case uint64:
		b.WriteString(strconv.FormatUint(val, 10))
	case map[string]any:
		writeCanonicalMap(b, val)
	case []any:
		b.WriteByte('[')
		for i, e := range val {
			if i > 0 {
				b.WriteByte(',')
			}
			writeCanonical(b, e)
		}
		b.WriteByte(']')
	default:
		// Anything else is rendered through its default string form so a hash is
		// always defined, never panicking on an unexpected shape.
		writeCanonicalString(b, fmt.Sprintf("%v", val))
	}
}

func writeCanonicalMap(b *strings.Builder, m map[string]any) {
	keys := make([]string, 0, len(m))
	for k := range m {
		keys = append(keys, k)
	}
	sort.Strings(keys)
	b.WriteByte('{')
	for i, k := range keys {
		if i > 0 {
			b.WriteByte(',')
		}
		writeCanonicalString(b, k)
		b.WriteByte(':')
		writeCanonical(b, m[k])
	}
	b.WriteByte('}')
}

// writeCanonicalString writes a JSON string with JCS escaping: the two-char
// escapes for the controls JSON names, \u00xx for the rest, and the literal
// character otherwise.
func writeCanonicalString(b *strings.Builder, s string) {
	b.WriteByte('"')
	for _, r := range s {
		switch r {
		case '"':
			b.WriteString(`\"`)
		case '\\':
			b.WriteString(`\\`)
		case '\b':
			b.WriteString(`\b`)
		case '\f':
			b.WriteString(`\f`)
		case '\n':
			b.WriteString(`\n`)
		case '\r':
			b.WriteString(`\r`)
		case '\t':
			b.WriteString(`\t`)
		default:
			if r < 0x20 {
				fmt.Fprintf(b, `\u%04x`, r)
			} else {
				b.WriteRune(r)
			}
		}
	}
	b.WriteByte('"')
}

// canonicalNumber renders a float in the shortest form that round-trips, which
// for an integral value is the bare integer (JCS uses the shortest form, and a
// build param of 16 must hash the same whether it arrived as int 16 or float64
// 16.0).
func canonicalNumber(f float64) string {
	if f == float64(int64(f)) && f < 1e15 && f > -1e15 {
		return strconv.FormatInt(int64(f), 10)
	}
	return strconv.FormatFloat(f, 'g', -1, 64)
}
