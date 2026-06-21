// Package lockfile is the artifact that makes a benchmark run bit-reproducible.
// The plan says what to measure; the lockfile pins how to measure it: the exact
// adapter versions, dataset checksums, ground-truth digests, the host
// fingerprint, the tool version, and the resolved effective config. A run reads
// the lockfile and refuses to start if any pin drifted, so two runs of the same
// commit produce the same numbers within measurement noise. See bench spec docs
// 09 section 7 and 07 section 5.
package lockfile

import (
	"bytes"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"time"

	"gopkg.in/yaml.v3"
)

// CurrentVersion is the lockfile schema version this package reads and writes.
// A run reads the version first so a newer file can be rejected with a clear
// message instead of a confusing parse error.
const CurrentVersion = 1

// Lockfile pins everything that would change the numbers if it drifted while the
// plan stayed the same. It serializes to YAML by default and to JSON with the
// same field names, because a lockfile is a serialized struct and the loader
// sniffs the format. See doc 09 section 7.2 for the YAML shape.
type Lockfile struct {
	// LockfileVersion is the schema version, currently CurrentVersion.
	LockfileVersion int `yaml:"lockfile_version" json:"lockfile_version"`

	// GeneratedAt is the moment the lockfile was written, in UTC. The caller
	// passes it in so generation stays deterministic and testable.
	GeneratedAt time.Time `yaml:"generated_at" json:"generated_at"`

	// Tool pins the measurement harness itself.
	Tool Tool `yaml:"tool" json:"tool"`

	// Host fingerprints the machine the pins were taken on. Numbers are only
	// comparable on like hosts, so a run checks this and either matches it or
	// stamps a host-mismatch warning.
	Host Host `yaml:"host" json:"host"`

	// PlanSHA256 is the sha256 of the plan this lockfile belongs to.
	PlanSHA256 string `yaml:"plan_sha256" json:"plan_sha256"`

	// Engines maps each engine id to its pin. The map carries the version plus
	// the bridge-specific identifier (a library sha256 for cgo, an image plus
	// digest for docker, just the version for pure-go).
	Engines map[string]EnginePin `yaml:"engines" json:"engines"`

	// Datasets maps each dataset id to its base, query, and ground-truth digests.
	Datasets map[string]DatasetPin `yaml:"datasets" json:"datasets"`

	// EffectiveConfigSHA256 is the sha256 of the merged effective config from
	// doc 09 section 4, frozen so a reader knows exactly what every knob was.
	EffectiveConfigSHA256 string `yaml:"effective_config_sha256" json:"effective_config_sha256"`
}

// Tool pins the vectorbench binary that took the measurement. A new harness
// build could change the numbers as much as a new engine build could, so it is
// pinned like an engine. See doc 09 section 7.2.
type Tool struct {
	// Version is the released tool version, like v0.4.0.
	Version string `yaml:"version" json:"version"`

	// GitSHA is the commit the binary was built from.
	GitSHA string `yaml:"git_sha" json:"git_sha"`

	// Go is the Go toolchain version, like go1.24.3.
	Go string `yaml:"go" json:"go"`
}

// Host is the lockfile's fingerprint of the machine. It is a smaller cousin of
// result.EnvironmentBlock: it carries only the fields the publisher needs to
// decide whether two numbers may share a curve. The cpu model string needs a
// platform probe, so the caller fills it; the rest the runtime can report. See
// doc 07 section 5.2 and doc 09 section 7.2.
type Host struct {
	// CPU is the CPU model string, like "AMD Ryzen 9 7950X". A platform probe
	// fills it; the runtime cannot report it honestly.
	CPU string `yaml:"cpu" json:"cpu"`

	// Cores is the physical core count the run was pinned to.
	Cores int `yaml:"cores" json:"cores"`

	// RAMGB is total RAM in whole gigabytes.
	RAMGB int `yaml:"ram_gb" json:"ram_gb"`

	// OS is the operating system, like linux or darwin.
	OS string `yaml:"os" json:"os"`

	// Arch is the CPU architecture, like amd64 or arm64. Two numbers from
	// different architectures are not comparable, so the fingerprint carries it.
	Arch string `yaml:"arch,omitempty" json:"arch,omitempty"`
}

// EnginePin is one engine's exact pin. The same struct serves all three bridges;
// each fills only the fields that apply and the rest stay empty. A pure-go
// engine carries just Version. A cgo engine adds LibrarySHA256. A docker engine
// carries Image and Digest. See doc 09 section 7.2 and doc 07 section 5.1.
type EnginePin struct {
	// Version is the engine version string, like v0.4.0 or 1.8.0. Always set.
	Version string `yaml:"version,omitempty" json:"version,omitempty"`

	// Build names the bridge for a pure-go engine, like "pure-go". It is the
	// honest pin for an engine that has nothing else to pin beyond its version.
	Build string `yaml:"build,omitempty" json:"build,omitempty"`

	// LibrarySHA256 is the sha256 of the cgo shared library, named after the
	// library so the YAML reads libfaiss_sha256 for FAISS. Set for cgo engines.
	LibrarySHA256 string `yaml:"libfaiss_sha256,omitempty" json:"libfaiss_sha256,omitempty"`

	// Image is the container image reference, like qdrant/qdrant:1.12.1. Set for
	// docker engines.
	Image string `yaml:"image,omitempty" json:"image,omitempty"`

	// Digest is the immutable image digest, like sha256:7c91...02. A digest
	// cannot be re-pushed; a tag can, so the run pins the digest. Set for docker
	// engines.
	Digest string `yaml:"digest,omitempty" json:"digest,omitempty"`
}

// DatasetPin pins one dataset's bytes and its ground truth. Recall is computed
// against the ground truth, so a different ground truth changes recall; a
// re-uploaded dataset could carry different vectors. See doc 09 section 7.2.
type DatasetPin struct {
	// BaseSHA256 is the sha256 of the base vector file.
	BaseSHA256 string `yaml:"base_sha256,omitempty" json:"base_sha256,omitempty"`

	// QuerySHA256 is the sha256 of the query vector file.
	QuerySHA256 string `yaml:"query_sha256,omitempty" json:"query_sha256,omitempty"`

	// GroundTruthSHA256 is the sha256 of the exact top-k ground-truth file.
	GroundTruthSHA256 string `yaml:"ground_truth_sha256,omitempty" json:"ground_truth_sha256,omitempty"`

	// GroundTruthK is the k the ground truth was computed at, usually 100.
	GroundTruthK int `yaml:"ground_truth_k,omitempty" json:"ground_truth_k,omitempty"`
}

// MarshalYAML serializes the lockfile to YAML bytes.
func (l *Lockfile) MarshalYAML() ([]byte, error) {
	return yaml.Marshal(l)
}

// MarshalJSON serializes the lockfile to indented JSON bytes.
func (l *Lockfile) MarshalJSON() ([]byte, error) {
	// A named type alias avoids recursing into this method.
	type alias Lockfile
	return json.MarshalIndent((*alias)(l), "", "  ")
}

// Unmarshal parses a lockfile from YAML or JSON, sniffing the format from the
// first non-whitespace byte. A leading brace is JSON; anything else is YAML.
// YAML is a superset of JSON, so a YAML parse would also accept the JSON, but we
// route JSON through the JSON decoder so the time format matches what
// MarshalJSON wrote.
func Unmarshal(b []byte) (*Lockfile, error) {
	trimmed := bytes.TrimLeft(b, " \t\r\n")
	var l Lockfile
	if len(trimmed) > 0 && trimmed[0] == '{' {
		if err := json.Unmarshal(b, &l); err != nil {
			return nil, fmt.Errorf("lockfile json: %w", err)
		}
		return &l, nil
	}
	if err := yaml.Unmarshal(b, &l); err != nil {
		return nil, fmt.Errorf("lockfile yaml: %w", err)
	}
	return &l, nil
}

// Digest returns the sha256 of the canonical serialization of the lockfile, hex
// encoded. This is the lockfile_digest other packages reference (see
// result.Provenance). Canonical means the JSON form: JSON sorts map keys, so the
// digest does not depend on map iteration order, which YAML does not guarantee.
// Two lockfiles with identical field values produce the same digest, and any
// change to a pinned field changes it.
func (l *Lockfile) Digest() (string, error) {
	b, err := json.Marshal(canonical(l))
	if err != nil {
		return "", err
	}
	sum := sha256.Sum256(b)
	return hex.EncodeToString(sum[:]), nil
}

// canonical builds a representation whose JSON encoding is stable across
// re-serialization. encoding/json already sorts map keys, so the same struct
// always marshals to the same bytes; we route through the plain alias to skip
// the indenting MarshalJSON so the digest input is compact.
func canonical(l *Lockfile) any {
	type alias Lockfile
	a := (*alias)(l)
	// GeneratedAt is part of the identity of the lockfile, so it stays in. We
	// normalize it to UTC so the same instant in two zones digests the same.
	a.GeneratedAt = a.GeneratedAt.UTC()
	return a
}
