package lockfile

import (
	"crypto/sha256"
	"encoding/hex"
	"io"
	"os"
	"runtime"
	"time"
)

// Inputs carries the resolved values Generate assembles into a lockfile. The
// caller does the probing: it pulls and pins each engine, checksums the
// datasets and ground truth, captures the host, and freezes the effective
// config, then hands the results here. Generate stays a pure assembler so it has
// no I/O and is trivial to test. See doc 09 section 7.2.
type Inputs struct {
	// GeneratedAt is the timestamp to stamp. Passed in, never time.Now(), so
	// generation is deterministic.
	GeneratedAt time.Time

	// Tool pins the harness binary.
	Tool Tool

	// Host fingerprints the machine.
	Host Host

	// PlanSHA256 is the sha256 of the plan.
	PlanSHA256 string

	// Engines maps engine id to its resolved pin.
	Engines map[string]EnginePin

	// Datasets maps dataset id to its resolved pin.
	Datasets map[string]DatasetPin

	// EffectiveConfigSHA256 is the sha256 of the frozen effective config.
	EffectiveConfigSHA256 string
}

// Generate assembles a Lockfile from already-resolved inputs. It copies the maps
// so a later mutation of the caller's maps does not reach into the lockfile, and
// normalizes GeneratedAt to UTC. It does no probing, no network, no disk: the
// caller resolved every value before calling. See doc 09 section 7.2.
func Generate(in Inputs) *Lockfile {
	engines := make(map[string]EnginePin, len(in.Engines))
	for id, pin := range in.Engines {
		engines[id] = pin
	}
	datasets := make(map[string]DatasetPin, len(in.Datasets))
	for id, pin := range in.Datasets {
		datasets[id] = pin
	}
	return &Lockfile{
		LockfileVersion:       CurrentVersion,
		GeneratedAt:           in.GeneratedAt.UTC(),
		Tool:                  in.Tool,
		Host:                  in.Host,
		PlanSHA256:            in.PlanSHA256,
		Engines:               engines,
		Datasets:              datasets,
		EffectiveConfigSHA256: in.EffectiveConfigSHA256,
	}
}

// FileSHA256 returns the hex sha256 of a file's bytes. The CLI uses it to
// checksum a dataset file, a ground-truth file, or a cgo library before pinning
// it. It streams the file so a large dataset does not have to fit in memory.
func FileSHA256(path string) (string, error) {
	f, err := os.Open(path)
	if err != nil {
		return "", err
	}
	defer f.Close()
	h := sha256.New()
	if _, err := io.Copy(h, f); err != nil {
		return "", err
	}
	return hex.EncodeToString(h.Sum(nil)), nil
}

// SHA256Bytes returns the hex sha256 of a byte slice. The CLI uses it to digest
// the plan bytes and the frozen effective-config bytes for PlanSHA256 and
// EffectiveConfigSHA256.
func SHA256Bytes(b []byte) string {
	sum := sha256.Sum256(b)
	return hex.EncodeToString(sum[:])
}

// HostFromRuntime fills the host fingerprint with what the Go runtime can report
// honestly: OS, arch, and core count. The cpu model string and total RAM need a
// platform probe, so the caller passes cpuModel and ramGB; leaving them to the
// caller is honest, guessing them is not. This mirrors
// result.CaptureEnvironment, which fills the portable subset and leaves the
// platform-probe fields to the fairness layer. See doc 07 section 5.2 and doc 09
// section 7.2.
func HostFromRuntime(cpuModel string, ramGB int) Host {
	return Host{
		CPU:   cpuModel,
		Cores: runtime.NumCPU(),
		RAMGB: ramGB,
		OS:    runtime.GOOS,
		Arch:  runtime.GOARCH,
	}
}
