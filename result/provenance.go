package result

import (
	"os"
	"runtime"
	"time"
)

// Provenance ties a record to the exact inputs and environment that produced it.
// A vectorbench result you cannot reproduce is not a vectorbench result, so the
// schema makes traceability mandatory, not optional metadata. The full
// environment is captured once per run; records reference it. See bench spec doc
// 08 section 10.
type Provenance struct {
	// Reference to the run-level environment capture (env.json in the run bundle).
	EnvRef string `json:"env_ref"`

	// The pinned-versions lockfile that fixed every engine and dataset version.
	LockfileDigest string `json:"lockfile_digest"`
	LockfilePath   string `json:"lockfile_path"`

	// The exact command that regenerates this number (doc 08 section 10.3). Not a
	// hint, the literal invocation with the effort knob narrowed to the single
	// point, the lockfile, the dataset checksum, and the seed.
	ReproduceCmd string `json:"reproduce_cmd"`

	// For imported results, where they came from (doc 08 sections 4.5 and 5.3).
	Source         string `json:"source,omitempty"` // "" | "annbenchmarks" | "vdbbench"
	SourcePath     string `json:"source_path,omitempty"`
	SourceChecksum string `json:"source_checksum,omitempty"`
}

// EnvironmentBlock is captured once per run and referenced by every record. It is
// the answer to "why is this number what it is": a QPS figure means nothing
// without the CPU it ran on, whether turbo was on, and whether the governor was
// pinned to performance, all of which live here. The detailed capture (reading
// /proc/cpuinfo, lscpu, the container inspect output, the cloud metadata
// endpoint) is platform-specific and layered on top; CaptureEnvironment fills the
// portable subset every Go runtime can report honestly.
type EnvironmentBlock struct {
	CapturedAt time.Time `json:"captured_at"`

	// Hardware.
	CPUModel      string   `json:"cpu_model"`
	CPUCores      int      `json:"cpu_cores"`
	CPUThreads    int      `json:"cpu_threads"`
	CPUFlags      []string `json:"cpu_flags"`
	CPUGovernor   string   `json:"cpu_governor"`
	TurboEnabled  bool     `json:"turbo_enabled"`
	NUMANodes     int      `json:"numa_nodes"`
	TotalRAMBytes int64    `json:"total_ram_bytes"`
	GPUModel      string   `json:"gpu_model,omitempty"`
	GPUMemBytes   int64    `json:"gpu_mem_bytes,omitempty"`

	// OS and runtime.
	OS            string `json:"os"`
	OSVersion     string `json:"os_version"`
	KernelVersion string `json:"kernel_version"`
	GoVersion     string `json:"go_version"`
	GOMAXPROCS    int    `json:"gomaxprocs"`

	// Containerization, when an engine ran in a container.
	ContainerRuntime string `json:"container_runtime,omitempty"`
	ContainerImage   string `json:"container_image,omitempty"`
	ContainerDigest  string `json:"container_digest,omitempty"`

	// The vectorbench binary itself.
	VectorbenchSHA        string `json:"vectorbench_sha"`
	VectorbenchVersion    string `json:"vectorbench_version"`
	VectorbenchBuildFlags string `json:"vectorbench_build_flags"`

	// Cloud or host disclosure when applicable.
	CloudProvider string `json:"cloud_provider,omitempty"`
	InstanceType  string `json:"instance_type,omitempty"`
	Region        string `json:"region,omitempty"`
}

// CaptureEnvironment fills the portable subset of the environment block that the
// Go runtime can report without shelling out: OS, arch, CPU count, GOMAXPROCS,
// Go version, and the hostname-independent runtime facts. The fields that need a
// platform probe (CPU model string, governor, turbo state, NUMA topology, total
// RAM, container and cloud disclosure) are left to their zero value here and
// filled by the platform-specific capture in the fairness layer; leaving them
// empty is honest, guessing them is not. capturedAt is passed in so a caller that
// must stay deterministic can stamp after the fact.
func CaptureEnvironment(capturedAt time.Time, sha, version, buildFlags string) EnvironmentBlock {
	host, _ := os.Hostname()
	_ = host
	return EnvironmentBlock{
		CapturedAt:            capturedAt.UTC(),
		CPUThreads:            runtime.NumCPU(),
		OS:                    runtime.GOOS,
		GoVersion:             runtime.Version(),
		GOMAXPROCS:            runtime.GOMAXPROCS(0),
		VectorbenchSHA:        sha,
		VectorbenchVersion:    version,
		VectorbenchBuildFlags: buildFlags,
	}
}
