package result

// Flag is a fairness asterisk. Every honest comparison in this repo carries its
// asterisks inline: a charter violation or caveat becomes a machine-readable flag
// the plots and leaderboard must surface. See bench spec doc 08 section 1.5 and
// the fairness charter in doc 07.
type Flag struct {
	Code     string `json:"code"`
	Severity string `json:"severity"` // info | warn | disqualify
	Message  string `json:"message"`
	Ref      string `json:"ref"`
}

// Severity levels. A disqualify flag means the record may be stored and shown but
// must never count toward a Pareto frontier or a leaderboard rank.
const (
	SeverityInfo       = "info"
	SeverityWarn       = "warn"
	SeverityDisqualify = "disqualify"
)

// flagSpec is a registered flag code with its severity and the doc reference that
// explains it.
type flagSpec struct {
	Severity string
	Ref      string
}

// flagRegistry is the defined flag codes, mirrored here for the writer from the
// fairness doc. A code outside this set is rejected by the validator so a typo in
// a flag never silently downgrades a caveat.
var flagRegistry = map[string]flagSpec{
	"default_params":           {SeverityWarn, "07-fairness-and-reproducibility.md#tuning-policy"},
	"single_thread_only":       {SeverityInfo, "07-fairness-and-reproducibility.md#concurrency"},
	"recall_below_floor":       {SeverityInfo, "06-metrics-and-methodology.md#recall-floor"},
	"oom_killed":               {SeverityDisqualify, "07-fairness-and-reproducibility.md#failure"},
	"timeout":                  {SeverityDisqualify, "07-fairness-and-reproducibility.md#failure"},
	"network_engine":           {SeverityInfo, "07-fairness-and-reproducibility.md#in-process-vs-networked"},
	"gpu_used":                 {SeverityInfo, "07-fairness-and-reproducibility.md#hardware"},
	"quantization_lossy":       {SeverityInfo, "06-metrics-and-methodology.md#recall"},
	"prefetched_cache":         {SeverityWarn, "07-fairness-and-reproducibility.md#cold-start"},
	"nonstandard_groundtruth":  {SeverityDisqualify, "06-metrics-and-methodology.md#ground-truth"},
	"synthetic_dataset":        {SeverityInfo, "04-datasets-and-ground-truth.md#synthetic"},
	"effort_knob_clamped":      {SeverityWarn, "03-engine-adapter-spi.md#effort"},
	"ingested_annbenchmarks":   {SeverityInfo, "08-results-schema-and-publication.md#annbenchmarks-interop"},
	"latency_partial_vdbbench": {SeverityInfo, "08-results-schema-and-publication.md#vdbbench-interop"},
}

// NewFlag builds a flag from a registered code, filling severity and ref from the
// registry so a caller cannot accidentally mislabel a known caveat's severity.
// The message is the caller's; the code's identity fixes the rest. An unknown
// code yields an info flag carrying the raw code so nothing is silently dropped,
// and IsRegistered reports whether the code was known.
func NewFlag(code, message string) Flag {
	if spec, ok := flagRegistry[code]; ok {
		return Flag{Code: code, Severity: spec.Severity, Message: message, Ref: spec.Ref}
	}
	return Flag{Code: code, Severity: SeverityInfo, Message: message}
}

// IsRegistered reports whether a flag code is in the defined registry.
func IsRegistered(code string) bool {
	_, ok := flagRegistry[code]
	return ok
}

// Disqualifies reports whether any flag in the set is a disqualify, which is what
// excludes a point from the frontier and the leaderboard rank.
func Disqualifies(flags []Flag) bool {
	for _, f := range flags {
		if f.Severity == SeverityDisqualify {
			return true
		}
	}
	return false
}

// flagForFailureKind maps a failure kind to the disqualify flag a failed phase
// must also carry, so the flags path and the failure path never disagree about
// whether a number counts. A kind without a dedicated code falls back to timeout
// only for timeouts; everything else is recorded as oom_killed-style
// disqualification under its own code when one exists, else a generic disqualify.
func flagForFailureKind(kind string) Flag {
	switch kind {
	case "oom":
		return NewFlag("oom_killed", "phase was OOM-killed")
	case "timeout":
		return NewFlag("timeout", "phase exceeded the wall-clock budget")
	default:
		return Flag{Code: "phase_failed_" + kind, Severity: SeverityDisqualify, Message: "phase failed: " + kind}
	}
}
