package lockfile

import "fmt"

// Actuals carries the currently-resolved values a run checks the lockfile
// against. It is the same shape as the lockfile's pinned fields: the plan sha
// the run just hashed, the engine pins the run just resolved, the dataset
// checksums the cache just reported, and the host the run is on. Verify compares
// these against the lockfile pin by pin. See doc 09 section 7.3.
type Actuals struct {
	// PlanSHA256 is the sha256 of the plan the run loaded.
	PlanSHA256 string

	// Host is the fingerprint of the machine the run is on.
	Host Host

	// Engines maps engine id to its just-resolved pin.
	Engines map[string]EnginePin

	// Datasets maps dataset id to its just-resolved checksums.
	Datasets map[string]DatasetPin

	// EffectiveConfigSHA256 is the sha256 of the effective config this run froze.
	EffectiveConfigSHA256 string
}

// Pin is one checked pin in a verification result. Held is true when the actual
// value matched the lockfile, false when it broke. Message carries a precise
// description of a broken pin, like
// "dataset deep-1m-768 base_sha256 mismatch: lock=55c1 actual=00ab".
type Pin struct {
	// Name identifies the pin, like "plan_sha256" or "engine vec version".
	Name string

	// Held is true when the actual value matched the lockfile.
	Held bool

	// IsHost marks a host-fingerprint pin, which allowHostMismatch can downgrade
	// from a hard failure to a warning.
	IsHost bool

	// Message is empty when the pin held and a precise mismatch description when
	// it broke.
	Message string
}

// Result is the outcome of verifying actuals against a lockfile. It lists every
// pin that was checked, so a reader sees both what held and what broke, not just
// the first failure. See doc 09 section 7.3.
type Result struct {
	// Pins is every checked pin, in a stable order: plan, tool, host, engines,
	// datasets, effective config.
	Pins []Pin

	// HostMismatch is true when the host fingerprint did not match, regardless
	// of whether allowHostMismatch downgraded it.
	HostMismatch bool

	// Warnings holds the human-readable warnings, currently the downgraded host
	// mismatch under allowHostMismatch. The run stamps these into the results.
	Warnings []string
}

// OK reports whether every pin that counts as a hard failure held. A host
// mismatch counts as a hard failure unless allowHostMismatch downgraded it,
// which Verify records by leaving the host pin out of the failure tally and
// adding a warning instead.
func (r *Result) OK() bool {
	for _, p := range r.Pins {
		if !p.Held {
			return false
		}
	}
	return true
}

// Broken returns just the pins that broke, for a caller that wants to print only
// the failures.
func (r *Result) Broken() []Pin {
	var out []Pin
	for _, p := range r.Pins {
		if !p.Held {
			out = append(out, p)
		}
	}
	return out
}

// Verify checks actuals against the lockfile and returns a structured result
// listing every pin that held and every pin that broke. A missing actual value
// is a broken pin with a clear message, never a panic. When allowHostMismatch is
// true, a host-fingerprint mismatch is downgraded from a hard failure to a
// warning: the host pins are recorded as held, HostMismatch stays true, and a
// warning is added so the run can stamp it into the results. See doc 09 section
// 7.3.
func Verify(lock *Lockfile, actual Actuals, allowHostMismatch bool) *Result {
	r := &Result{}

	// Plan.
	r.add("plan_sha256", lock.PlanSHA256, actual.PlanSHA256)

	// Host fingerprint. Each field is its own pin so the message names exactly
	// what differs.
	hostPins := []struct {
		name        string
		lock, given string
	}{
		{"host cpu", lock.Host.CPU, actual.Host.CPU},
		{"host cores", itoa(lock.Host.Cores), itoa(actual.Host.Cores)},
		{"host ram_gb", itoa(lock.Host.RAMGB), itoa(actual.Host.RAMGB)},
		{"host os", lock.Host.OS, actual.Host.OS},
		{"host arch", lock.Host.Arch, actual.Host.Arch},
	}
	for _, hp := range hostPins {
		held := hp.lock == hp.given
		if !held {
			r.HostMismatch = true
		}
		pin := Pin{Name: hp.name, IsHost: true, Held: held}
		if !held {
			pin.Message = fmt.Sprintf("%s mismatch: lock=%s actual=%s", hp.name, show(hp.lock), show(hp.given))
			if allowHostMismatch {
				// Downgrade to a warning: record the pin as held so it does not
				// fail the run, and surface the difference as a warning instead.
				r.Warnings = append(r.Warnings, "host mismatch allowed: "+pin.Message)
				pin.Held = true
			}
		}
		r.Pins = append(r.Pins, pin)
	}

	// Engines. A pinned engine that the run did not resolve is a broken pin.
	for id, want := range lock.Engines {
		got, ok := actual.Engines[id]
		if !ok {
			r.Pins = append(r.Pins, broken("engine "+id, fmt.Sprintf("engine %s missing from resolved set", id)))
			continue
		}
		r.add("engine "+id+" version", want.Version, got.Version)
		if want.LibrarySHA256 != "" {
			r.add("engine "+id+" libfaiss_sha256", want.LibrarySHA256, got.LibrarySHA256)
		}
		if want.Image != "" {
			r.add("engine "+id+" image", want.Image, got.Image)
		}
		if want.Digest != "" {
			r.add("engine "+id+" digest", want.Digest, got.Digest)
		}
		if want.Build != "" {
			r.add("engine "+id+" build", want.Build, got.Build)
		}
	}

	// Datasets. base, query, and ground-truth digests plus the ground-truth k.
	for id, want := range lock.Datasets {
		got, ok := actual.Datasets[id]
		if !ok {
			r.Pins = append(r.Pins, broken("dataset "+id, fmt.Sprintf("dataset %s missing from resolved set", id)))
			continue
		}
		if want.BaseSHA256 != "" {
			r.addDataset(id, "base_sha256", want.BaseSHA256, got.BaseSHA256)
		}
		if want.QuerySHA256 != "" {
			r.addDataset(id, "query_sha256", want.QuerySHA256, got.QuerySHA256)
		}
		if want.GroundTruthSHA256 != "" {
			r.addDataset(id, "ground_truth_sha256", want.GroundTruthSHA256, got.GroundTruthSHA256)
		}
		if want.GroundTruthK != 0 {
			r.addDataset(id, "ground_truth_k", itoa(want.GroundTruthK), itoa(got.GroundTruthK))
		}
	}

	// Effective config.
	r.add("effective_config_sha256", lock.EffectiveConfigSHA256, actual.EffectiveConfigSHA256)

	return r
}

// add records a plain pin: held when lock and given are equal, broken with a
// mismatch message otherwise.
func (r *Result) add(name, lock, given string) {
	if lock == given {
		r.Pins = append(r.Pins, Pin{Name: name, Held: true})
		return
	}
	r.Pins = append(r.Pins, broken(name, fmt.Sprintf("%s mismatch: lock=%s actual=%s", name, show(lock), show(given))))
}

// addDataset records a dataset field pin with the message shape doc 09 section
// 7.3 spells out: "dataset deep-1m-768 base_sha256 mismatch: lock=.. actual=..".
func (r *Result) addDataset(id, field, lock, given string) {
	name := "dataset " + id + " " + field
	if lock == given {
		r.Pins = append(r.Pins, Pin{Name: name, Held: true})
		return
	}
	msg := fmt.Sprintf("dataset %s %s mismatch: lock=%s actual=%s", id, field, show(lock), show(given))
	r.Pins = append(r.Pins, broken(name, msg))
}

// broken builds a broken pin with a message.
func broken(name, msg string) Pin {
	return Pin{Name: name, Held: false, Message: msg}
}

// show renders a value for a message, marking an empty value so a missing actual
// reads clearly instead of looking like an empty mismatch.
func show(s string) string {
	if s == "" {
		return "(missing)"
	}
	return s
}

// itoa formats an int without pulling in strconv at the call sites.
func itoa(n int) string {
	return fmt.Sprintf("%d", n)
}
