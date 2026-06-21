package lockfile

import (
	"strings"
	"testing"
)

// matchingActuals returns actuals that satisfy every pin in the sample lockfile.
func matchingActuals() Actuals {
	return Actuals{
		PlanSHA256: "9f2ac1",
		Host:       Host{CPU: "AMD Ryzen 9 7950X", Cores: 16, RAMGB: 64, OS: "linux", Arch: "amd64"},
		Engines: map[string]EnginePin{
			"vec":        {Version: "v0.4.0", Build: "pure-go"},
			"faiss-hnsw": {Version: "1.8.0", LibrarySHA256: "ab12ff"},
			"qdrant":     {Version: "1.12.1", Image: "qdrant/qdrant:1.12.1", Digest: "sha256:7c9102"},
		},
		Datasets: map[string]DatasetPin{
			"deep-1m-768": {
				BaseSHA256:        "55c1e9",
				QuerySHA256:       "a07b11",
				GroundTruthSHA256: "f2904d",
				GroundTruthK:      100,
			},
		},
		EffectiveConfigSHA256: "be0177",
	}
}

func TestVerifyCleanPass(t *testing.T) {
	r := Verify(sample(), matchingActuals(), false)
	if !r.OK() {
		t.Fatalf("clean actuals should pass; broken: %+v", r.Broken())
	}
	if r.HostMismatch {
		t.Error("HostMismatch set on a clean pass")
	}
	if len(r.Warnings) != 0 {
		t.Errorf("unexpected warnings: %v", r.Warnings)
	}
	for _, p := range r.Pins {
		if !p.Held {
			t.Errorf("pin %s should hold but did not", p.Name)
		}
	}
}

func TestVerifyBrokenDatasetChecksum(t *testing.T) {
	a := matchingActuals()
	d := a.Datasets["deep-1m-768"]
	d.BaseSHA256 = "00abcd"
	a.Datasets["deep-1m-768"] = d

	r := Verify(sample(), a, false)
	if r.OK() {
		t.Fatal("a changed base checksum should fail verification")
	}
	broken := r.Broken()
	if len(broken) != 1 {
		t.Fatalf("expected exactly one broken pin, got %d: %+v", len(broken), broken)
	}
	want := "dataset deep-1m-768 base_sha256 mismatch: lock=55c1e9 actual=00abcd"
	if broken[0].Message != want {
		t.Errorf("message = %q\nwant     %q", broken[0].Message, want)
	}
}

func TestVerifyMissingDatasetActual(t *testing.T) {
	a := matchingActuals()
	delete(a.Datasets, "deep-1m-768")
	r := Verify(sample(), a, false)
	if r.OK() {
		t.Fatal("a missing dataset should fail")
	}
	broken := r.Broken()
	if len(broken) != 1 || !strings.Contains(broken[0].Message, "missing from resolved set") {
		t.Errorf("expected a clear missing message, got %+v", broken)
	}
}

func TestVerifyMissingEngineActual(t *testing.T) {
	a := matchingActuals()
	delete(a.Engines, "qdrant")
	r := Verify(sample(), a, false)
	if r.OK() {
		t.Fatal("a missing engine should fail")
	}
	found := false
	for _, p := range r.Broken() {
		if strings.Contains(p.Message, "engine qdrant missing") {
			found = true
		}
	}
	if !found {
		t.Errorf("expected a missing-engine message, got %+v", r.Broken())
	}
}

func TestVerifyHostMismatchHardByDefault(t *testing.T) {
	a := matchingActuals()
	a.Host.CPU = "Intel Xeon"

	r := Verify(sample(), a, false)
	if r.OK() {
		t.Fatal("host mismatch should be a hard failure without allowHostMismatch")
	}
	if !r.HostMismatch {
		t.Error("HostMismatch flag not set")
	}
	if len(r.Warnings) != 0 {
		t.Errorf("no warnings expected on a hard failure, got %v", r.Warnings)
	}
	found := false
	for _, p := range r.Broken() {
		if p.IsHost && strings.Contains(p.Message, "host cpu mismatch") {
			found = true
		}
	}
	if !found {
		t.Errorf("expected a host cpu mismatch pin, got %+v", r.Broken())
	}
}

func TestVerifyHostMismatchWarnsWhenAllowed(t *testing.T) {
	a := matchingActuals()
	a.Host.CPU = "Intel Xeon"

	r := Verify(sample(), a, true)
	if !r.OK() {
		t.Fatalf("allowHostMismatch should downgrade to a warning; broken: %+v", r.Broken())
	}
	if !r.HostMismatch {
		t.Error("HostMismatch should still report the difference even when allowed")
	}
	if len(r.Warnings) == 0 {
		t.Fatal("expected a warning under allowHostMismatch")
	}
	if !strings.Contains(r.Warnings[0], "host mismatch allowed") {
		t.Errorf("warning text = %q", r.Warnings[0])
	}
}

// TestVerifyHostMismatchDoesNotMaskOtherFailures checks that allowing a host
// mismatch still fails the run when a real pin like a dataset checksum broke.
func TestVerifyHostMismatchDoesNotMaskOtherFailures(t *testing.T) {
	a := matchingActuals()
	a.Host.OS = "darwin"
	d := a.Datasets["deep-1m-768"]
	d.GroundTruthSHA256 = "00ff"
	a.Datasets["deep-1m-768"] = d

	r := Verify(sample(), a, true)
	if r.OK() {
		t.Fatal("a broken ground-truth pin must still fail even under allowHostMismatch")
	}
	if len(r.Warnings) == 0 {
		t.Error("host mismatch should still warn")
	}
}
