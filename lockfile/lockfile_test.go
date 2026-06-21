package lockfile

import (
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"
)

// sample builds a lockfile with one of each engine bridge and one fully-pinned
// dataset, so the tests exercise the omitempty fields too.
func sample() *Lockfile {
	return Generate(Inputs{
		GeneratedAt: time.Date(2026, 6, 20, 21, 55, 0, 0, time.UTC),
		Tool:        Tool{Version: "v0.4.0", GitSHA: "1a2b3c4d", Go: "go1.26.4"},
		Host:        Host{CPU: "AMD Ryzen 9 7950X", Cores: 16, RAMGB: 64, OS: "linux", Arch: "amd64"},
		PlanSHA256:  "9f2ac1",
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
	})
}

func TestGenerateAssemblesDocumentedFields(t *testing.T) {
	l := sample()
	if l.LockfileVersion != CurrentVersion {
		t.Errorf("lockfile_version = %d, want %d", l.LockfileVersion, CurrentVersion)
	}
	if !l.GeneratedAt.Equal(time.Date(2026, 6, 20, 21, 55, 0, 0, time.UTC)) {
		t.Errorf("generated_at = %v", l.GeneratedAt)
	}
	if l.Tool.Version != "v0.4.0" || l.Tool.GitSHA != "1a2b3c4d" || l.Tool.Go != "go1.26.4" {
		t.Errorf("tool = %+v", l.Tool)
	}
	if l.Host.CPU != "AMD Ryzen 9 7950X" || l.Host.Cores != 16 || l.Host.RAMGB != 64 || l.Host.OS != "linux" {
		t.Errorf("host = %+v", l.Host)
	}
	if l.PlanSHA256 != "9f2ac1" || l.EffectiveConfigSHA256 != "be0177" {
		t.Errorf("plan/config sha = %q / %q", l.PlanSHA256, l.EffectiveConfigSHA256)
	}
	if l.Engines["vec"].Build != "pure-go" || l.Engines["vec"].Version != "v0.4.0" {
		t.Errorf("vec pin = %+v", l.Engines["vec"])
	}
	if l.Engines["faiss-hnsw"].LibrarySHA256 != "ab12ff" {
		t.Errorf("faiss pin = %+v", l.Engines["faiss-hnsw"])
	}
	if l.Engines["qdrant"].Digest != "sha256:7c9102" {
		t.Errorf("qdrant pin = %+v", l.Engines["qdrant"])
	}
	if l.Datasets["deep-1m-768"].GroundTruthK != 100 {
		t.Errorf("dataset pin = %+v", l.Datasets["deep-1m-768"])
	}
}

func TestGenerateCopiesMaps(t *testing.T) {
	engines := map[string]EnginePin{"vec": {Version: "v0.4.0"}}
	l := Generate(Inputs{Engines: engines})
	engines["vec"] = EnginePin{Version: "tampered"}
	if l.Engines["vec"].Version != "v0.4.0" {
		t.Errorf("generate did not copy the engines map; got %q", l.Engines["vec"].Version)
	}
}

func TestYAMLRoundTrip(t *testing.T) {
	l := sample()
	b, err := l.MarshalYAML()
	if err != nil {
		t.Fatal(err)
	}
	got, err := Unmarshal(b)
	if err != nil {
		t.Fatal(err)
	}
	assertSameValues(t, l, got)
}

func TestJSONRoundTrip(t *testing.T) {
	l := sample()
	b, err := l.MarshalJSON()
	if err != nil {
		t.Fatal(err)
	}
	if !strings.HasPrefix(strings.TrimLeft(string(b), " \t\r\n"), "{") {
		t.Fatalf("json did not start with a brace: %q", b[:1])
	}
	got, err := Unmarshal(b)
	if err != nil {
		t.Fatal(err)
	}
	assertSameValues(t, l, got)
}

// TestYAMLAndJSONAgree checks that the two encodings round-trip to identical
// field values, so a lockfile means the same thing in either format.
func TestYAMLAndJSONAgree(t *testing.T) {
	l := sample()
	yb, err := l.MarshalYAML()
	if err != nil {
		t.Fatal(err)
	}
	jb, err := l.MarshalJSON()
	if err != nil {
		t.Fatal(err)
	}
	fromYAML, err := Unmarshal(yb)
	if err != nil {
		t.Fatal(err)
	}
	fromJSON, err := Unmarshal(jb)
	if err != nil {
		t.Fatal(err)
	}
	assertSameValues(t, fromYAML, fromJSON)
}

func assertSameValues(t *testing.T, want, got *Lockfile) {
	t.Helper()
	if got.LockfileVersion != want.LockfileVersion {
		t.Errorf("version: got %d want %d", got.LockfileVersion, want.LockfileVersion)
	}
	if !got.GeneratedAt.Equal(want.GeneratedAt) {
		t.Errorf("generated_at: got %v want %v", got.GeneratedAt, want.GeneratedAt)
	}
	if got.Tool != want.Tool {
		t.Errorf("tool: got %+v want %+v", got.Tool, want.Tool)
	}
	if got.Host != want.Host {
		t.Errorf("host: got %+v want %+v", got.Host, want.Host)
	}
	if got.PlanSHA256 != want.PlanSHA256 {
		t.Errorf("plan_sha256: got %q want %q", got.PlanSHA256, want.PlanSHA256)
	}
	if got.EffectiveConfigSHA256 != want.EffectiveConfigSHA256 {
		t.Errorf("effective_config_sha256: got %q want %q", got.EffectiveConfigSHA256, want.EffectiveConfigSHA256)
	}
	if len(got.Engines) != len(want.Engines) {
		t.Fatalf("engines len: got %d want %d", len(got.Engines), len(want.Engines))
	}
	for id, w := range want.Engines {
		if got.Engines[id] != w {
			t.Errorf("engine %s: got %+v want %+v", id, got.Engines[id], w)
		}
	}
	if len(got.Datasets) != len(want.Datasets) {
		t.Fatalf("datasets len: got %d want %d", len(got.Datasets), len(want.Datasets))
	}
	for id, w := range want.Datasets {
		if got.Datasets[id] != w {
			t.Errorf("dataset %s: got %+v want %+v", id, got.Datasets[id], w)
		}
	}
}

func TestDigestStableAcrossReserialization(t *testing.T) {
	l := sample()
	d1, err := l.Digest()
	if err != nil {
		t.Fatal(err)
	}
	// Round-trip through YAML and digest again; the value must not change.
	b, err := l.MarshalYAML()
	if err != nil {
		t.Fatal(err)
	}
	l2, err := Unmarshal(b)
	if err != nil {
		t.Fatal(err)
	}
	d2, err := l2.Digest()
	if err != nil {
		t.Fatal(err)
	}
	if d1 != d2 {
		t.Errorf("digest changed across reserialization: %s vs %s", d1, d2)
	}
	if len(d1) != 64 {
		t.Errorf("digest is not a hex sha256: %q", d1)
	}
}

func TestDigestChangesWhenPinChanges(t *testing.T) {
	base := sample()
	d0, err := base.Digest()
	if err != nil {
		t.Fatal(err)
	}

	mutators := map[string]func(*Lockfile){
		"plan":    func(l *Lockfile) { l.PlanSHA256 = "different" },
		"engine":  func(l *Lockfile) { l.Engines["vec"] = EnginePin{Version: "v9.9.9"} },
		"dataset": func(l *Lockfile) { p := l.Datasets["deep-1m-768"]; p.BaseSHA256 = "00ab"; l.Datasets["deep-1m-768"] = p },
		"config":  func(l *Lockfile) { l.EffectiveConfigSHA256 = "00ff" },
		"tool":    func(l *Lockfile) { l.Tool.GitSHA = "deadbeef" },
		"host":    func(l *Lockfile) { l.Host.CPU = "Intel" },
	}
	for name, mut := range mutators {
		l := sample()
		mut(l)
		d, err := l.Digest()
		if err != nil {
			t.Fatal(err)
		}
		if d == d0 {
			t.Errorf("digest unchanged after mutating %s", name)
		}
	}
}

func TestUnmarshalRejectsGarbage(t *testing.T) {
	if _, err := Unmarshal([]byte("{ not json")); err == nil {
		t.Error("expected an error on malformed json")
	}
}

func TestFileSHA256(t *testing.T) {
	dir := t.TempDir()
	p := filepath.Join(dir, "f")
	if err := os.WriteFile(p, []byte("hello"), 0o644); err != nil {
		t.Fatal(err)
	}
	got, err := FileSHA256(p)
	if err != nil {
		t.Fatal(err)
	}
	// sha256("hello").
	const want = "2cf24dba5fb0a30e26e83b2ac5b9e29e1b161e5c1fa7425e73043362938b9824"
	if got != want {
		t.Errorf("FileSHA256 = %q want %q", got, want)
	}
	if SHA256Bytes([]byte("hello")) != want {
		t.Errorf("SHA256Bytes disagrees with FileSHA256")
	}
}

func TestHostFromRuntime(t *testing.T) {
	h := HostFromRuntime("Apple M1", 16)
	if h.CPU != "Apple M1" || h.RAMGB != 16 {
		t.Errorf("passed-in fields not set: %+v", h)
	}
	if h.OS == "" || h.Arch == "" || h.Cores <= 0 {
		t.Errorf("runtime fields not filled: %+v", h)
	}
}
