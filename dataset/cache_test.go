package dataset

import (
	"bytes"
	"compress/gzip"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"testing"
)

// localFetcher serves URLs from an in-memory map, so the cache mechanics run
// without network.
type localFetcher struct{ files map[string][]byte }

func (l *localFetcher) Fetch(url string, w io.Writer) error {
	b, ok := l.files[url]
	if !ok {
		return fmt.Errorf("no such url %q", url)
	}
	_, err := w.Write(b)
	return err
}

func newCache(t *testing.T) *Cache {
	t.Helper()
	c, err := NewCache(t.TempDir())
	if err != nil {
		t.Fatal(err)
	}
	return c
}

func TestStoreReaderContentAddressed(t *testing.T) {
	c := newCache(t)
	data := []byte("hello vectors")
	sum, n, err := c.StoreReader(bytes.NewReader(data))
	if err != nil {
		t.Fatal(err)
	}
	if n != int64(len(data)) {
		t.Errorf("stored %d bytes, want %d", n, len(data))
	}
	if !c.HasBlob(sum) {
		t.Fatal("blob not present after store")
	}
	// Storing identical bytes again lands on the same blob, no duplicate.
	sum2, _, err := c.StoreReader(bytes.NewReader(data))
	if err != nil {
		t.Fatal(err)
	}
	if sum2 != sum {
		t.Errorf("same bytes gave different hashes %s vs %s", sum, sum2)
	}
	got, err := os.ReadFile(c.BlobPath(sum))
	if err != nil {
		t.Fatal(err)
	}
	if !bytes.Equal(got, data) {
		t.Errorf("blob content = %q, want %q", got, data)
	}
}

func TestStoreVerifiedRejectsMismatch(t *testing.T) {
	c := newCache(t)
	_, _, err := c.StoreVerified(bytes.NewReader([]byte("x")), "deadbeef")
	if err == nil {
		t.Fatal("expected hash mismatch to be rejected")
	}
}

func TestMaterializeGzipAndPlain(t *testing.T) {
	base := []byte("base vectors payload")
	query := []byte("query vectors payload")
	var gz bytes.Buffer
	gw := gzip.NewWriter(&gz)
	gw.Write(base)
	gw.Close()

	fetch := &localFetcher{files: map[string][]byte{
		"mem://base.gz": gz.Bytes(),
		"mem://query":   query,
	}}
	c := newCache(t)
	c.Fetcher = fetch

	e := RegistryEntry{
		ID: "demo", BaseCount: 1, QueryCount: 1, Dim: 4,
		Component: "float32", Metric: "l2", GroundTruthK: 100, ReportK: 10,
		QueryDist: "in-distribution", Format: "fbin", MemoryRegime: "in-ram",
		Files: []FileSpec{
			{Role: "base", Mirrors: []string{"mem://base.gz"}, Compression: "gzip"},
			{Role: "query", Mirrors: []string{"mem://query"}},
		},
		License: "registry:test", Citation: "test",
	}
	m, err := c.Materialize(e)
	if err != nil {
		t.Fatal(err)
	}
	if m.TieRule != "rel-eps:1e-6" {
		t.Errorf("tie rule = %q", m.TieRule)
	}
	if len(m.Files) != 2 {
		t.Fatalf("manifest has %d files", len(m.Files))
	}
	// The base symlink resolves to the decompressed canonical bytes.
	linked, err := os.ReadFile(filepath.Join(c.Root, "datasets", "demo", "base"))
	if err != nil {
		t.Fatal(err)
	}
	if !bytes.Equal(linked, base) {
		t.Errorf("linked base = %q, want decompressed %q", linked, base)
	}
	// Manifest round-trips.
	again, err := c.ReadManifest("demo")
	if err != nil {
		t.Fatal(err)
	}
	if again.ID != "demo" || again.Files[0].SHA256 != m.Files[0].SHA256 {
		t.Errorf("manifest round-trip mismatch")
	}
	// Verify passes on a clean cache.
	if err := c.Verify(); err != nil {
		t.Errorf("verify on clean cache: %v", err)
	}
}

func TestMaterializeMirrorFallback(t *testing.T) {
	payload := []byte("the real bytes")
	fetch := &localFetcher{files: map[string][]byte{
		"mem://good": payload,
	}}
	c := newCache(t)
	c.Fetcher = fetch
	e := RegistryEntry{
		ID: "fallback", BaseCount: 1, QueryCount: 1, Dim: 1,
		Component: "float32", Metric: "l2", GroundTruthK: 100, ReportK: 10,
		QueryDist: "in-distribution", Format: "fbin", MemoryRegime: "in-ram",
		Files: []FileSpec{
			{Role: "base", Mirrors: []string{"mem://missing", "mem://good"}},
		},
		License: "registry:test", Citation: "test",
	}
	if _, err := c.Materialize(e); err != nil {
		t.Fatalf("expected fallback to second mirror to succeed: %v", err)
	}
}

func TestVerifyDetectsDrift(t *testing.T) {
	fetch := &localFetcher{files: map[string][]byte{"mem://b": []byte("payload")}}
	c := newCache(t)
	c.Fetcher = fetch
	e := RegistryEntry{
		ID: "drift", BaseCount: 1, QueryCount: 1, Dim: 1,
		Component: "uint8", Metric: "l2", GroundTruthK: 100, ReportK: 10,
		QueryDist: "in-distribution", Format: "bvecs", MemoryRegime: "in-ram",
		Files:   []FileSpec{{Role: "base", Mirrors: []string{"mem://b"}}},
		License: "registry:test", Citation: "test",
	}
	m, err := c.Materialize(e)
	if err != nil {
		t.Fatal(err)
	}
	// Corrupt the blob behind the manifest.
	if err := os.WriteFile(c.BlobPath(m.Files[0].SHA256), []byte("tampered"), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := c.Verify(); err == nil {
		t.Fatal("expected verify to detect the tampered blob")
	}
}

func TestEvictKeepsCurrentRun(t *testing.T) {
	c := newCache(t)
	c.Fetcher = &localFetcher{files: map[string][]byte{
		"mem://a": bytes.Repeat([]byte("a"), 1000),
		"mem://b": bytes.Repeat([]byte("b"), 1000),
	}}
	mk := func(id, url string) {
		e := RegistryEntry{
			ID: id, BaseCount: 1, QueryCount: 1, Dim: 1,
			Component: "uint8", Metric: "l2", GroundTruthK: 100, ReportK: 10,
			QueryDist: "in-distribution", Format: "bvecs", MemoryRegime: "in-ram",
			Files:   []FileSpec{{Role: "base", Mirrors: []string{url}}},
			License: "registry:test", Citation: "test",
		}
		if _, err := c.Materialize(e); err != nil {
			t.Fatal(err)
		}
	}
	mk("ds-a", "mem://a")
	mk("ds-b", "mem://b")
	c.MaxBytes = 1500 // room for one dataset, not both
	if err := c.Evict(map[string]bool{"ds-b": true}); err != nil {
		t.Fatal(err)
	}
	// ds-b is the current run and must survive; ds-a is evicted.
	if _, err := c.ReadManifest("ds-b"); err != nil {
		t.Errorf("kept dataset was evicted: %v", err)
	}
	if _, err := c.ReadManifest("ds-a"); err == nil {
		t.Errorf("expected ds-a to be evicted")
	}
}

func TestUnknownCompressionFailsLoud(t *testing.T) {
	c := newCache(t)
	c.Fetcher = &localFetcher{files: map[string][]byte{"mem://z": []byte("zstd bytes")}}
	e := RegistryEntry{
		ID: "zstd-ds", BaseCount: 1, QueryCount: 1, Dim: 1,
		Component: "float32", Metric: "l2", GroundTruthK: 100, ReportK: 10,
		QueryDist: "in-distribution", Format: "fbin", MemoryRegime: "in-ram",
		Files:   []FileSpec{{Role: "base", Mirrors: []string{"mem://z"}, Compression: "zstd"}},
		License: "registry:test", Citation: "test",
	}
	if _, err := c.Materialize(e); err == nil {
		t.Fatal("expected unregistered zstd to fail loud")
	}
	// After registering a zstd decompressor the same fetch succeeds.
	c.RegisterDecompressor("zstd", func(r io.Reader) (io.Reader, error) { return r, nil })
	if _, err := c.Materialize(e); err != nil {
		t.Fatalf("after registering zstd: %v", err)
	}
}

func TestResolveRoot(t *testing.T) {
	if got := ResolveRoot("/explicit"); got != "/explicit" {
		t.Errorf("override ignored: %q", got)
	}
	t.Setenv("VECTORBENCH_CACHE", "/from/env")
	if got := ResolveRoot(""); got != "/from/env" {
		t.Errorf("env ignored: %q", got)
	}
}
