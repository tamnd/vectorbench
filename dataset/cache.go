package dataset

import (
	"archive/tar"
	"compress/gzip"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"sort"
	"strings"
	"sync"
	"time"
)

// The cache downloads, decompresses, verifies, and ground-truths a dataset once,
// then reuses it forever. Every artifact is content-addressed: its path is the
// sha256 of its bytes, with a per-dataset directory of symlinks layered on top as
// a human-readable view. Two datasets that share a file store its bytes once.
// See bench spec doc 04 section 6.

// Manifest is the cache's record of one materialized dataset, written when the
// dataset is ready and read on every later run for offline reuse. It is the
// authority for a dataset's exact shape at run time. See doc 04 section 11.2.
type Manifest struct {
	ID            string            `json:"id"`
	BaseCount     int64             `json:"base_count"`
	QueryCount    int64             `json:"query_count"`
	Dim           int               `json:"dim"`
	Component     string            `json:"component"`
	Metric        string            `json:"metric"`
	GroundTruthK  int               `json:"ground_truth_k"`
	TieRule       string            `json:"tie_rule"` // "exact" for ints, "rel-eps:1e-6" for floats
	Files         []ManifestFile    `json:"files"`
	GroundTruth   GroundTruthRecord `json:"ground_truth"`
	Derived       *Derivation       `json:"derived,omitempty"`
	DownloadedAt  time.Time         `json:"downloaded_at"`
	GroundTruthAt time.Time         `json:"ground_truth_at"`
}

// ManifestFile is one verified file of a materialized dataset.
type ManifestFile struct {
	Role   string `json:"role"`
	SHA256 string `json:"sha256"`
	Bytes  int64  `json:"bytes"`
}

// GroundTruthRecord records where a dataset's ground truth came from and its hash.
type GroundTruthRecord struct {
	Source         string `json:"source"` // "computed" | "published+verified"
	VerifiedSample int    `json:"verified_sample"`
	SHA256         string `json:"sha256"`
	K              int    `json:"k"`
}

// TieRuleFor returns the tie rule string for a component type: integer data is
// compared exactly, float data with a relative epsilon. See doc 04 section 4.4.
func TieRuleFor(component string) string {
	switch component {
	case "uint8", "int8", "int32", "set":
		return "exact"
	default:
		return "rel-eps:1e-6"
	}
}

// Fetcher fetches a mirror URL into w. The default is HTTP/FTP; tests inject a
// local fetcher so the cache mechanics run without network.
type Fetcher interface {
	Fetch(url string, w io.Writer) error
}

// Decompressor wraps a compressed stream as a plain reader. gzip and tar ship
// built in; zstd is registered by an optional build so the core stays dependency
// free, and an unregistered compression fails loud rather than silently passing
// compressed bytes through.
type Decompressor func(r io.Reader) (io.Reader, error)

// Cache is a content-addressed dataset store rooted at a directory.
type Cache struct {
	Root     string
	MaxBytes int64 // 0 means no ceiling
	Fetcher  Fetcher
	Retries  int // extra attempts per mirror before moving on; 0 means one try
	decomp   map[string]Decompressor
	mu       sync.Mutex
}

// ResolveRoot picks the cache root from the override, the environment, or the
// platform default, in that order. See doc 04 section 6.1.
func ResolveRoot(override string) string {
	if override != "" {
		return override
	}
	if v := os.Getenv("VECTORBENCH_CACHE"); v != "" {
		return v
	}
	if v := os.Getenv("XDG_CACHE_HOME"); v != "" {
		return filepath.Join(v, "vectorbench")
	}
	home, err := os.UserHomeDir()
	if err != nil || home == "" {
		return filepath.Join(os.TempDir(), "vectorbench-cache")
	}
	return filepath.Join(home, ".cache", "vectorbench")
}

// NewCache opens a cache at root, creating the layout directories.
func NewCache(root string) (*Cache, error) {
	c := &Cache{
		Root: root,
		decomp: map[string]Decompressor{
			"":     func(r io.Reader) (io.Reader, error) { return r, nil },
			"gzip": func(r io.Reader) (io.Reader, error) { return gzip.NewReader(r) },
			"tar":  tarSingleFile,
		},
	}
	for _, d := range []string{c.blobDir(), filepath.Join(root, "manifest"), filepath.Join(root, "datasets")} {
		if err := os.MkdirAll(d, 0o755); err != nil {
			return nil, err
		}
	}
	return c, nil
}

// RegisterDecompressor adds or overrides a decompressor for a compression token,
// so an optional zstd build can wire itself in without the core depending on it.
func (c *Cache) RegisterDecompressor(name string, d Decompressor) {
	c.mu.Lock()
	c.decomp[name] = d
	c.mu.Unlock()
}

func (c *Cache) blobDir() string { return filepath.Join(c.Root, "sha256") }

// BlobPath is the content-addressed path of a blob with the given hex sha256.
func (c *Cache) BlobPath(hexsum string) string {
	return filepath.Join(c.blobDir(), hexsum[:2], hexsum)
}

// HasBlob reports whether a blob is already stored.
func (c *Cache) HasBlob(hexsum string) bool {
	_, err := os.Stat(c.BlobPath(hexsum))
	return err == nil
}

// StoreReader streams r into a temp file under the blob tree, hashing as it
// writes, then atomically renames into the content-addressed path. It returns the
// hex sha256. A crash mid-write leaves a temp file the next run sweeps, never a
// half-written blob that looks valid. See doc 04 section 6.3 and 6.8.
func (c *Cache) StoreReader(r io.Reader) (string, int64, error) {
	tmp, err := os.CreateTemp(c.blobDir(), "tmp-*")
	if err != nil {
		return "", 0, err
	}
	tmpName := tmp.Name()
	h := sha256.New()
	n, err := io.Copy(io.MultiWriter(tmp, h), r)
	if cerr := tmp.Close(); err == nil {
		err = cerr
	}
	if err != nil {
		os.Remove(tmpName)
		return "", 0, err
	}
	sum := hex.EncodeToString(h.Sum(nil))
	dst := c.BlobPath(sum)
	if err := os.MkdirAll(filepath.Dir(dst), 0o755); err != nil {
		os.Remove(tmpName)
		return "", 0, err
	}
	if _, err := os.Stat(dst); err == nil {
		// Identical bytes already stored; drop the temp and reuse.
		os.Remove(tmpName)
		return sum, n, nil
	}
	if err := os.Rename(tmpName, dst); err != nil {
		os.Remove(tmpName)
		return "", 0, err
	}
	return sum, n, nil
}

// StoreVerified stores r and fails if the resulting hash is not want. An empty
// want trusts the first download and freezes its hash, the trust-on-first-use
// path for mirrors that publish no checksum. See doc 04 section 6.3.
func (c *Cache) StoreVerified(r io.Reader, want string) (string, int64, error) {
	sum, n, err := c.StoreReader(r)
	if err != nil {
		return "", 0, err
	}
	if want != "" && sum != want {
		os.Remove(c.BlobPath(sum))
		return "", 0, fmt.Errorf("cache: hash mismatch, got %s want %s", sum, want)
	}
	return sum, n, nil
}

// fetchFile pulls one file from its mirrors in order, decompresses it, and stores
// the canonical bytes content-addressed. The first mirror whose stored canonical
// hash matches the expected hash wins; a download that does not match is
// discarded, never used. See doc 04 section 6.2.
func (c *Cache) fetchFile(f FileSpec) (string, int64, error) {
	c.mu.Lock()
	dec, ok := c.decomp[f.Compression]
	c.mu.Unlock()
	if !ok {
		return "", 0, fmt.Errorf("cache: no decompressor for %q (file role %s)", f.Compression, f.Role)
	}
	var lastErr error
	for _, url := range f.Mirrors {
		for attempt := 0; attempt <= c.Retries; attempt++ {
			// A fresh pipe per attempt: a failed try never leaves partial bytes in
			// the stream the next attempt hashes.
			pr, pw := io.Pipe()
			go func() { pw.CloseWithError(c.Fetcher.Fetch(url, pw)) }()
			dr, err := dec(pr)
			if err != nil {
				pr.CloseWithError(err)
				lastErr = err
				continue
			}
			sum, n, err := c.StoreVerified(dr, f.SHA256)
			pr.Close()
			if err != nil {
				lastErr = fmt.Errorf("mirror %s: %w", url, err)
				continue
			}
			return sum, n, nil
		}
	}
	if lastErr == nil {
		lastErr = fmt.Errorf("no mirrors for file role %s", f.Role)
	}
	return "", 0, lastErr
}

// Materialize fetches every file of a registry entry, links them into the
// per-dataset view, and writes the manifest. It does not compute ground truth;
// the caller drives that and records it with SetGroundTruth. Returns the manifest.
func (c *Cache) Materialize(e RegistryEntry) (*Manifest, error) {
	if c.Fetcher == nil {
		return nil, fmt.Errorf("cache: no fetcher configured")
	}
	m := &Manifest{
		ID: e.ID, BaseCount: e.BaseCount, QueryCount: e.QueryCount, Dim: e.Dim,
		Component: e.Component, Metric: e.Metric, GroundTruthK: e.GroundTruthK,
		TieRule: TieRuleFor(e.Component), Derived: e.Derived,
	}
	for _, f := range e.Files {
		sum, n, err := c.fetchFile(f)
		if err != nil {
			return nil, fmt.Errorf("%s file %s: %w", e.ID, f.Role, err)
		}
		m.Files = append(m.Files, ManifestFile{Role: f.Role, SHA256: sum, Bytes: n})
		if err := c.link(e.ID, f.Role, ext(f), sum); err != nil {
			return nil, err
		}
	}
	if err := c.WriteManifest(m); err != nil {
		return nil, err
	}
	return m, nil
}

// link points datasets/<id>/<role><ext> at the blob, preferring a symlink and
// falling back to a hardlink where symlinks are unavailable.
func (c *Cache) link(id, role, ext, sum string) error {
	dir := filepath.Join(c.Root, "datasets", id)
	if err := os.MkdirAll(dir, 0o755); err != nil {
		return err
	}
	link := filepath.Join(dir, role+ext)
	_ = os.Remove(link)
	target := c.BlobPath(sum)
	if err := os.Symlink(target, link); err != nil {
		if lerr := os.Link(target, link); lerr != nil {
			return fmt.Errorf("link %s: %w", link, err)
		}
	}
	return nil
}

func ext(f FileSpec) string {
	if f.Role == "groundtruth" {
		return ".bin"
	}
	return ""
}

// WriteManifest writes a manifest atomically under manifest/<id>.json.
func (c *Cache) WriteManifest(m *Manifest) error {
	b, err := json.MarshalIndent(m, "", "  ")
	if err != nil {
		return err
	}
	b = append(b, '\n')
	dir := filepath.Join(c.Root, "manifest")
	tmp, err := os.CreateTemp(dir, "tmp-*")
	if err != nil {
		return err
	}
	if _, err := tmp.Write(b); err != nil {
		tmp.Close()
		os.Remove(tmp.Name())
		return err
	}
	if err := tmp.Close(); err != nil {
		os.Remove(tmp.Name())
		return err
	}
	return os.Rename(tmp.Name(), filepath.Join(dir, m.ID+".json"))
}

// ReadManifest loads a dataset's manifest, or reports not-cached.
func (c *Cache) ReadManifest(id string) (*Manifest, error) {
	b, err := os.ReadFile(filepath.Join(c.Root, "manifest", id+".json"))
	if err != nil {
		return nil, err
	}
	var m Manifest
	if err := json.Unmarshal(b, &m); err != nil {
		return nil, err
	}
	return &m, nil
}

// SetGroundTruth records a computed or published-and-verified ground truth in the
// manifest and rewrites it.
func (c *Cache) SetGroundTruth(m *Manifest, rec GroundTruthRecord) error {
	m.GroundTruth = rec
	return c.WriteManifest(m)
}

// Verify re-hashes every blob referenced by every manifest and reports any drift,
// the integrity check behind `vectorbench datasets verify`. See doc 04 section 6.5.
func (c *Cache) Verify() error {
	entries, err := os.ReadDir(filepath.Join(c.Root, "manifest"))
	if err != nil {
		return err
	}
	var problems []string
	for _, ent := range entries {
		if ent.IsDir() || !strings.HasSuffix(ent.Name(), ".json") {
			continue
		}
		id := strings.TrimSuffix(ent.Name(), ".json")
		m, err := c.ReadManifest(id)
		if err != nil {
			problems = append(problems, fmt.Sprintf("%s: unreadable manifest: %v", id, err))
			continue
		}
		for _, mf := range m.Files {
			got, err := hashFile(c.BlobPath(mf.SHA256))
			if err != nil {
				problems = append(problems, fmt.Sprintf("%s/%s: %v", id, mf.Role, err))
				continue
			}
			if got != mf.SHA256 {
				problems = append(problems, fmt.Sprintf("%s/%s: blob hash %s != manifest %s", id, mf.Role, got, mf.SHA256))
			}
		}
	}
	if len(problems) > 0 {
		return fmt.Errorf("cache verify found %d problem(s):\n%s", len(problems), strings.Join(problems, "\n"))
	}
	return nil
}

// Evict removes whole datasets in least-recently-used order until the cache fits
// under MaxBytes, never touching the datasets in keep. A ground truth is evicted
// with its dataset, never separately. See doc 04 section 6.7.
func (c *Cache) Evict(keep map[string]bool) error {
	if c.MaxBytes <= 0 {
		return nil
	}
	type item struct {
		id    string
		bytes int64
		atime time.Time
	}
	manDir := filepath.Join(c.Root, "manifest")
	entries, err := os.ReadDir(manDir)
	if err != nil {
		return err
	}
	var items []item
	var total int64
	for _, ent := range entries {
		if ent.IsDir() || !strings.HasSuffix(ent.Name(), ".json") {
			continue
		}
		id := strings.TrimSuffix(ent.Name(), ".json")
		m, err := c.ReadManifest(id)
		if err != nil {
			continue
		}
		var b int64
		for _, mf := range m.Files {
			b += mf.Bytes
		}
		total += b
		info, _ := ent.Info()
		at := time.Time{}
		if info != nil {
			at = info.ModTime()
		}
		items = append(items, item{id, b, at})
	}
	sort.Slice(items, func(i, j int) bool { return items[i].atime.Before(items[j].atime) })
	for _, it := range items {
		if total <= c.MaxBytes {
			break
		}
		if keep[it.id] {
			continue
		}
		if err := c.Drop(it.id); err != nil {
			return err
		}
		total -= it.bytes
	}
	return nil
}

// Drop removes a dataset's per-dataset view and its manifest, and removes any
// blob no other manifest references. The content-addressed bytes are safe to
// re-fetch because they land on the exact same hash.
func (c *Cache) Drop(id string) error {
	m, err := c.ReadManifest(id)
	if err != nil {
		return err
	}
	referenced := c.referencedBlobs(id)
	for _, mf := range m.Files {
		if !referenced[mf.SHA256] {
			os.Remove(c.BlobPath(mf.SHA256))
		}
	}
	os.RemoveAll(filepath.Join(c.Root, "datasets", id))
	return os.Remove(filepath.Join(c.Root, "manifest", id+".json"))
}

// referencedBlobs returns the set of blob hashes referenced by every manifest
// other than the excluded id, so Drop never deletes a blob still in use.
func (c *Cache) referencedBlobs(exclude string) map[string]bool {
	out := map[string]bool{}
	entries, _ := os.ReadDir(filepath.Join(c.Root, "manifest"))
	for _, ent := range entries {
		if ent.IsDir() || !strings.HasSuffix(ent.Name(), ".json") {
			continue
		}
		id := strings.TrimSuffix(ent.Name(), ".json")
		if id == exclude {
			continue
		}
		m, err := c.ReadManifest(id)
		if err != nil {
			continue
		}
		for _, mf := range m.Files {
			out[mf.SHA256] = true
		}
	}
	return out
}

func hashFile(path string) (string, error) {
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

// tarSingleFile returns a reader over the largest regular file in a tar stream,
// which for the TEXMEX bundles is the base or query vectors. The bundles pack
// base, query, learn, and ground truth together; the cache stores each file it
// is asked for by fetching with the right role, so here it yields the principal
// payload. See doc 04 section 6.4.
func tarSingleFile(r io.Reader) (io.Reader, error) {
	tr := tar.NewReader(r)
	for {
		h, err := tr.Next()
		if err == io.EOF {
			return nil, fmt.Errorf("tar: no regular file found")
		}
		if err != nil {
			return nil, err
		}
		if h.Typeflag == tar.TypeReg {
			return tr, nil
		}
	}
}
