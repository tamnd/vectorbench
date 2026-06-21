package dataset

import "fmt"

// RegistryEntry declares one dataset the suite can benchmark. It is the static
// declaration checked into the suite, distinct from the Manifest the cache writes
// after a download: the entry holds what is known before any fetch, the manifest
// holds what was learned after. See bench spec doc 04 section 11.1.
type RegistryEntry struct {
	ID           string
	BaseCount    int64
	QueryCount   int64
	Dim          int    // 0 means read from the file header
	Component    string // float32 | uint8 | int8 | int32 | sparse | set
	Metric       string // l2 | ip | cosine | jaccard
	GroundTruthK int    // stored ground-truth k, 100 for almost all
	ReportK      int    // default recall@k for headline reporting
	QueryDist    string // in-distribution | ood | filtered | streaming
	Format       string // fvecs | bvecs | ivecs | fbin | u8bin | i8bin | ibin | hdf5 | npy | csr
	MemoryRegime string // in-ram | larger-than-ram
	Files        []FileSpec
	License      string
	Citation     string
	Derived      *Derivation
	Notes        string
}

// FileSpec is one downloadable artifact of a dataset. The hashes are frozen into
// the manifest on the first verified download; an entry may ship with them empty
// when the upstream mirror does not publish a checksum, in which case the cache
// records the verified hash on first fetch and refuses any later byte that does
// not match it. See doc 04 section 6.3.
type FileSpec struct {
	Role             string   // base | query | learn | groundtruth | metadata
	Mirrors          []string // ordered download URLs
	SHA256           string   // canonical (decompressed) content hash
	CompressedSHA256 string   // hash of the compressed download, if compressed
	Bytes            int64    // expected canonical size, 0 if unknown until fetch
	Compression      string   // "" | gzip | zstd | tar
}

// Derivation records how a derived set was produced, so a prefix, subsample, or
// synthetic set is reproducible from its parent and seed. See doc 04 section 11.1.
type Derivation struct {
	Kind   string // prefix | random-subsample | synthetic | filtered | runbook
	Parent string // parent dataset id, empty for pure-synthetic
	Start  int64  // prefix row range start
	End    int64  // prefix row range end
	Seed   uint64 // subsample / synthetic / runbook seed
	Params string // generator parameters as JSON, for synthetic and runbook kinds
}

// Valid component, metric, format, query-distribution, and regime tokens. The
// registry is checked against these so a typo fails at startup, not mid-run.
var (
	validComponents = set("float32", "uint8", "int8", "int32", "sparse", "set")
	validMetrics    = set("l2", "ip", "cosine", "jaccard")
	validFormats    = set("fvecs", "bvecs", "ivecs", "fbin", "u8bin", "i8bin", "ibin", "hdf5", "npy", "csr")
	validQueryDist  = set("in-distribution", "ood", "filtered", "streaming")
	validRegimes    = set("in-ram", "larger-than-ram")
	validDerivKinds = set("prefix", "random-subsample", "synthetic", "filtered", "runbook")
)

func set(items ...string) map[string]struct{} {
	m := make(map[string]struct{}, len(items))
	for _, it := range items {
		m[it] = struct{}{}
	}
	return m
}

// Validate checks one entry's tokens and internal consistency.
func (e RegistryEntry) Validate() error {
	if e.ID == "" {
		return fmt.Errorf("registry entry has empty id")
	}
	if _, ok := validComponents[e.Component]; !ok {
		return fmt.Errorf("%s: bad component %q", e.ID, e.Component)
	}
	if _, ok := validMetrics[e.Metric]; !ok {
		return fmt.Errorf("%s: bad metric %q", e.ID, e.Metric)
	}
	if _, ok := validFormats[e.Format]; !ok {
		return fmt.Errorf("%s: bad format %q", e.ID, e.Format)
	}
	if _, ok := validQueryDist[e.QueryDist]; !ok {
		return fmt.Errorf("%s: bad query distribution %q", e.ID, e.QueryDist)
	}
	if _, ok := validRegimes[e.MemoryRegime]; !ok {
		return fmt.Errorf("%s: bad memory regime %q", e.ID, e.MemoryRegime)
	}
	if e.GroundTruthK <= 0 {
		return fmt.Errorf("%s: ground-truth k must be positive", e.ID)
	}
	if e.ReportK <= 0 || e.ReportK > e.GroundTruthK {
		return fmt.Errorf("%s: report k %d must be in 1..%d", e.ID, e.ReportK, e.GroundTruthK)
	}
	if e.Derived != nil {
		if _, ok := validDerivKinds[e.Derived.Kind]; !ok {
			return fmt.Errorf("%s: bad derivation kind %q", e.ID, e.Derived.Kind)
		}
	}
	return nil
}

// Registry returns the standard dataset registry. Mirror URLs are the public
// sources cited in doc 04 section 11.4; checksums are frozen into the manifest on
// the first verified download where the upstream does not publish one.
func Registry() []RegistryEntry {
	return append(standardDatasets(), derivedDatasets()...)
}

// Lookup finds a registry entry by id.
func Lookup(id string) (RegistryEntry, bool) {
	for _, e := range Registry() {
		if e.ID == id {
			return e, true
		}
	}
	return RegistryEntry{}, false
}

func standardDatasets() []RegistryEntry {
	const annBenchmarks = "http://ann-benchmarks.com/"
	return []RegistryEntry{
		{
			ID: "sift-1m", BaseCount: 1_000_000, QueryCount: 10_000, Dim: 128,
			Component: "float32", Metric: "l2", GroundTruthK: 100, ReportK: 10,
			QueryDist: "in-distribution", Format: "fvecs", MemoryRegime: "in-ram",
			Files: []FileSpec{
				{Role: "base", Mirrors: []string{"ftp://ftp.irisa.fr/local/texmex/corpus/sift.tar.gz"}, Compression: "tar"},
			},
			License: "registry:texmex-research", Citation: "Jegou et al., TEXMEX corpus (corpus-texmex.irisa.fr)",
		},
		{
			ID: "gist-1m", BaseCount: 1_000_000, QueryCount: 1_000, Dim: 960,
			Component: "float32", Metric: "l2", GroundTruthK: 100, ReportK: 10,
			QueryDist: "in-distribution", Format: "fvecs", MemoryRegime: "in-ram",
			Files: []FileSpec{
				{Role: "base", Mirrors: []string{"ftp://ftp.irisa.fr/local/texmex/corpus/gist.tar.gz"}, Compression: "tar"},
			},
			License: "registry:texmex-research", Citation: "TEXMEX corpus (corpus-texmex.irisa.fr)",
		},
		{
			ID: "bigann-1b", BaseCount: 1_000_000_000, QueryCount: 10_000, Dim: 128,
			Component: "uint8", Metric: "l2", GroundTruthK: 1000, ReportK: 10,
			QueryDist: "in-distribution", Format: "bvecs", MemoryRegime: "larger-than-ram",
			Files: []FileSpec{
				{Role: "base", Mirrors: []string{"ftp://ftp.irisa.fr/local/texmex/corpus/bigann_base.bvecs.gz"}, Compression: "gzip"},
				{Role: "query", Mirrors: []string{"ftp://ftp.irisa.fr/local/texmex/corpus/bigann_query.bvecs.gz"}, Compression: "gzip"},
			},
			License: "registry:texmex-research", Citation: "Jegou et al., BIGANN (arxiv.org/abs/1102.3828)",
		},
		{
			ID: "glove-25-angular", BaseCount: 1_183_514, QueryCount: 10_000, Dim: 25,
			Component: "float32", Metric: "cosine", GroundTruthK: 100, ReportK: 10,
			QueryDist: "in-distribution", Format: "hdf5", MemoryRegime: "in-ram",
			Files:   []FileSpec{{Role: "base", Mirrors: []string{annBenchmarks + "glove-25-angular.hdf5"}}},
			License: "registry:pddl-glove", Citation: "Pennington et al., GloVe (nlp.stanford.edu/projects/glove)",
		},
		{
			ID: "glove-50-angular", BaseCount: 1_183_514, QueryCount: 10_000, Dim: 50,
			Component: "float32", Metric: "cosine", GroundTruthK: 100, ReportK: 10,
			QueryDist: "in-distribution", Format: "hdf5", MemoryRegime: "in-ram",
			Files:   []FileSpec{{Role: "base", Mirrors: []string{annBenchmarks + "glove-50-angular.hdf5"}}},
			License: "registry:pddl-glove", Citation: "GloVe (nlp.stanford.edu/projects/glove)",
		},
		{
			ID: "glove-100-angular", BaseCount: 1_183_514, QueryCount: 10_000, Dim: 100,
			Component: "float32", Metric: "cosine", GroundTruthK: 100, ReportK: 10,
			QueryDist: "in-distribution", Format: "hdf5", MemoryRegime: "in-ram",
			Files:   []FileSpec{{Role: "base", Mirrors: []string{annBenchmarks + "glove-100-angular.hdf5"}}},
			License: "registry:pddl-glove", Citation: "GloVe (nlp.stanford.edu/projects/glove)",
		},
		{
			ID: "glove-200-angular", BaseCount: 1_183_514, QueryCount: 10_000, Dim: 200,
			Component: "float32", Metric: "cosine", GroundTruthK: 100, ReportK: 10,
			QueryDist: "in-distribution", Format: "hdf5", MemoryRegime: "in-ram",
			Files:   []FileSpec{{Role: "base", Mirrors: []string{annBenchmarks + "glove-200-angular.hdf5"}}},
			License: "registry:pddl-glove", Citation: "GloVe (nlp.stanford.edu/projects/glove)",
		},
		{
			ID: "deep-1b", BaseCount: 1_000_000_000, QueryCount: 10_000, Dim: 96,
			Component: "float32", Metric: "cosine", GroundTruthK: 100, ReportK: 10,
			QueryDist: "in-distribution", Format: "fbin", MemoryRegime: "larger-than-ram",
			Files:   []FileSpec{{Role: "base", Mirrors: []string{"https://big-ann-benchmarks.com/neurips21.html"}}},
			License: "registry:yandex-research", Citation: "Yandex Deep1B (big-ann-benchmarks.com/neurips21.html)",
		},
		{
			ID: "deep-image-96-angular", BaseCount: 9_990_000, QueryCount: 10_000, Dim: 96,
			Component: "float32", Metric: "cosine", GroundTruthK: 100, ReportK: 10,
			QueryDist: "in-distribution", Format: "hdf5", MemoryRegime: "in-ram",
			Files:   []FileSpec{{Role: "base", Mirrors: []string{annBenchmarks + "deep-image-96-angular.hdf5"}}},
			License: "registry:yandex-research", Citation: "Yandex Deep (ann-benchmarks mirror)",
		},
		{
			ID: "nytimes-256-angular", BaseCount: 290_000, QueryCount: 10_000, Dim: 256,
			Component: "float32", Metric: "cosine", GroundTruthK: 100, ReportK: 10,
			QueryDist: "in-distribution", Format: "hdf5", MemoryRegime: "in-ram",
			Files:   []FileSpec{{Role: "base", Mirrors: []string{annBenchmarks + "nytimes-256-angular.hdf5"}}},
			License: "registry:uci-bow", Citation: "UCI Bag of Words, NYTimes (archive.ics.uci.edu/dataset/164)",
		},
		{
			ID: "fashion-mnist-784-euclidean", BaseCount: 60_000, QueryCount: 10_000, Dim: 784,
			Component: "float32", Metric: "l2", GroundTruthK: 100, ReportK: 10,
			QueryDist: "in-distribution", Format: "hdf5", MemoryRegime: "in-ram",
			Files:   []FileSpec{{Role: "base", Mirrors: []string{annBenchmarks + "fashion-mnist-784-euclidean.hdf5"}}},
			License: "MIT", Citation: "Zalando Fashion-MNIST (github.com/zalandoresearch/fashion-mnist)",
		},
		{
			ID: "mnist-784-euclidean", BaseCount: 60_000, QueryCount: 10_000, Dim: 784,
			Component: "float32", Metric: "l2", GroundTruthK: 100, ReportK: 10,
			QueryDist: "in-distribution", Format: "hdf5", MemoryRegime: "in-ram",
			Files:   []FileSpec{{Role: "base", Mirrors: []string{annBenchmarks + "mnist-784-euclidean.hdf5"}}},
			License: "registry:mnist-research", Citation: "LeCun et al., MNIST (ann-benchmarks mirror)",
		},
		{
			ID: "lastfm-64-dot", BaseCount: 292_385, QueryCount: 50_000, Dim: 65,
			Component: "float32", Metric: "cosine", GroundTruthK: 100, ReportK: 10,
			QueryDist: "in-distribution", Format: "hdf5", MemoryRegime: "in-ram",
			Files:   []FileSpec{{Role: "base", Mirrors: []string{annBenchmarks + "lastfm-64-dot.hdf5"}}},
			License: "registry:lastfm-research", Citation: "LastFM (ann-benchmarks mirror)",
			Notes:   "max-inner-product set; the 65th dimension augments the 64-dim embedding for the MIPS-to-cosine reduction",
		},
		{
			ID: "kosarak-jaccard", BaseCount: 74_962, QueryCount: 500, Dim: 27_983,
			Component: "set", Metric: "jaccard", GroundTruthK: 100, ReportK: 10,
			QueryDist: "in-distribution", Format: "hdf5", MemoryRegime: "in-ram",
			Files:   []FileSpec{{Role: "base", Mirrors: []string{annBenchmarks + "kosarak-jaccard.hdf5"}}},
			License: "registry:fimi", Citation: "Kosarak click-stream, FIMI (fimi.uantwerpen.be/data)",
		},
		{
			ID: "msturing-1b", BaseCount: 1_000_000_000, QueryCount: 100_000, Dim: 100,
			Component: "float32", Metric: "l2", GroundTruthK: 100, ReportK: 10,
			QueryDist: "in-distribution", Format: "fbin", MemoryRegime: "larger-than-ram",
			Files:   []FileSpec{{Role: "base", Mirrors: []string{"https://big-ann-benchmarks.com/neurips21.html"}}},
			License: "registry:microsoft-research", Citation: "MS-Turing (big-ann-benchmarks.com/neurips21.html)",
		},
		{
			ID: "spacev-1b", BaseCount: 1_000_000_000, QueryCount: 29_316, Dim: 100,
			Component: "int8", Metric: "l2", GroundTruthK: 100, ReportK: 10,
			QueryDist: "in-distribution", Format: "i8bin", MemoryRegime: "larger-than-ram",
			Files:   []FileSpec{{Role: "base", Mirrors: []string{"https://big-ann-benchmarks.com/neurips21.html"}}},
			License: "registry:microsoft-research", Citation: "MS-SpaceV (big-ann-benchmarks.com/neurips21.html)",
		},
		{
			ID: "text2image-1b", BaseCount: 1_000_000_000, QueryCount: 100_000, Dim: 200,
			Component: "float32", Metric: "ip", GroundTruthK: 100, ReportK: 10,
			QueryDist: "ood", Format: "fbin", MemoryRegime: "larger-than-ram",
			Files:   []FileSpec{{Role: "base", Mirrors: []string{"https://big-ann-benchmarks.com/neurips21.html"}}},
			License: "registry:yandex-research", Citation: "Yandex Text-to-Image (big-ann-benchmarks.com/neurips21.html)",
			Notes:   "out-of-distribution: image base vectors, text query vectors",
		},
		{
			ID: "yfcc-10m-filtered", BaseCount: 10_000_000, QueryCount: 100_000, Dim: 192,
			Component: "uint8", Metric: "l2", GroundTruthK: 100, ReportK: 10,
			QueryDist: "filtered", Format: "fbin", MemoryRegime: "in-ram",
			Files: []FileSpec{
				{Role: "base", Mirrors: []string{"https://big-ann-benchmarks.com/neurips23.html"}},
				{Role: "metadata", Mirrors: []string{"https://big-ann-benchmarks.com/neurips23.html"}, Compression: "gzip"},
			},
			License: "registry:yfcc-cc", Citation: "YFCC-100M filtered track (big-ann-benchmarks.com/neurips23.html)",
			Notes:   "CLIP base with per-vector tag predicates carried as a CSR 0/1 metadata matrix",
		},
		{
			ID: "sparse-msmarco-full", BaseCount: 8_841_823, QueryCount: 6_980, Dim: 100_000,
			Component: "sparse", Metric: "ip", GroundTruthK: 100, ReportK: 10,
			QueryDist: "in-distribution", Format: "csr", MemoryRegime: "in-ram",
			Files:   []FileSpec{{Role: "base", Mirrors: []string{"https://github.com/harsha-simhadri/big-ann-benchmarks/blob/main/dataset_preparation/sparse_dataset.md"}, Compression: "gzip"}},
			License: "registry:msmarco", Citation: "MS-MARCO SPLADE sparse (microsoft.github.io/msmarco, github.com/naver/splade)",
			Notes:   "report recall@10; stores top-100",
		},
	}
}

// derivedDatasets are the subsets and synthetic sets produced from a parent or a
// seed. Each carries a Derivation so it reproduces. See doc 04 sections 7 and 11.
func derivedDatasets() []RegistryEntry {
	return []RegistryEntry{
		{
			ID: "bigann-10m", BaseCount: 10_000_000, QueryCount: 10_000, Dim: 128,
			Component: "uint8", Metric: "l2", GroundTruthK: 1000, ReportK: 10,
			QueryDist: "in-distribution", Format: "bvecs", MemoryRegime: "in-ram",
			Derived: &Derivation{Kind: "prefix", Parent: "bigann-1b", Start: 0, End: 10_000_000},
			License: "registry:texmex-research", Citation: "BIGANN 10M prefix",
			Notes:   "first 10M rows of bigann-1b, verified against the published 10M ground truth",
		},
		{
			ID: "bigann-100m", BaseCount: 100_000_000, QueryCount: 10_000, Dim: 128,
			Component: "uint8", Metric: "l2", GroundTruthK: 1000, ReportK: 10,
			QueryDist: "in-distribution", Format: "bvecs", MemoryRegime: "larger-than-ram",
			Derived: &Derivation{Kind: "prefix", Parent: "bigann-1b", Start: 0, End: 100_000_000},
			License: "registry:texmex-research", Citation: "BIGANN 100M prefix",
		},
		{
			ID: "deep-10m", BaseCount: 10_000_000, QueryCount: 10_000, Dim: 96,
			Component: "float32", Metric: "cosine", GroundTruthK: 100, ReportK: 10,
			QueryDist: "in-distribution", Format: "fbin", MemoryRegime: "in-ram",
			Derived: &Derivation{Kind: "prefix", Parent: "deep-1b", Start: 0, End: 10_000_000},
			License: "registry:yandex-research", Citation: "Deep10M prefix of Deep1B",
		},
		{
			ID: "deep-1m", BaseCount: 1_000_000, QueryCount: 10_000, Dim: 96,
			Component: "float32", Metric: "cosine", GroundTruthK: 100, ReportK: 10,
			QueryDist: "in-distribution", Format: "fbin", MemoryRegime: "in-ram",
			Derived: &Derivation{Kind: "prefix", Parent: "deep-1b", Start: 0, End: 1_000_000},
			License: "registry:yandex-research", Citation: "Deep1M prefix of Deep1B",
		},
		{
			ID: "text2image-10m", BaseCount: 10_000_000, QueryCount: 100_000, Dim: 200,
			Component: "float32", Metric: "ip", GroundTruthK: 100, ReportK: 10,
			QueryDist: "ood", Format: "fbin", MemoryRegime: "in-ram",
			Derived: &Derivation{Kind: "prefix", Parent: "text2image-1b", Start: 0, End: 10_000_000},
			License: "registry:yandex-research", Citation: "Text-to-Image 10M slice",
		},
		{
			ID: "synthetic-1m-768", BaseCount: 1_000_000, QueryCount: 10_000, Dim: 768,
			Component: "float32", Metric: "cosine", GroundTruthK: 100, ReportK: 10,
			QueryDist: "in-distribution", Format: "fbin", MemoryRegime: "in-ram",
			Derived: &Derivation{
				Kind: "synthetic", Seed: 768_1_000_000,
				Params: `{"generator":"mixture-of-gaussians","dim":768,"clusters":1000,"normalize":true,"on-unit-sphere":true}`,
			},
			License: "registry:synthetic", Citation: "vectorbench synthetic-1m-768 (seeded, labelled synthetic)",
			Notes:   "the SLO-check set for vec; generated, content-addressed, and always labelled synthetic so it is never compared to a published run",
		},
	}
}
