package dataset

import "testing"

func TestRegistryWellFormed(t *testing.T) {
	reg := Registry()
	if len(reg) == 0 {
		t.Fatal("registry is empty")
	}
	seen := map[string]bool{}
	ids := map[string]bool{}
	for _, e := range reg {
		ids[e.ID] = true
	}
	for _, e := range reg {
		if seen[e.ID] {
			t.Errorf("duplicate id %q", e.ID)
		}
		seen[e.ID] = true
		if err := e.Validate(); err != nil {
			t.Errorf("invalid entry: %v", err)
		}
		if e.Derived != nil && e.Derived.Parent != "" {
			if !ids[e.Derived.Parent] {
				t.Errorf("%s derives from unknown parent %q", e.ID, e.Derived.Parent)
			}
		}
		if e.Derived == nil && len(e.Files) == 0 {
			t.Errorf("%s has no files and is not derived", e.ID)
		}
	}
}

func TestRegistryLookup(t *testing.T) {
	e, ok := Lookup("sift-1m")
	if !ok {
		t.Fatal("sift-1m not found")
	}
	if e.Dim != 128 || e.Metric != "l2" || e.Format != "fvecs" {
		t.Errorf("sift-1m = %+v", e)
	}
	if _, ok := Lookup("does-not-exist"); ok {
		t.Error("lookup of missing id returned ok")
	}
}

func TestSyntheticIsLabelled(t *testing.T) {
	e, ok := Lookup("synthetic-1m-768")
	if !ok {
		t.Fatal("synthetic-1m-768 not found")
	}
	if e.Derived == nil || e.Derived.Kind != "synthetic" {
		t.Errorf("synthetic set is not marked synthetic: %+v", e.Derived)
	}
	if e.License != "registry:synthetic" {
		t.Errorf("synthetic license = %q", e.License)
	}
}

func TestValidateRejectsBadTokens(t *testing.T) {
	bad := RegistryEntry{
		ID: "x", Component: "float32", Metric: "nonsense", Format: "fvecs",
		QueryDist: "in-distribution", MemoryRegime: "in-ram", GroundTruthK: 100, ReportK: 10,
	}
	if err := bad.Validate(); err == nil {
		t.Fatal("expected bad metric to be rejected")
	}
}
