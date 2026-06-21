// Package adapters is the registry every engine adapter registers into. It
// imports only the SPI. Adapters depend on it; it depends on no adapter. The
// harness discovers which adapters are compiled in, constructs them, and lists
// them, without importing any of them by name into the core, which would drag
// every C++ toolchain and network client into every build. Build tags compile
// the heavy adapters in or out; an adapter compiled out never runs its init, so
// it never registers. See bench spec doc 03 section 7.
package adapters

import (
	"fmt"
	"sort"
	"sync"

	"github.com/tamnd/vectorbench/spi"
)

// Config is the per-adapter construction config the registry passes to the
// factory: host/port for network engines, the pinned binary path for subprocess,
// the compose file for container, all from the run plan and the pinned manifest.
// In-process and cgo adapters ignore it.
type Config struct {
	Host        string
	Port        int
	ComposeFile string
	ImageDigest string
	Python      string
	Extra       map[string]string
}

// Factory builds one Engine. For in-process and cgo it is trivial; for network
// it dials and pools; for container it brings the container up.
type Factory func(cfg Config) (spi.Engine, error)

var (
	mu       sync.Mutex
	registry = map[string]Factory{}
)

// Register is called from an adapter's init. The name must be unique and must
// match Engine.Name(). A duplicate name is a programming error and panics at
// init, before any run.
func Register(name string, f Factory) {
	mu.Lock()
	defer mu.Unlock()
	if _, dup := registry[name]; dup {
		panic(fmt.Sprintf("adapters: duplicate registration %q", name))
	}
	registry[name] = f
}

// Names returns the registered adapter names, sorted. `vectorbench list
// adapters` prints exactly this, so the list reflects what was compiled in, not
// a static catalog that could drift from reality.
func Names() []string {
	mu.Lock()
	defer mu.Unlock()
	out := make([]string, 0, len(registry))
	for n := range registry {
		out = append(out, n)
	}
	sort.Strings(out)
	return out
}

// New constructs a registered adapter by name.
func New(name string, cfg Config) (spi.Engine, error) {
	mu.Lock()
	f, ok := registry[name]
	mu.Unlock()
	if !ok {
		return nil, fmt.Errorf("adapters: %q not registered (compiled out? check build tags)", name)
	}
	return f(cfg)
}
