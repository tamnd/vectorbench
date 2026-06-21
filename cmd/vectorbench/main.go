// Command vectorbench is the engine-neutral vector-database benchmark. A run is a
// plan plus a lockfile: the plan mounts engines on datasets and sweeps each
// engine's effort knob to draw the recall-vs-QPS Pareto curve, and the lockfile
// pins everything that would change the numbers if it drifted. vec is one adapter
// among many with no home-field advantage. See bench spec under notes/Spec/2062/bench.
package main

import (
	"context"
	"errors"
	"fmt"
	"os"

	"github.com/charmbracelet/fang"
	"github.com/spf13/cobra"

	"github.com/tamnd/vectorbench/config"

	// Engines self-register. The in-process Go adapters are always present; cgo
	// and container adapters compile in behind build tags.
	_ "github.com/tamnd/vectorbench/adapters/oracle"
	_ "github.com/tamnd/vectorbench/adapters/vec"
)

// Build metadata, injected at release time with -ldflags -X.
var (
	version = "dev"
	commit  = "none"
)

// globals holds the global flags accepted by every command (doc 09 section 1.2).
type globals struct {
	configPath string
	cacheDir   string
	outputDir  string
	seed       int64
	logLevel   string
	logFormat  string
	dryRun     bool
	noColor    bool
	profile    string
	quiet      bool
	yes        bool
}

// exitError carries a CLI exit code up to main, so a command can fail with the
// stable code CI branches on (doc 09 section 1.3) rather than a bare error.
type exitError struct {
	code int
	err  error
}

func (e *exitError) Error() string {
	if e.err == nil {
		return fmt.Sprintf("exit %d", e.code)
	}
	return e.err.Error()
}

func (e *exitError) Unwrap() error { return e.err }

// fail wraps a message in an exit code.
func fail(code int, format string, args ...any) error {
	return &exitError{code: code, err: fmt.Errorf(format, args...)}
}

// failErr wraps an existing error in an exit code.
func failErr(code int, err error) error {
	if err == nil {
		return nil
	}
	return &exitError{code: code, err: err}
}

func main() {
	g := &globals{}
	root := &cobra.Command{
		Use:           "vectorbench",
		Short:         "Engine-neutral vector-database benchmark",
		Long:          "vectorbench measures vector databases and ANN libraries under one set of datasets, workloads, metrics, and honesty rules. The atomic unit is the recall-vs-QPS Pareto curve.",
		SilenceUsage:  true,
		SilenceErrors: true,
	}
	pf := root.PersistentFlags()
	pf.StringVar(&g.configPath, "config", "", "tool-level config path (cache dir, output dir, log defaults)")
	pf.StringVar(&g.cacheDir, "cache-dir", "", "where datasets, ground truth, and artifacts live")
	pf.StringVar(&g.outputDir, "output-dir", "results", "root under which a run writes its results directory")
	pf.Int64Var(&g.seed, "seed", 42, "master RNG seed")
	pf.StringVar(&g.logLevel, "log-level", "info", "error, warn, info, debug, trace")
	pf.StringVar(&g.logFormat, "log-format", "text", "text for humans, json for CI ingestion")
	pf.BoolVar(&g.dryRun, "dry-run", false, "resolve and print the work, then exit without touching engines")
	pf.BoolVar(&g.noColor, "no-color", false, "disable ANSI color")
	pf.StringVar(&g.profile, "profile", "", "apply a named preset before the plan loads")
	pf.BoolVarP(&g.quiet, "quiet", "q", false, "suppress progress chatter")
	pf.BoolVarP(&g.yes, "yes", "y", false, "assume yes for any confirmation prompt")

	// The env layer fills any global the flags left unset, below flag priority.
	mergeEnvGlobals(g)

	root.AddCommand(
		runCmd(g),
		reportCmd(g),
		compareCmd(g),
		listCmd(g),
		fetchCmd(g),
		groundTruthCmd(g),
		adaptersCmd(g),
		doctorCmd(g),
		profileCmd(g),
		versionCmd(),
	)

	err := fang.Execute(context.Background(), root)
	os.Exit(classify(err))
}

// classify maps a command error to its exit code. A typed exitError wins; a
// config validation error is exit 2; anything else is a usage error (exit 1).
func classify(err error) int {
	if err == nil {
		return 0
	}
	var ee *exitError
	if errors.As(err, &ee) {
		if ee.err != nil {
			fmt.Fprintln(os.Stderr, "error:", ee.err)
		}
		return ee.code
	}
	var ve *config.ValidationError
	if errors.As(err, &ve) {
		fmt.Fprintln(os.Stderr, "config error:", ve)
		return 2
	}
	fmt.Fprintln(os.Stderr, "error:", err)
	return 1
}

// mergeEnvGlobals lets the environment fill the operational globals that the user
// did not set on the command line. Flags still win because cobra parses them
// after this runs and a set flag overwrites the env value. See doc 09 section 4.1.
func mergeEnvGlobals(g *globals) {
	env := config.ReadEnv()
	if env.CacheDir != "" {
		g.cacheDir = env.CacheDir
	}
	if env.OutputDir != "" {
		g.outputDir = env.OutputDir
	}
	if env.LogLevel != "" {
		g.logLevel = env.LogLevel
	}
	if env.LogFormat != "" {
		g.logFormat = env.LogFormat
	}
	if env.NoColor {
		g.noColor = true
	}
}

func versionCmd() *cobra.Command {
	return &cobra.Command{
		Use:   "version",
		Short: "Print the version",
		Run: func(cmd *cobra.Command, args []string) {
			fmt.Printf("vectorbench %s (%s)\n", version, commit)
		},
	}
}
