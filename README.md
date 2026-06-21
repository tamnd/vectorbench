# vectorbench

An engine-neutral benchmark for vector databases and approximate-nearest-neighbor
libraries. One binary mounts every engine behind the same adapter interface, runs
them on the same datasets and queries, scores them against the same brute-force
ground truth, and draws the recall-versus-QPS Pareto curve that is the only honest
way to compare approximate search.

vectorbench is a sibling of [tamnd/vec](https://github.com/tamnd/vec), not a part
of it. vec is one adapter among several and gets no home-field advantage: it
reaches the harness through the exact interface hnswlib, the brute-force oracle,
and every networked store use.

The full design lives in the spec under `notes/Spec/2062/bench/`.

## Why a curve, not a number

An ANN engine trades recall for speed by turning a search-effort knob (`ef_search`
for HNSW, `nprobe` for IVF). Report a single QPS and you have hidden the recall it
was measured at, which makes the number meaningless. vectorbench sweeps the effort
knob and reports the whole frontier, so two engines are compared at equal recall.

Recall is measured against exact top-k neighbors computed once per dataset by
brute force and shared across every engine. No engine computes its own recall
denominator. The brute-force `oracle` adapter stays in the tree as the anchor: if
it ever reports recall below 1.0, the harness has a bug, not the engine.

## Quick start

```
make build
./vectorbench run -p configs/plans/smoke.yaml -o results
./vectorbench report -i results --md results/report.md --svg results/plot.svg
./vectorbench list
```

The smoke plan uses a small synthetic dataset and runs in a few seconds. It is the
CI gate.

## Engines

The in-process Go adapters are always compiled in:

- `oracle` - exact brute force, the recall anchor.
- `vec` - the tamnd/vec embedded database, linked straight into the binary.

The hnswlib adapter compiles in behind a build tag so the default binary needs no
C++ toolchain:

```
make build-cgo                 # adds the hnswlib cgo adapter
./vectorbench run -p configs/plans/smoke-cgo.yaml -o results
```

hnswlib is the reference HNSW implementation that ANN-Benchmarks itself treats as
a yardstick. Running it next to vec on one axis is the point: it shows where vec
stands against the baseline the rest of the field is measured by.

## What a run looks like

The cross-engine smoke plan (10k synthetic vectors, 64 dim, L2, k=10, single
client) produces this frontier. hnswlib leads on raw throughput, vec sits behind
it, and the oracle anchors recall at exactly 1.0:

| engine  | bridge        | recall@10 reached | QPS at recall>=0.95 | p50 (ms) | build |
|---------|---------------|------------------:|--------------------:|---------:|------:|
| hnswlib | cgo           | 1.0000            | 69330               | 0.012    | 164ms |
| vec     | in-process-go | 1.0000            | 11761               | 0.083    | 8062ms |
| oracle  | in-process-go | 1.0000            | 879                 | 1.114    | 0ms   |

Numbers are from one machine and one synthetic set; they are here to show the
shape of the output, not to rank engines. Real comparisons use the standard
datasets in `configs/plans/` and the methodology in the spec.

Every result record is a self-describing JSON file carrying the dataset checksum,
the engine and bridge, the build parameters, the full effort sweep, and the host,
so a number can always be traced back to the conditions that produced it.

## Layout

```
adapter/        the SPI every engine implements, and the registry
adapters/       one package per engine (oracle, vec, hnswlib)
dataset/        synthetic generators and the fvecs/fbin readers
groundtruth/    exact top-k by brute force, shared across engines
metrics/        recall, the latency histogram, the rolled-up summary
runner/         times build and search, sweeps the effort grid
result/         the self-describing result record schema
report/         the comparison table and the Pareto SVG
config/         the YAML plan format
configs/plans/  ready-to-run plans, starting with the smoke gate
```

## Building on a machine without a C++ compiler

Leave the tag off. `make build`, `make test`, and `make smoke` use only the Go
toolchain and exercise the oracle and vec adapters. The cgo targets
(`build-cgo`, `test-cgo`, `smoke-cgo`) add hnswlib and need `cc`.

## License

MIT, see `LICENSE`. The hnswlib adapter vendors Apache-2.0 headers; see `NOTICE`
and `adapters/hnswlib/cpp/PROVENANCE.md`.
