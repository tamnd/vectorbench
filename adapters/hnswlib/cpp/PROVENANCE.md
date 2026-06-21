# Vendored hnswlib headers

These headers are copied verbatim from hnswlib, the header-only HNSW library.

- Upstream: https://github.com/nmslib/hnswlib
- Commit: d9b3608c83d83b46c96e25088cb1d729b29dcfe9
- License: Apache-2.0 (see https://github.com/nmslib/hnswlib/blob/master/LICENSE)

Only the headers needed to build and query an in-memory HNSW index are vendored.
The C ABI shim in `../shim.cpp` and `../shim.h` is vectorbench code under the
repository license; it includes these headers but does not modify them. To bump
the pinned version, replace the headers from the upstream commit and update the
SHA above and in `VERSION.txt`.
