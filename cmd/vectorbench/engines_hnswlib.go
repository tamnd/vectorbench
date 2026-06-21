//go:build hnswlib

package main

// The hnswlib cgo adapter compiles in only under the hnswlib build tag, so the
// default binary needs no C++ toolchain. Build with `go build -tags hnswlib` to
// include it. See bench spec doc 03 section 4.2.
import _ "github.com/tamnd/vectorbench/adapters/hnswlib"
