# vectorbench build and run targets. The default targets need only the Go
# toolchain. The cgo targets opt in to the C++ adapters with `-tags hnswlib` and
# need a C++ compiler.

VERSION ?= dev
COMMIT  ?= $(shell git rev-parse --short HEAD 2>/dev/null || echo none)
LDFLAGS := -X main.version=$(VERSION) -X main.commit=$(COMMIT)

.PHONY: build
build:
	go build -ldflags "$(LDFLAGS)" -o vectorbench ./cmd/vectorbench

# build-cgo includes the hnswlib cgo adapter.
.PHONY: build-cgo
build-cgo:
	CGO_ENABLED=1 go build -tags hnswlib -ldflags "$(LDFLAGS)" -o vectorbench ./cmd/vectorbench

.PHONY: test
test:
	go test ./...

# test-cgo also runs the hnswlib conformance test.
.PHONY: test-cgo
test-cgo:
	CGO_ENABLED=1 go test -tags hnswlib ./...

.PHONY: vet
vet:
	go vet ./...

# smoke runs the pure-Go smoke plan and renders a report. This is the CI gate.
.PHONY: smoke
smoke: build
	./vectorbench run -p configs/plans/smoke.yaml -o results
	./vectorbench report -i results --md results/report.md

# smoke-cgo runs the cross-engine plan with vec and hnswlib on one axis.
.PHONY: smoke-cgo
smoke-cgo: build-cgo
	./vectorbench run -p configs/plans/smoke-cgo.yaml -o results
	./vectorbench report -i results --svg results/plot.svg --md results/report.md

.PHONY: clean
clean:
	rm -rf vectorbench results dist
