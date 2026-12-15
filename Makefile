JOBS ?= 2
export PYTHONPATH := $(CURDIR)/python:$(CURDIR)/build/release
export ASTRA_FIXTURES := $(CURDIR)/build/fixtures
RESULTS := build/results
.PHONY: build test sanitize bench baseline
build:
	cmake --preset release -DASTRA_PYTHON=ON -DBUILD_TESTING=ON
	cmake --build --preset release -j$(JOBS)

test: build
	python bench/fixtures.py $(ASTRA_FIXTURES)
	ctest --test-dir build/release --output-on-failure
	python -m pytest -q tests/py

sanitize: test
	cmake --preset asan-ubsan
	cmake --build --preset asan-ubsan -j$(JOBS)
	UBSAN_OPTIONS=halt_on_error=1 ctest --test-dir build/asan-ubsan --output-on-failure

bench: build
	mkdir -p $(RESULTS)
	git rev-parse HEAD >$(RESULTS)/revision
	python tools/hwchar/run.py build/release/hwchar >$(RESULTS)/hw.json
	python bench/sweep.py $(RESULTS)/hw.json >$(RESULTS)/tiles.csv
	python bench/e1.py >$(RESULTS)/e1.csv
	python bench/plot.py $(RESULTS) >$(RESULTS)/e1.md
	build/release/alloc_bench >$(RESULTS)/alloc.csv
	python bench/runtime_bench.py >$(RESULTS)/mlp.csv
	head -1 $(RESULTS)/e1.csv >$(RESULTS)/v6.csv
	for n in 64 128 256 512; do for t in 1 2 3; do build/release/gemm_bench 6 $$n $$t | tail -1; done; done >>$(RESULTS)/v6.csv
	python bench/e2e.py >$(RESULTS)/e7.csv

baseline: build
	mkdir -p $(RESULTS)
	build/release/gemm_bench 1 >$(RESULTS)/m1.csv
	build/release/gemm_bench 2 | tail -n +2 >>$(RESULTS)/m1.csv

.PHONY: bench-gpt
bench-gpt: build
	python bench/gpt.py

.PHONY: bench-paged
bench-paged: build
	python bench/paged.py

.PHONY: bench-precision
bench-precision: build
	python bench/precision.py

.PHONY: bench-serving
bench-serving: build
	python bench/serving.py

.PHONY: bench-emulation
bench-emulation: build
	python bench/emulation.py

.PHONY: package test-wheel
package:
	CC=gcc CXX=g++ CMAKE_BUILD_PARALLEL_LEVEL=$(JOBS) python -m build

test-wheel: package
	bash tools/test-wheel.sh

.PHONY: references
references: build
	JOBS=$(JOBS) bash tools/build-references.sh

.PHONY: bench-compare bench-all
bench-compare: references
	OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python bench/compare.py

bench-all: bench bench-gpt bench-paged bench-precision bench-serving bench-emulation bench-compare
