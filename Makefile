export QISKIT_LIB ?= $(shell python -c "import qiskit; print(qiskit.capi.get_lib())")
export QISKIT_INCLUDE ?= $(shell python -c "import qiskit; print(qiskit.capi.get_include())")

# ==============================================================================
# Recipes for Linting
# ==============================================================================
.PHONY: lint style

lint:
	cargo metadata --format-version=1 --locked >/dev/null
	cargo fmt --check
	# The `cext` and `pyext` features of `qiskit-fermions-core` select mutually
	# exclusive FFI backends, so they must never be unified into a single build.
	# `cargo clippy --all-targets` over the whole workspace would do exactly that,
	# so we lint the two backends as separate, disjoint compilation units instead.
	cargo clippy -p qiskit-fermions-core --all-targets --features cext -- -D warnings
	cargo clippy -p qiskit-fermions-cext --all-targets -- -D warnings
	cargo clippy -p qiskit-fermions-pyext --all-targets -- -D warnings
	tox -e lint
	clang-format --dry-run -Werror --style="file:.clang-format" -i tests/c/*.c tests/c/*.h
	$(MAKE) pystubs-check

style:
	cargo fmt
	tox -e style
	clang-format --fail-on-incomplete-format -Werror --style="file:.clang-format" -i tests/c/*.c tests/c/*.h

# ==============================================================================
# Recipes for Docs
# ==============================================================================
.PHONY: doxygen docs docs-no-llms docsclean

SPHINX_HTML = sphinx-build -W -j auto -T -E --keep-going -b html

doxygen: cheader
	doxygen docs/Doxyfile

docs: doxygen
	$(SPHINX_HTML) docs/ docs/_build/html

# For local iteration: `sphinx_llm.txt` builds its Markdown pages and `llms.txt` with a second, full
# `sphinx-build` that runs alongside the HTML one and re-executes every guide. This target skips it.
docs-no-llms: doxygen
	$(SPHINX_HTML) -D llms_txt_enabled=0 docs/ docs/_build/html

docsclean:
	rm -rf docs/stubs/ docs/_build docs/xml

# ==============================================================================
# Recipes for Rust
# ==============================================================================
.PHONY: testrust
testrust:
	cargo test -p qiskit-fermions-core --no-default-features --features cext

.PHONY: rustcoverage
rustcoverage: export RUSTFLAGS:=-Cinstrument-coverage
rustcoverage: testrust

# ==============================================================================
# Recipes for Python Building
# ==============================================================================

# `pystubs` and `pystubs-dev` are conflicting rules - they both attempt to
# generate the Python stub files, but they differ between release and dev mode.
#
# `stub_gen` only ever *writes* stub files; it never deletes them.  So a stub for a
# module that was renamed or removed on the Rust side would linger.  Both rules
# therefore depend on `pystubs-clean` to wipe the tree first, making a plain
# `make pystubs` a complete regenerate-from-scratch that cannot leave orphans behind.
.PHONY: pystubs pystubs-dev pystubs-clean
pystubs: pystubs-clean
	cargo run --release --bin stub_gen -p qiskit-fermions-pyext

pystubs-dev: pystubs-clean
	cargo run --bin stub_gen -p qiskit-fermions-pyext

pystubs-clean:
	find python/ -name '*.pyi' -delete

# Verify the committed `_lib` stubs are exactly what `pystubs` regenerates: fail on any
# drift or hand-edit.  This is what enforces "committed but always generator-fresh".
# (We deliberately do not run `mypy.stubtest`: on this project it only emits benign
# positional-only dunder notes and PyO3 nested-submodule false positives -- no real
# findings -- so the drift guard here plus the downstream consumer type-check are the
# authoritative gates.)
.PHONY: pystubs-check
pystubs-check: pystubs
	git diff --exit-code -- 'python/qiskit_fermions/_lib/**/*.pyi'

# `pyext` and `pyext-dev` are conflicting rules - they both attempt to "install"
# the compiled Rust acceleration library, but they differ between release and
# dev mode.
#
# `maturin develop --skip-install` rebuilds only the extension module and places
# it in the source tree, leaving the rest of the (editable) installation alone.
# It requires an active virtual environment.  Both rules first delete the
# leftovers of earlier builds that would silently take precedence over the new
# one:
#
# - a previously built extension, because Python prefers a version-specific
#   suffix such as `.cpython-313-x86_64-linux-gnu.so` over `.abi3.so`;
# - the `qiskit_fermions.egg-info` that `setuptools` used to write into the
#   source tree, because an editable install puts `python/` on `sys.path`, where
#   its stale entry points shadow those of the installed package.
.PHONY: pyext pyext-dev pyext-clean
pyext: pystubs pyext-clean
	maturin develop --skip-install --release

pyext-dev: pystubs-dev pyext-clean
	maturin develop --skip-install

pyext-clean:
	find python/qiskit_fermions -maxdepth 1 -name '_lib.*' \( -name '*.so' -o -name '*.pyd' \) -delete
	rm -rf python/qiskit_fermions.egg-info

# ==============================================================================
# Recipes for Python Testing
# ==============================================================================

.PHONY: testpython
testpython:
	python -m pytest -s -p no:doctest

# Runs every test that needs an optional dependency: the `skipif`-marked ones (pyomo) plus the
# `optionaldep`-marked ones (ffsim and friends), which `tests/python/conftest.py` marks automatically
# because a module-level `pytest.importorskip` leaves nothing for `-m skipif` to match on.  The
# optional dependencies must actually be installed, or this selects tests that then skip; see the
# "Optional dependencies" section of tests/README.md.
.PHONY: testoptional
testoptional:
	python -m pytest -s -p no:doctest -m "skipif or optionaldep"

.PHONY: pycoverage
pycoverage:
	python -m pytest -s -p no:doctest --cov=python/qiskit_fermions/

# ==============================================================================
# Recipes for Documentation Testing
# ==============================================================================

.PHONY: doctest
doctest:
	python -m pytest -s -p no:doctest docs/

# ==============================================================================
# Variables that can be set/modified to modify the C builds.
# ==============================================================================

# Include files that are manually written, relative to the `include` directory
# (both in and out).
C_INCLUDE_FILES_MANUAL=
# Include files that are generated by a build script, relative to the output
# `include` directory.
C_INCLUDE_FILES_GENERATED=\
	qiskit_fermions.h
# Directories used in the structure of the include-files output.
C_DIR_INCLUDE_INTERNAL=qiskit_fermions

# Output directories.
C_DIR_OUT=dist/c
C_DIR_OUT_LIB=$(C_DIR_OUT)/lib
C_DIR_OUT_INCLUDE=$(C_DIR_OUT)/include
C_DIR_TEST=tests/c
C_DIR_TEST_BUILD=tests/c/build

# Input directories
C_DIR_CARGO_TARGET=target
C_DIR_SRC_INCLUDE=crates/cext/include

# ==============================================================================
# Variables that we derive from the settings above.
# ==============================================================================

ifeq ($(OS), Windows_NT)
	C_LIB_CARGO_FILENAME=qiskit_fermions_cext.dll
else ifeq ($(shell uname), Darwin)
	C_LIB_CARGO_FILENAME=libqiskit_fermions_cext.dylib
else
	# ... probably.
	C_LIB_CARGO_FILENAME=libqiskit_fermions_cext.so
endif

C_DIR_OUT_INCLUDE_ALL=$(C_DIR_OUT_INCLUDE) $(addprefix $(C_DIR_OUT_INCLUDE)/,$(C_DIR_INCLUDE_INTERNAL))

C_INCLUDE_FILES_ABS_GENERATED=$(addprefix $(C_DIR_CARGO_TARGET)/,$(C_INCLUDE_FILES_GENERATED))
C_INCLUDE_FILES_OUT_MANUAL=$(addprefix $(C_DIR_OUT_INCLUDE)/,$(C_INCLUDE_FILES_MANUAL))
C_INCLUDE_FILES_OUT_GENERATED=$(addprefix $(C_DIR_OUT_INCLUDE)/,$(C_INCLUDE_FILES_GENERATED))

C_LIBQISKIT_FERMIONS_OUT=$(C_DIR_OUT_LIB)/$(subst _cext,,$(C_LIB_CARGO_FILENAME))

# ==============================================================================
# Recipes for the C components.
# ==============================================================================

# Abstraction over calling Cargo to build the C extension in "standalone" C
# mode.  This _also_ builds the C header file as a side-effect into
# `target/qiskit_fermions.h`.  Recipes that use this as a prerequisite should
# ensure they set `C_LIB_CARGO_FLAGS` to choose the build profile.  The
# `C_LIB_RUSTC_FLAGS` variable can also be set to add additional logic (like
# coverage instructions).
#
# Typically, downstream recipes should depend on `build-clib-release` or
# `build-clib-dev` instead.
#
# These two must keep separate recipes rather than sharing a common prerequisite
# parameterized by a target-specific variable: a phony target is only built once
# per `make` invocation, so a shared one would collapse a request for both
# profiles (`make cext testc`) into whichever was asked for first, leaving the
# other profile's `target/<profile>/` empty and tripping CMake's
# `find_library(... REQUIRED)`.
.PHONY: build-clib-release build-clib-dev
build-clib-release:
	cargo rustc -p qiskit-fermions-cext --crate-type cdylib --release -- ${C_LIB_RUSTC_FLAGS}
build-clib-dev:
	cargo rustc -p qiskit-fermions-cext --crate-type cdylib --profile dev -- ${C_LIB_RUSTC_FLAGS}
# This is the minimal amount of work we can do that builds the generated header
# file(s) (by force running the build script of `qiskit-fermions-cext`).  You do
# not need to run this rule if you also depend on `build-clib`, but it doesn't
# hugely hurt.  Use the `cheader` rule to install these files into the correct
# place.
.PHONY: build-cheader
build-cheader:
	cargo check -p qiskit-fermions-cext

# Catch-all directory-creation rule.
$(C_DIR_OUT_LIB) $(C_DIR_OUT_INCLUDE_ALL):
	mkdir -p $@

$(C_INCLUDE_FILES_ABS_GENERATED): build-cheader
$(C_INCLUDE_FILES_OUT_MANUAL): $(C_DIR_OUT_INCLUDE)/%.h: $(C_DIR_SRC_INCLUDE)/%.h | $(C_DIR_OUT_INCLUDE_ALL)
	cp $< $@
$(C_INCLUDE_FILES_OUT_GENERATED): $(C_DIR_OUT_INCLUDE)/%.h: $(C_DIR_CARGO_TARGET)/%.h | $(C_DIR_OUT_INCLUDE_ALL)
	cp $< $@

.PHONY: cheader
cheader: $(C_INCLUDE_FILES_OUT_GENERATED) $(C_INCLUDE_FILES_OUT_MANUAL)
# `clib` and `clib-dev` are conflicting rules - they both attempt to "install" the
# shared library into the output `lib` directory, but they differ between release
# and dev mode.
.PHONY: clib clib-dev
clib: build-clib-release | $(C_DIR_OUT_LIB)
	cp $(C_DIR_CARGO_TARGET)/release/$(C_LIB_CARGO_FILENAME) $(C_LIBQISKIT_FERMIONS_OUT)

clib-dev: build-clib-dev | $(C_DIR_OUT_LIB)
	cp $(C_DIR_CARGO_TARGET)/debug/$(C_LIB_CARGO_FILENAME) $(C_LIBQISKIT_FERMIONS_OUT)

.PHONY: cext
cext: cheader clib

# NOTE: for this target to work correctly, the `QISKIT_LIB` and `QISKIT_INCLUDE`
# environment variables must be set correctly to point to the locations of the
# compiled C API of the Qiskit SDK.
.PHONY: testc
# Use ctest to run C API tests.
#
# `cheader` is a prerequisite as well as `build-clib-dev`: the tests `#include
# <qiskit_fermions.h>` from `$(C_DIR_OUT_INCLUDE)` (passed below as
# `QISKIT_FERMIONS_INCLUDE_PATH`), and `build-clib-dev` only builds the shared
# library -- it never *installs* the generated header.  Without this, a clean
# tree fails with `fatal error: qiskit_fermions.h: No such file or directory`.
testc: build-clib-dev cheader
# `-S` specifies the source (including the `CMakeLists.txt` file, `-B` is where
# to put the build files, including the generated CMake stuff.  See the
# `CMakeLists.txt` file for the build variables.
	cmake -S$(C_DIR_TEST) -B$(C_DIR_TEST_BUILD) \
		-DQISKIT_LIB_DIR=$(abspath $(dir $(QISKIT_LIB))) \
		-DQISKIT_INCLUDE_DIR=$(abspath $(QISKIT_INCLUDE)) \
		-DCARGO_LIB_DIR=$(abspath $(C_DIR_CARGO_TARGET))/debug \
		-DQISKIT_FERMIONS_INCLUDE_PATH=$(abspath $(C_DIR_OUT_INCLUDE))
# Actually build the test.
	cmake --build $(C_DIR_TEST_BUILD)
# -V ensures we always produce a logging output to indicate the subtests
# -C Debug is needed for windows to work, if you don't specify Debug (or
# Release) explicitly ctest doesn't run on windows
	ctest -V -C Debug --test-dir $(C_DIR_TEST_BUILD)

.PHONY: ccoverage
ccoverage: export C_LIB_RUSTC_FLAGS:=-Cinstrument-coverage
ccoverage: testc

.PHONY: cclean
cclean:
	rm -rf $(C_DIR_OUT) $(C_DIR_TEST_BUILD) $(C_INCLUDE_FILES_ABS_GENERATED)
	cargo clean --package qiskit-fermions-cext

# ==============================================================================
# Coverage recipes
# ==============================================================================

.PHONY: coveragecombine
coveragecombine:
	cp tests/c/build/*.profraw .
	grcov . --binary-path target/debug/ --source-dir . --output-type lcov --output-path rust.info --llvm --branch --parallel --keep-only 'crates/*'
	coverage lcov -o python.info
	# `coverage lcov` emits one function record per definition, so a property's getter
	# and setter yield two records with the same name. lcov >= 2.4 rejects that as
	# inconsistent; downgrade it to a warning (the duplicates get merged into one).
	lcov --ignore-errors inconsistent --add-tracefile python.info --add-tracefile rust.info --output-file coveralls.info

.PHONY: coveragereport
coveragereport: coveragecombine
	genhtml -o htmlcov coveralls.info

.PHONY: coverage
coverage: rustcoverage ccoverage pycoverage coveragereport

.PHONY: coverageclean
coverageclean:
	rm *.profraw python.info rust.info coveralls.info tests/c/build/*.profraw
	rm -rf htmlcov/

# ==============================================================================
# Recipes for Versioning
# ==============================================================================
.PHONY: version-bump

# Set the project version across Python (VERSION.txt, pyproject.toml) and Rust (Cargo.toml), set
# reno's `earliest_version` from the reachable release tags (fetch them first), then refresh
# Cargo.lock.  Pass the new version in PEP 440 form, e.g.
#
#     make version-bump VERSION=0.2.0.dev0
#     make version-bump VERSION=1.0.0rc1
#     make version-bump VERSION=1.0.0
#
version-bump:
ifndef VERSION
	$(error VERSION is required, e.g. `make version-bump VERSION=0.2.0.dev0`)
endif
	python tools/set_version.py "$(VERSION)"
	# Regenerate Cargo.lock so the workspace crate versions match Cargo.toml.
	cargo metadata --format-version=1 >/dev/null

.PHONY: sort-release-notes

# Sort the notes at the top level of `releasenotes/notes/` into series folders, when the first tag
# of a series is prepared on `main`: a note that is also on the previous series' stable branch goes
# into that series' folder, every other one into the new series' folder.  Fetch first; `REMOTE`
# names the remote that holds the stable branches.  Pass `ARGS=--dry-run` to only print the moves.
REMOTE ?= upstream

sort-release-notes:
	python tools/sort_release_notes.py --remote "$(REMOTE)" $(ARGS)
