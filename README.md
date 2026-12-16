<!-- SHIELDS -->
<div align="left">

  [![Release](https://img.shields.io/pypi/v/qiskit-fermions?label=Release&logo=pypi&logoColor=white)](https://pypi.org/project/qiskit-fermions/)
  [![License](https://img.shields.io/github/license/Qiskit/qiskit-fermions?label=License)](LICENSE.txt)
  [![Docs](https://img.shields.io/badge/%F0%9F%93%84%20Docs-stable-blue.svg)](https://quantum.cloud.ibm.com/docs/tools/qiskit-fermions)
  [![DOI](https://img.shields.io/badge/DOI-10.5281%2Fzenodo.25013011-blue.svg)](https://doi.org/10.5281/zenodo.25013011)
  [![Qiskit](https://img.shields.io/badge/Qiskit%20-%20%3E%3D2.5.0%2C%3C2.7%20-%20%236133BD?logo=Qiskit)](https://github.com/Qiskit/qiskit)
  [![Python](https://img.shields.io/badge/python-3.11%7C3.12%7C3.13%7C3.14-blue.svg)](https://www.python.org/)
  [![rustc](https://img.shields.io/badge/rustc-1.95+-blue.svg)](https://rust-lang.github.io/rfcs/2495-min-rust-version.html)
  ![Platform](https://img.shields.io/badge/%F0%9F%92%BB%20Platform-Linux%20%7C%20macOS%20%7C%20Windows-informational)
  [![Tests](https://github.com/Qiskit/qiskit-fermions/actions/workflows/on-nightly.yml/badge.svg)](https://github.com/Qiskit/qiskit-fermions/actions/workflows/on-nightly.yml)
  [![Coverage](https://coveralls.io/repos/github/Qiskit/qiskit-fermions/badge.svg?branch=main)](https://coveralls.io/github/Qiskit/qiskit-fermions?branch=main)
</div>

# Qiskit Fermions

`qiskit-fermions` extends the Qiskit SDK with tools for working on fermionic systems. Within its
scope it provides the following:

- Efficient data structures for the representation and manipulation of fermionic operators in
  different forms
- A framework for implementing operator conversion methods (including fermion-to-qubit encodings)
- A library of efficient implementations of common conversion methods
- A framework and library of gates for expressing fermionic circuits
- A transpilation pipeline integrated with the Qiskit transpiler process to synthesize fermionic
  circuits into qubit-based circuits

Additionally, `qiskit-fermions` integrates with other tools of the ecosystem, such as:

- [ffsim](https://qiskit-community.github.io/ffsim/) for the high-level ansatz operators and
  efficient simulation of fermionic circuits (see [Relationship to ffsim](#relationship-to-ffsim))

----------------------------------------------------------------------------------------------------

### Documentation

[Documentation](https://quantum.cloud.ibm.com/docs/tools/qiskit-fermions) for this package is
available on IBM Quantum Platform.

You can also preview the docs of the development branch on
[GitHub Pages](https://qiskit.github.io/qiskit-fermions/dev/index.html). Previews of the development
branch and of labeled pull requests are published there by CI; see
[`docs/README.md`](docs/README.md#previews).

----------------------------------------------------------------------------------------------------

### Installation

#### C

Refer to the [C installation instructions](docs/install-c.rst).

#### Python

Install this package via `pip`, when possible:

```bash
pip install 'qiskit-fermions'
```

For more installation information, refer to these [installation instructions](docs/install.rst).

----------------------------------------------------------------------------------------------------

### Get started

![Overview](https://raw.githubusercontent.com/Qiskit/qiskit-fermions/refs/heads/main/docs/images/overview.svg)

The schematic description in the image above provides a glimpse of the breadth
of features and general workflow that this package provides. You can work in the
fermionic regime with both, operator and circuit representation, before you
define a fermion-to-qubit encoding that plugs into the multi-representation
transpiler pipeline of Qiskit.

All of these features are explained in [several guides](docs/guides/) to help you get started.
For an overview working through exactly the pipeline shown above, start with the
[1D Fermi-Hubbard guide](docs/guides/1d_fermi_hubbard.rst).

----------------------------------------------------------------------------------------------------

### Use case examples

Components of this package have been used in research related to the following
papers:

- The qDRIFT randomized circuit compilation in [^1].
- The fermion-to-qubit synthesis during the transpilation process in [^2].

----------------------------------------------------------------------------------------------------

### Technical discussion

#### Design intentions

This package is deliberately designed to align with Qiskit: it builds on a core
implemented in Rust and provides first-party language bindings to Python and C.
Its API intends to draw parallels to Qiskit in order to seamlessly integrate
into the workflows of users with experience in programming Qiskit.

A core principle to the design of `qiskit-fermions` was the decoupling of its
fermionic circuit representation from its qubitized form. To be more precise:
the fermionic circuits are meaningful by themselves and do not require a mapping
to qubit space to be interpretable.
Furthermore, the fermionic circuit representation cannot make any assumptions
about its fermion-to-qubit encoding applied later on. Consequently, while
Jordan-Wigner retains a dominant position and role, it is not assumed to be the
_default_ fermion-to-qubit encoding.

#### Relationship to ffsim

[ffsim](https://qiskit-community.github.io/ffsim/) and `qiskit-fermions` divide the work rather than
overlap. ffsim owns the high-level ansatz operators and their fast simulation: it constructs a UCJ or
UCCSD operator from coupled-cluster amplitudes or a parameter vector, and simulates fermionic states
in a compact fixed-particle-number space. `qiskit-fermions` owns the circuit side: it expresses that
operator as a fermionic circuit on fermionic modes and transpiles it into a qubit circuit through
*any* fermion-to-qubit encoding.

That last point is the reason to bring an ffsim operator here. ffsim's own Qiskit gates are specific
to the Jordan-Wigner transformation, so lowering an ansatz through a different encoding (a local
encoding trading qubits for shallower circuits, for instance) is what this package adds. Conversely,
this package does not reimplement the ansatz math, so its `UCJ` and `UCC` gates take an ffsim
operator directly as their input.

On the simulation side, ffsim is the backend. This package's gates and operators implement the
protocol methods ffsim's simulation functions consume (`_apply_unitary_`, `_linear_operator_` and
`_trace_`), so ffsim's tools work on them natively, with no conversion step. Building operators,
mapping them and transpiling the resulting circuits do not need ffsim at all.

For the full picture, refer to the [ffsim relationship guide](docs/guides/ffsim.rst).

#### Known issues

As long as the Qiskit C API has not yet reached feature parity with its Python
API, some components of this package remain exclusive to its Python API, too.
This includes the entire circuit library (`qiskit_fermions.circuit`) as
well as transpiler passes (`qiskit_fermions.transpiler`).

#### Future work

- Migrate the circuit library and transpiler passes into the Rust core (and
  provide a C API for interacting with them)
- Extend the library of efficient operator conversion implementations
- Extend the library of efficient operator data structures

----------------------------------------------------------------------------------------------------

### Contributing

The source code is available [on GitHub](https://github.com/Qiskit/qiskit-fermions).

The developer guide is located at
[CONTRIBUTING.md](https://github.com/Qiskit/qiskit-fermions/blob/main/CONTRIBUTING.md)
in the root of this project's repository.
By participating, you are expected to uphold Qiskit's
[code of conduct](https://github.com/Qiskit/qiskit/blob/main/CODE_OF_CONDUCT.md).

We use [GitHub issues](https://github.com/Qiskit/qiskit-fermions/issues/new/choose)
for tracking requests and bugs.

----------------------------------------------------------------------------------------------------

### Citing this package

If you use this package in your research, please cite it. Its citation metadata is in the
[CITATION.cff](CITATION.cff) file in this project's repository. GitHub's "Cite this repository"
button, in the sidebar of the repository page, exports it as BibTeX or APA.

Each release is archived on Zenodo with its own DOI. Cite the release you used, so that your results
can be reproduced with exactly that version. All releases share the DOI
[10.5281/zenodo.25013011](https://doi.org/10.5281/zenodo.25013011), which always resolves to the
latest one. Its Zenodo page lists the DOI of every release, and it is the one to use for citing the
package as a whole.

----------------------------------------------------------------------------------------------------

### Acknowledgments

We thank everyone whose discussions, advice, and feedback have shaped this package. They are listed
in the [ACKNOWLEDGMENTS.md](ACKNOWLEDGMENTS.md) file in this project's repository.

----------------------------------------------------------------------------------------------------

### License

[Apache License 2.0](LICENSE.txt)

----------------------------------------------------------------------------------------------------

### Deprecation policy

This package follows [semantic versioning](https://semver.org/). Breaking changes are made only
occasionally, to improve the user experience. When possible, old interfaces are kept and marked as
deprecated for as long as they can co-exist with the new ones. Each substantial improvement,
breaking change, or deprecation is documented in the
[release notes](https://quantum.cloud.ibm.com/docs/api/qiskit-fermions/release-notes).

----------------------------------------------------------------------------------------------------

### References

[^1]: Samuele Piccinelli, et al., [Quantum chemistry with provable convergence via randomized
sample-based Krylov quantum diagonalization](https://arxiv.org/abs/2508.02578v2), arXiv:2508.02578 [quant-ph].

[^2]: Anthony Gandon, et al., [Stabilizer-based quantum simulation of fermion dynamics with local
qubit encodings](https://arxiv.org/abs/2512.11418v2), arXiv:2512.11418 [quant-ph].

<!-- vim: set tw=100: -->
