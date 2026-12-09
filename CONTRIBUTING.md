# Developer guide

Development of the `qiskit-fermions` package takes place
[on GitHub](https://github.com/Qiskit/qiskit-fermions).

This package is part of the Qiskit stack and a lot of the content from
[its contributing guide](https://github.com/Qiskit/qiskit/blob/main/CONTRIBUTING.md)
also applies here.

As mentioned in the [readme](README.md), the core of this package is implemented in Rust and native
APIs are provided for both, Python and C.

Ideally, any new feature being added should follow this pattern:

1. The feature is implemented directly in the Rust core. It should be tested as part of the crate in
   which it gets implemented and be given some minimal documentation (for internal developers since
   the Rust API is not public).
2. It then gets exposed to the Python API via the `pyext` crate, alongside with tests in
   `tests/python` and proper API documentation.
3. Finally, it also gets exposed to the C API via the `cext` crate, alongside with tests in
   `tests/c` and proper API documentation.

Of course, this overhead may not always be worthwhile and this should be discussed and decided on a
case-by-case basis. When that is the case, a new feature should be implemented in the Python API
directly from where it may later get refactored to the Rust core.

<hr/>

In the following sections we discuss the details of the testing and documentation writing process.
Installation instructions are provided separately [here](docs/install.rst).

## Testing

Please refer to [`tests/README.md`](tests/README.md).

## Documentation

Please refer to [`docs/README.md`](docs/README.md).

## Releasing

Please refer to [`docs/release-process.md`](docs/release-process.md).

## Authorship and citation

The authors listed in [`CITATION.cff`](CITATION.cff) appear in this package's citation and in its
Zenodo records. They are the people who have made substantial, sustained contributions to the
design, implementation, or maintenance of the package, followed by the "Qiskit Fermions
contributors". That last entry stands for everyone else who has contributed, whether through code,
documentation, reviews, or issues. Commits are recorded in the repository's history and its
[list of contributors](https://github.com/Qiskit/qiskit-fermions/graphs/contributors?all=1); reviews
and issues are recorded on GitHub, with the pull requests and issues they belong to. Discussions,
advice, and feedback are acknowledged in [`ACKNOWLEDGMENTS.md`](ACKNOWLEDGMENTS.md).

If you believe your contributions qualify you as a named author, open an issue or a pull request
that adds you before the "Qiskit Fermions contributors" entry, both in `CITATION.cff` and in the
`authors` of `pyproject.toml`.

<!-- vim: set tw=100: -->
