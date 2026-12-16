```rst
```

<a id="release-notes"></a>

# Release Notes

<a id="release-notes-upcoming-release-main"></a>

## Upcoming release (`main`)

<a id="release-notes-upcoming-release-main-python-api-features"></a>

### Python API Features

- Added a `non_commutation_edges` method to [`FermionOperator`](stubs/qiskit_fermions.operators.FermionOperator.html.md#qiskit_fermions.operators.FermionOperator), [`MajoranaOperator`](stubs/qiskit_fermions.operators.MajoranaOperator.html.md#qiskit_fermions.operators.MajoranaOperator),
  [`EdgeVertexOperator`](stubs/qiskit_fermions.operators.EdgeVertexOperator.html.md#qiskit_fermions.operators.EdgeVertexOperator) and [`TransferVertexOperator`](stubs/qiskit_fermions.operators.TransferVertexOperator.html.md#qiskit_fermions.operators.TransferVertexOperator). It reports the pairs of terms
  that do **not** commute, i.e. the operator’s *clash graph*, as index pairs that any graph library
  can consume:
  ```python
  import rustworkx as rx
  from qiskit_fermions.operators import MajoranaOperator

  op = MajoranaOperator([1.0, 1.0, 1.0], [0, 1, 1, 2, 3, 4], [0, 2, 4, 6])

  graph = rx.PyGraph()
  graph.add_nodes_from(range(len(op)))
  graph.add_edges_from_no_data(op.non_commutation_edges())
  ```

  This is the fermionic counterpart of
  [`noncommutation_graph()`](https://quantum.cloud.ibm.com/docs/api/qiskit/qiskit.quantum_info.PauliList#noncommutation_graph). Indices refer to the operator’s
  current term order, so build the operator from its sparse arrays (or apply
  [`canonical_order()`](stubs/qiskit_fermions.operators.terms.canonical_order.html.md#qiskit_fermions.operators.terms.canonical_order) first) when the result has to be
  reproducible.

- Added [`group_terms_by_non_commutation()`](stubs/qiskit_fermions.operators.terms.group_terms_by_non_commutation.html.md#qiskit_fermions.operators.terms.group_terms_by_non_commutation), which colors the
  clash graph to assign group indices in place, so that the terms sharing a group index mutually
  commute:
  ```python
  from qiskit_fermions.operators import MajoranaOperator
  from qiskit_fermions.operators.terms.grouping import group_terms_by_non_commutation

  op = MajoranaOperator([1.0, 1.0, 1.0], [0, 1, 1, 2, 3, 4], [0, 2, 4, 6])
  group_terms_by_non_commutation(op)
  ```

  The coloring is a greedy heuristic, so the resulting number of groups is an upper bound on the
  smallest achievable rather than a minimum.

- [`Evolution`](stubs/qiskit_fermions.circuit.library.Evolution.html.md#qiskit_fermions.circuit.library.Evolution) has a new
  [`equiv()`](stubs/qiskit_fermions.circuit.library.Evolution.html.md#qiskit_fermions.circuit.library.Evolution.equiv) method, which compares two
  evolutions up to an absolute tolerance on both the operator and the time.

- Added [`HAS_QISKIT_SQD`](pydoc/qiskit_fermions.utils.optionals.html.md#qiskit_fermions.utils.optionals.HAS_QISKIT_SQD), which tests whether the optional
  `qiskit-sqd` package is installed.

<a id="release-notes-upcoming-release-main-c-api-features"></a>

### C API Features

- Added `qf_<prefix>_non_commutation_edges` and `qf_<prefix>_group_terms_by_non_commutation` for
  each of the four operator representations. The first reports the pairs of terms that do **not**
  commute, i.e. the operator’s *clash graph*, as a flat array of term indices that the caller
  releases with [`qf_edges_free()`](cdoc/qf-operators.html.md#c.qf_edges_free). The second colors that graph to assign group indices in
  place, so that the terms sharing a group index mutually commute.

<a id="release-notes-upcoming-release-main-python-api-upgrade-notes"></a>

### Python API Upgrade Notes

- Group indices with a gap are now rejected. The indices of
  [`groups`](stubs/qiskit_fermions.operators.FermionOperator.html.md#qiskit_fermions.operators.FermionOperator.groups) must form the contiguous range
  `0, 1, ..., num_groups() - 1`, with every index up to the largest one carried by at least one
  term. Assigning the attribute, calling
  [`from_terms_with_groups()`](stubs/qiskit_fermions.operators.FermionOperator.html.md#qiskit_fermions.operators.FermionOperator.from_terms_with_groups) or unpickling an
  operator with indices such as `[0, 2]` now raises a `ValueError` that names the first
  missing index. The same holds for
  [`MajoranaOperator`](stubs/qiskit_fermions.operators.MajoranaOperator.html.md#qiskit_fermions.operators.MajoranaOperator),
  [`EdgeVertexOperator`](stubs/qiskit_fermions.operators.EdgeVertexOperator.html.md#qiskit_fermions.operators.EdgeVertexOperator) and
  [`TransferVertexOperator`](stubs/qiskit_fermions.operators.TransferVertexOperator.html.md#qiskit_fermions.operators.TransferVertexOperator). In the C API,
  [`qf_ferm_op_set_groups()`](cdoc/qf-ferm-op.html.md#c.qf_ferm_op_set_groups), [`qf_maj_op_set_groups()`](cdoc/qf-maj-op.html.md#c.qf_maj_op_set_groups),
  [`qf_edge_op_set_groups()`](cdoc/qf-edge-op.html.md#c.qf_edge_op_set_groups) and [`qf_transfer_op_set_groups()`](cdoc/qf-transfer-op.html.md#c.qf_transfer_op_set_groups) return
  `QfExitCode_ValueError` for such indices.

  Everything that consumes a grouping counts its groups with
  [`num_groups()`](stubs/qiskit_fermions.operators.FermionOperator.html.md#qiskit_fermions.operators.FermionOperator.num_groups), which is the largest index plus
  one, so a gap used to be an empty group: it had an entry of its own in the results of
  [`group_coeff_means()`](stubs/qiskit_fermions.operators.terms.group_coeff_means.html.md#qiskit_fermions.operators.terms.group_coeff_means) and the other per-group functions,
  and needed one in the `weights` of
  [`FermionicQDrift`](stubs/qiskit_fermions.circuit.library.synthesis.FermionicQDrift.html.md#qiskit_fermions.circuit.library.synthesis.FermionicQDrift). If your indices have gaps,
  number the groups again, for example with
  `{index: new for new, index in enumerate(sorted(set(groups)))}`.

- [`MajoranaOperator.relabel_modes()`](stubs/qiskit_fermions.operators.MajoranaOperator.html.md#qiskit_fermions.operators.MajoranaOperator.relabel_modes) now relabels fermionic modes rather than Majorana
  indices, like the other operator classes. The permutation takes one entry per fermionic mode,
  and relabeling mode `k` to `p` moves Majorana index `2 * k` to `2 * p` and
  `2 * k + 1` to `2 * p + 1`. A permutation with one entry per Majorana index, as was
  required before, must be shortened to one entry per mode. A permutation of individual Majorana
  indices is no longer available; rebuild the operator from its terms with the mapped indices
  instead.

- [`MajoranaOperator.get_support()`](stubs/qiskit_fermions.operators.MajoranaOperator.html.md#qiskit_fermions.operators.MajoranaOperator.get_support) now returns fermionic modes rather than Majorana
  indices: Majorana index `m` is reported as mode `m // 2`. Use the new
  [`MajoranaOperator.get_majorana_support()`](stubs/qiskit_fermions.operators.MajoranaOperator.html.md#qiskit_fermions.operators.MajoranaOperator.get_majorana_support) for the Majorana indices.

- The second argument that [`MapperFnEvolutionSynthesis`](stubs/qiskit_fermions.transpiler.passes.synthesis.MapperFnEvolutionSynthesis.html.md#qiskit_fermions.transpiler.passes.synthesis.MapperFnEvolutionSynthesis) passes to its
  [`mapper_fn`](stubs/qiskit_fermions.transpiler.passes.synthesis.MapperFnEvolutionSynthesis.html.md#qiskit_fermions.transpiler.passes.synthesis.MapperFnEvolutionSynthesis.mapper_fn) is now the number of modes of the fermionic
  register that the operator acts on. Before, it was the number of qubits of the
  [`QuantumRegister`](https://quantum.cloud.ibm.com/docs/api/qiskit/circuit#qiskit.circuit.QuantumRegister) that the register is laid out on. The two differ only
  when a register is laid out on more qubits than modes, for example with
  [`CustomF2QLayout`](stubs/qiskit_fermions.transpiler.passes.CustomF2QLayout.html.md#qiskit_fermions.transpiler.passes.CustomF2QLayout). [`jordan_wigner()`](stubs/qiskit_fermions.mappers.library.jordan_wigner.html.md#qiskit_fermions.mappers.library.jordan_wigner) and other mappers whose result has one qubit
  per mode are therefore unaffected. A mapper that computes a width or qubit positions from this
  argument, such as an encoding with ancilla qubits, must be updated to derive them from the
  number of modes instead:
  ```default
  # before
  def with_ancillas(operator, num_qubits):
      num_modes = num_qubits // 2
      ...

  # after
  def with_ancillas(operator, num_modes):
      num_qubits = 2 * num_modes
      ...
  ```

  The mapper returns its operator on as many qubits as the encoding needs for that many modes.
  If the register is wider, the plugin pads the operator with the identity, so the surplus qubits
  stay idle, and it raises a `ValueError` if the operator is wider than the register. Whenever
  the number of modes differs from the number of qubits of the register, the plugin emits a
  `MapperArgumentChangedWarning`. Once your mapper has been updated, silence it with:
  ```default
  from qiskit_fermions.transpiler.passes import MapperArgumentChangedWarning
  warnings.filterwarnings("ignore", category=MapperArgumentChangedWarning)
  ```

  This warning class is transitional: it, and the warning itself, may be removed in any future
  release without a further deprecation period.

<a id="release-notes-upcoming-release-main-c-api-upgrade-notes"></a>

### C API Upgrade Notes

- [`qf_maj_op_relabel_modes()`](cdoc/qf-maj-op.html.md#c.qf_maj_op_relabel_modes) now relabels fermionic modes rather than Majorana indices,
  so the permutation takes one entry per fermionic mode. Relabeling mode `k` to `p` moves
  Majorana index `2 * k` to `2 * p` and `2 * k + 1` to `2 * p + 1`.

- [`qf_maj_op_num_support()`](cdoc/qf-maj-op.html.md#c.qf_maj_op_num_support) and [`qf_maj_op_get_support()`](cdoc/qf-maj-op.html.md#c.qf_maj_op_get_support) now report fermionic
  modes rather than Majorana indices. Use the new [`qf_maj_op_num_majorana_support()`](cdoc/qf-maj-op.html.md#c.qf_maj_op_num_majorana_support) and
  [`qf_maj_op_get_majorana_support()`](cdoc/qf-maj-op.html.md#c.qf_maj_op_get_majorana_support) for the Majorana indices.

- The functions `qf_ferm_op_len`, `qf_maj_op_len`, `qf_edge_op_len` and
  `qf_transfer_op_len` have been renamed to [`qf_ferm_op_num_terms()`](cdoc/qf-ferm-op.html.md#c.qf_ferm_op_num_terms),
  [`qf_maj_op_num_terms()`](cdoc/qf-maj-op.html.md#c.qf_maj_op_num_terms), [`qf_edge_op_num_terms()`](cdoc/qf-edge-op.html.md#c.qf_edge_op_num_terms) and
  [`qf_transfer_op_num_terms()`](cdoc/qf-transfer-op.html.md#c.qf_transfer_op_num_terms), respectively. Their behavior is unchanged; update any call
  sites to the new names:
  ```c
  // before
  size_t num = qf_maj_op_len(op);
  // after
  size_t num = qf_maj_op_num_terms(op);
  ```

  The `_len` names are now reserved, since Qiskit’s C API uses `qk_obs_len` for the total number
  of non-identity factors rather than the number of terms. Naming these `_num_terms` keeps the two
  APIs from disagreeing about what `len` counts.

<a id="release-notes-upcoming-release-main-python-api-deprecation-notes"></a>

### Python API Deprecation Notes

- [`HAS_QISKIT_ADDON_SQD`](pydoc/qiskit_fermions.utils.optionals.html.md#qiskit_fermions.utils.optionals.HAS_QISKIT_ADDON_SQD) is deprecated, because
  `qiskit-addon-sqd` was renamed to `qiskit-sqd`. Install `qiskit-sqd` and use
  [`HAS_QISKIT_SQD`](pydoc/qiskit_fermions.utils.optionals.html.md#qiskit_fermions.utils.optionals.HAS_QISKIT_SQD) instead.

<a id="release-notes-upcoming-release-main-build-system-changes"></a>

### Build System Changes

- The Python build backend is now [maturin](https://www.maturin.rs/) instead of
  `setuptools` with `setuptools-rust`, and `setup.py` no longer exists. Installing with
  `pip install .` or `pip install -e .` works as before, but when building from source:
  * The `SETUPTOOLS_RUST_CARGO_PROFILE` and `RUST_DEBUG` environment variables no longer have
    any effect. Editable installs still compile in debug mode by default; to compile them in
    release mode, pass the profile to `maturin` instead:
    ```sh
    MATURIN_PEP517_ARGS="--profile release" pip install -e .
    ```
  * To rebuild only the Rust extension module of an editable install, replace
    `python setup.py build_rust --inplace [--release]` with
    `maturin develop --skip-install [--release]`, or run `make pyext-dev` (debug mode) or
    `make pyext` (release mode).
  * In an existing source checkout, delete two leftovers of the old build backend, or they keep
    shadowing every new build: the extension module (for example,
    `python/qiskit_fermions/_lib.cpython-313-x86_64-linux-gnu.so`, which Python imports before
    the new `_lib.abi3.so`) and the `python/qiskit_fermions.egg-info` directory (whose entry
    points go stale). `make pyext` and `make pyext-dev` delete both for you.

<a id="release-notes-upcoming-release-main-bug-fixes"></a>

### Bug Fixes

- [`FermionicLieTrotter`](stubs/qiskit_fermions.circuit.library.synthesis.FermionicLieTrotter.html.md#qiskit_fermions.circuit.library.synthesis.FermionicLieTrotter) and
  [`FermionicSuzukiTrotter`](stubs/qiskit_fermions.circuit.library.synthesis.FermionicSuzukiTrotter.html.md#qiskit_fermions.circuit.library.synthesis.FermionicSuzukiTrotter) no longer produce a
  circuit that cannot be lowered to qubits when a factor of the evolved operator acts on no mode.
  This is the case for a constant term, which normal ordering produces (for example from
  $a a^\dagger = 1 - a^\dagger a$), whether it forms a group of its own or the operator is
  split term by term. Each factor was emitted as an
  [`Evolution`](stubs/qiskit_fermions.circuit.library.Evolution.html.md#qiskit_fermions.circuit.library.Evolution) gate on the modes it acts on, so such a
  factor became a gate on no modes, and the fermion-to-qubit synthesis failed with
  `KeyError: 'pop from an empty set'`. The exponential $e^{-i t c}$ of a constant
  $c$ is a global phase, which is now added to the phase of the synthesized circuit. A
  constant with a complex coefficient, whose evolution is not unitary, raises a `ValueError`.

- [`Evolution`](stubs/qiskit_fermions.circuit.library.Evolution.html.md#qiskit_fermions.circuit.library.Evolution),
  [`InitializeModes`](stubs/qiskit_fermions.circuit.library.InitializeModes.html.md#qiskit_fermions.circuit.library.InitializeModes) and
  [`PrepareSlaterDeterminant`](stubs/qiskit_fermions.circuit.library.PrepareSlaterDeterminant.html.md#qiskit_fermions.circuit.library.PrepareSlaterDeterminant) now compare equal only
  when they define the same gate, and they are hashable. Previously, `==` ignored the evolved
  operator and the mode occupation, so for example `InitializeModes([True, False])` compared
  equal to `InitializeModes([False, True])`. The synthesis method and the
  [`atomic`](stubs/qiskit_fermions.circuit.FermionicGate.html.md#qiskit_fermions.circuit.FermionicGate.atomic) flag are not part of the comparison.

- [`generate_preset_jw_pass_manager()`](stubs/qiskit_fermions.transpiler.presets.generate_preset_jw_pass_manager.html.md#qiskit_fermions.transpiler.presets.generate_preset_jw_pass_manager) now lowers an
  [`OrbitalRotation`](stubs/qiskit_fermions.circuit.library.OrbitalRotation.html.md#qiskit_fermions.circuit.library.OrbitalRotation) or a
  [`PrepareSlaterDeterminant`](stubs/qiskit_fermions.circuit.library.PrepareSlaterDeterminant.html.md#qiskit_fermions.circuit.library.PrepareSlaterDeterminant) exactly when its modes are
  not contiguous or not in ascending order on the register. Previously, the result was slightly
  wrong for a rotation with complex entries: under Jordan-Wigner, a Givens factor between modes
  that are not adjacent on the register is a hop with a Z-string, which
  `HopEvolutionSynthesis` declined and left to a product
  formula. The plugin now synthesizes the evolution under any hop with a Z-string exactly. The
  deprecated `GivensDecompositionOrbitalRotationSynthesis`
  and `GivensDecompositionSlaterDeterminantSynthesis`
  are fixed in the same way.

- An [`Evolution`](stubs/qiskit_fermions.circuit.library.Evolution.html.md#qiskit_fermions.circuit.library.Evolution) of a [`MajoranaOperator`](stubs/qiskit_fermions.operators.MajoranaOperator.html.md#qiskit_fermions.operators.MajoranaOperator) can now be mapped to qubits by
  [`MapperFnEvolutionSynthesis`](stubs/qiskit_fermions.transpiler.passes.synthesis.MapperFnEvolutionSynthesis.html.md#qiskit_fermions.transpiler.passes.synthesis.MapperFnEvolutionSynthesis) (as in the preset Jordan-Wigner pass manager), decomposed
  by [`FermionicSuzukiTrotter`](stubs/qiskit_fermions.circuit.library.synthesis.FermionicSuzukiTrotter.html.md#qiskit_fermions.circuit.library.synthesis.FermionicSuzukiTrotter), and sampled by [`QDriftTrotterization`](stubs/qiskit_fermions.transpiler.passes.QDriftTrotterization.html.md#qiskit_fermions.transpiler.passes.QDriftTrotterization) with
  `filter_trivial=True`. All three used to fail.

- [`MergeOrbitalRotations`](stubs/qiskit_fermions.transpiler.passes.MergeOrbitalRotations.html.md#qiskit_fermions.transpiler.passes.MergeOrbitalRotations) now merges only consecutive
  [`OrbitalRotation`](stubs/qiskit_fermions.circuit.library.OrbitalRotation.html.md#qiskit_fermions.circuit.library.OrbitalRotation) gates that act on the same modes in the
  same order. Previously, consecutive rotations on different mode sets, for example on modes
  `(1, 2)`, then `(0, 1, 2)`, then `(1, 2)`, made the pass fail with a `ValueError`, and
  rotations on the same modes in a different order, for example `(0, 1)` followed by `(1, 0)`,
  were merged into a single rotation that prepares a different state.

- [`MergeSlaterDeterminantPreparation`](stubs/qiskit_fermions.transpiler.passes.MergeSlaterDeterminantPreparation.html.md#qiskit_fermions.transpiler.passes.MergeSlaterDeterminantPreparation) now places the
  fused [`PrepareSlaterDeterminant`](stubs/qiskit_fermions.circuit.library.PrepareSlaterDeterminant.html.md#qiskit_fermions.circuit.library.PrepareSlaterDeterminant) on the correct modes
  when it runs after [`RelabelModes`](stubs/qiskit_fermions.transpiler.passes.RelabelModes.html.md#qiskit_fermions.transpiler.passes.RelabelModes). Previously, the
  relabeling was applied a second time to the fused gate, so the circuit prepared a different
  state. This also affected a circuit relabeled with
  [`RelabelModes`](stubs/qiskit_fermions.transpiler.passes.RelabelModes.html.md#qiskit_fermions.transpiler.passes.RelabelModes) and then transpiled with
  [`generate_preset_jw_pass_manager()`](stubs/qiskit_fermions.transpiler.presets.generate_preset_jw_pass_manager.html.md#qiskit_fermions.transpiler.presets.generate_preset_jw_pass_manager), whose optimization
  stage runs the merge.

- The [`OperatorTrait`](stubs/qiskit_fermions.operators.OperatorTrait.html.md#qiskit_fermions.operators.OperatorTrait) protocol now declares `__truediv__` and `__itruediv__` instead of
  `__div__` and `__idiv__`, matching what every operator class implements. Type checkers now
  accept `op / x` and `op /= x` on values annotated as [`OperatorTrait`](stubs/qiskit_fermions.operators.OperatorTrait.html.md#qiskit_fermions.operators.OperatorTrait), and the
  concrete operator classes now conform to the protocol.

- [`QDriftTrotterization`](stubs/qiskit_fermions.transpiler.passes.QDriftTrotterization.html.md#qiskit_fermions.transpiler.passes.QDriftTrotterization) now places the gates it samples
  on the modes of the [`Evolution`](stubs/qiskit_fermions.circuit.library.Evolution.html.md#qiskit_fermions.circuit.library.Evolution) gate they replace, in
  that gate’s order. Previously they were placed on all modes of the circuit, so a gate that did
  not act on every mode of the circuit in order was replaced by gates acting on the wrong modes.

- [`QDriftTrotterization`](stubs/qiskit_fermions.transpiler.passes.QDriftTrotterization.html.md#qiskit_fermions.transpiler.passes.QDriftTrotterization) now compares a sampled term
  with the occupations of the circuit modes that the term acts on. Previously it compared the
  term’s indices within its [`Evolution`](stubs/qiskit_fermions.circuit.library.Evolution.html.md#qiskit_fermions.circuit.library.Evolution) gate with the
  occupations of the circuit modes of the same indices. For a gate that does not act on the
  leading modes of the circuit in order, the pass could therefore keep the wrong terms, or raise
  a `RuntimeError` after rejecting every term.

- [`MergeSlaterDeterminantPreparation`](stubs/qiskit_fermions.transpiler.passes.MergeSlaterDeterminantPreparation.html.md#qiskit_fermions.transpiler.passes.MergeSlaterDeterminantPreparation) now accounts for
  the order of the wires an [`InitializeModes`](stubs/qiskit_fermions.circuit.library.InitializeModes.html.md#qiskit_fermions.circuit.library.InitializeModes) or
  [`OrbitalRotation`](stubs/qiskit_fermions.circuit.library.OrbitalRotation.html.md#qiskit_fermions.circuit.library.OrbitalRotation) is placed on. Previously, a gate placed
  on permuted modes, for example an [`OrbitalRotation`](stubs/qiskit_fermions.circuit.library.OrbitalRotation.html.md#qiskit_fermions.circuit.library.OrbitalRotation) on
  modes `(1, 0)`, was fused with its occupation or unitary as written, so the resulting
  [`PrepareSlaterDeterminant`](stubs/qiskit_fermions.circuit.library.PrepareSlaterDeterminant.html.md#qiskit_fermions.circuit.library.PrepareSlaterDeterminant) prepared a different state.

<a id="release-notes-upcoming-release-main-other-notes"></a>

### Other Notes

- The source distribution (sdist) now contains the Rust sources (`Cargo.toml`, `Cargo.lock`
  and the `crates/` directory), so `pip install` can build `qiskit-fermions` from it.
  Previous source distributions lacked them and could not be built.

- The optional downstream dependency `ffsim>=0.0.86` now fully supports
  Windows and we have adjusted our documentation and guidance accordingly.

<a id="release-notes-0-4-0"></a>

## 0.4.0

<a id="release-notes-0-4-0-prelude"></a>

### Prelude

This release moves the synthesis of fermionic gates into fermionic space. The new
[`F2FSynthesis`](stubs/qiskit_fermions.transpiler.passes.F2FSynthesis.html.md#qiskit_fermions.transpiler.passes.F2FSynthesis) pass is the fermion-to-fermion
counterpart of [`F2QSynthesis`](stubs/qiskit_fermions.transpiler.passes.F2QSynthesis.html.md#qiskit_fermions.transpiler.passes.F2QSynthesis): it breaks a gate down
into smaller fermionic gates with the plugin that you name for it, before any encoding is
chosen. The product formulas, the qDRIFT protocol and the Givens decompositions of an
[`OrbitalRotation`](stubs/qiskit_fermions.circuit.library.OrbitalRotation.html.md#qiskit_fermions.circuit.library.OrbitalRotation) and a
[`PrepareSlaterDeterminant`](stubs/qiskit_fermions.circuit.library.PrepareSlaterDeterminant.html.md#qiskit_fermions.circuit.library.PrepareSlaterDeterminant) are all available as such
plugins, so these gates are no longer tied to the Jordan-Wigner mapping.

The Jordan-Wigner preset pass manager builds on this and now produces shorter, and in the case of
hops exact, circuits. A new [`MergeEvolutions`](stubs/qiskit_fermions.transpiler.passes.MergeEvolutions.html.md#qiskit_fermions.transpiler.passes.MergeEvolutions) pass
further reduces the number of gates by fusing consecutive evolutions.

Several existing passes and plugins are deprecated in favor of
[`F2FSynthesis`](stubs/qiskit_fermions.transpiler.passes.F2FSynthesis.html.md#qiskit_fermions.transpiler.passes.F2FSynthesis); please see the deprecation notes below
for how to migrate. This release also includes bug fixes (see below) and adds support for
Qiskit 2.6.

<a id="release-notes-0-4-0-python-api-features"></a>

### Python API Features

- Added `HopEvolutionSynthesis`, a plugin for Qiskit’s
  [`HighLevelSynthesis`](https://quantum.cloud.ibm.com/docs/api/qiskit/qiskit.transpiler.passes.HighLevelSynthesis) that synthesizes the
  [`PauliEvolutionGate`](https://quantum.cloud.ibm.com/docs/api/qiskit/qiskit.circuit.library.PauliEvolutionGate) of a hop between two qubits (the image of a
  fermionic hop between adjacent modes under the Jordan-Wigner mapping) as a single
  [`XXPlusYYGate`](https://quantum.cloud.ibm.com/docs/api/qiskit/qiskit.circuit.library.XXPlusYYGate). The gate is the exact evolution, native to
  common basis-gate sets, and cheaper in two-qubit gates than the generic synthesis. Any other
  gate is left to the next synthesis method.

- Added the [`F2FSynthesis`](stubs/qiskit_fermions.transpiler.passes.F2FSynthesis.html.md#qiskit_fermions.transpiler.passes.F2FSynthesis) transpiler pass, the
  fermion-to-fermion counterpart of [`F2QSynthesis`](stubs/qiskit_fermions.transpiler.passes.F2QSynthesis.html.md#qiskit_fermions.transpiler.passes.F2QSynthesis). It
  breaks gates down into circuits of smaller fermionic gates, with the plugin that its `config`
  names for each type of gate:
  ```default
  pm.optimization = FermionicPassManager(
      [F2FSynthesis({"Evolution": ("SuzukiTrotter", (), {"order": 2, "reps": 4})})]
  )
  ```

  The plugins follow the same scheme as those of the fermion-to-qubit stage. They implement the
  [`F2FSynthesisPlugin`](stubs/qiskit_fermions.circuit.library.synthesis.F2FSynthesisPlugin.html.md#qiskit_fermions.circuit.library.synthesis.F2FSynthesisPlugin) protocol, are managed by the
  [`F2FSynthesisPluginManager`](stubs/qiskit_fermions.circuit.library.synthesis.F2FSynthesisPluginManager.html.md#qiskit_fermions.circuit.library.synthesis.F2FSynthesisPluginManager), and are registered
  under the `qiskit_fermions.circuit.synthesis` entry-point group as `<gate>.<method>`. The
  builtin ones are `Evolution.LieTrotter` and `Evolution.SuzukiTrotter`. A plugin instance can
  be given to the pass directly instead, in which case no entry point is needed.

- Added a `min_num_modes()` method to [`FermionOperator`](stubs/qiskit_fermions.operators.FermionOperator.html.md#qiskit_fermions.operators.FermionOperator),
  [`MajoranaOperator`](stubs/qiskit_fermions.operators.MajoranaOperator.html.md#qiskit_fermions.operators.MajoranaOperator),
  [`EdgeVertexOperator`](stubs/qiskit_fermions.operators.EdgeVertexOperator.html.md#qiskit_fermions.operators.EdgeVertexOperator) and
  [`TransferVertexOperator`](stubs/qiskit_fermions.operators.TransferVertexOperator.html.md#qiskit_fermions.operators.TransferVertexOperator), returning the smallest number of
  modes that can host the operator (`0` if it acts on none). For a Majorana operator this
  counts fermionic modes.

- Added the [`MergeEvolutions`](stubs/qiskit_fermions.transpiler.passes.MergeEvolutions.html.md#qiskit_fermions.transpiler.passes.MergeEvolutions) transpiler pass. It fuses
  consecutive [`Evolution`](stubs/qiskit_fermions.circuit.library.Evolution.html.md#qiskit_fermions.circuit.library.Evolution) gates of equivalent operators
  on the same modes into a single gate with the summed evolution time, which is exact. This
  removes the repeated factor where, for example, two repetitions of a product formula meet.

- [`FermionicSuzukiTrotter`](stubs/qiskit_fermions.circuit.library.synthesis.FermionicSuzukiTrotter.html.md#qiskit_fermions.circuit.library.synthesis.FermionicSuzukiTrotter) gained a
  `merge_adjacent` argument, which is enabled by default. It fuses neighboring gates of the
  same factor, as found at the seams between repetitions and between the sub-sweeps of the
  higher orders. The product formula is unchanged, but the synthesized circuit has fewer gates.
  Pass `merge_adjacent=False` to obtain the previous gate sequence.

- An [`OrbitalRotation`](stubs/qiskit_fermions.circuit.library.OrbitalRotation.html.md#qiskit_fermions.circuit.library.OrbitalRotation) is now decomposed in fermionic
  space, before any encoding is chosen. The new
  [`FermionicGivensDecomposition`](stubs/qiskit_fermions.circuit.library.synthesis.FermionicGivensDecomposition.html.md#qiskit_fermions.circuit.library.synthesis.FermionicGivensDecomposition), registered as
  `OrbitalRotation.Givens`, factorizes the rotation into atomic
  [`Evolution`](stubs/qiskit_fermions.circuit.library.Evolution.html.md#qiskit_fermions.circuit.library.Evolution) gates on one or two modes each.

- [`generate_preset_jw_pass_manager()`](stubs/qiskit_fermions.transpiler.presets.generate_preset_jw_pass_manager.html.md#qiskit_fermions.transpiler.presets.generate_preset_jw_pass_manager) runs
  [`F2FSynthesis`](stubs/qiskit_fermions.transpiler.passes.F2FSynthesis.html.md#qiskit_fermions.transpiler.passes.F2FSynthesis) with `{"OrbitalRotation": "Givens"}`
  last in its `optimization` stage, after the passes that consume orbital rotations as such.

- The qDRIFT protocol is now a fermion-to-fermion synthesis method on an equal footing with the
  product formulas. [`FermionicQDrift`](stubs/qiskit_fermions.circuit.library.synthesis.FermionicQDrift.html.md#qiskit_fermions.circuit.library.synthesis.FermionicQDrift) is
  registered as `Evolution.QDrift`, so it is selected like any other method:
  ```default
  F2FSynthesis({"Evolution": ("QDrift", (num_terms,), {"rng": 42})})
  ```

  It takes the `num_terms`, `weights` and `rng` arguments that
  [`QDriftTrotterization`](stubs/qiskit_fermions.transpiler.passes.QDriftTrotterization.html.md#qiskit_fermions.transpiler.passes.QDriftTrotterization) took.

- [`QDriftTrotterization`](stubs/qiskit_fermions.transpiler.passes.QDriftTrotterization.html.md#qiskit_fermions.transpiler.passes.QDriftTrotterization) now draws an
  [`Evolution`](stubs/qiskit_fermions.circuit.library.Evolution.html.md#qiskit_fermions.circuit.library.Evolution) gate with the
  [`FermionicQDrift`](stubs/qiskit_fermions.circuit.library.synthesis.FermionicQDrift.html.md#qiskit_fermions.circuit.library.synthesis.FermionicQDrift) that the gate carries as its
  `synthesis`, which lets every gate of a circuit hold the `weights` of its own operator. The
  method passed to the pass is now optional and applies to the gates that carry none; a gate with
  neither is left in place, with a `UserWarning`. A `synthesis` that is not a
  `FermionicQDrift` is ignored by the pass.

- A [`PrepareSlaterDeterminant`](stubs/qiskit_fermions.circuit.library.PrepareSlaterDeterminant.html.md#qiskit_fermions.circuit.library.PrepareSlaterDeterminant) is now decomposed in
  fermionic space, before any encoding is chosen. The new
  [`FermionicSlaterGivensDecomposition`](stubs/qiskit_fermions.circuit.library.synthesis.FermionicSlaterGivensDecomposition.html.md#qiskit_fermions.circuit.library.synthesis.FermionicSlaterGivensDecomposition),
  registered as `PrepareSlaterDeterminant.Givens`, turns the gate into an
  [`InitializeModes`](stubs/qiskit_fermions.circuit.library.InitializeModes.html.md#qiskit_fermions.circuit.library.InitializeModes) of the reference followed by atomic
  [`Evolution`](stubs/qiskit_fermions.circuit.library.Evolution.html.md#qiskit_fermions.circuit.library.Evolution) gates.

<a id="release-notes-0-4-0-c-api-features"></a>

### C API Features

- Added [`qf_ferm_op_min_num_modes()`](cdoc/qf-ferm-op.html.md#c.qf_ferm_op_min_num_modes), [`qf_maj_op_min_num_modes()`](cdoc/qf-maj-op.html.md#c.qf_maj_op_min_num_modes),
  [`qf_edge_op_min_num_modes()`](cdoc/qf-edge-op.html.md#c.qf_edge_op_min_num_modes) and [`qf_transfer_op_min_num_modes()`](cdoc/qf-transfer-op.html.md#c.qf_transfer_op_min_num_modes), which return the
  smallest number of modes that can host an operator (`0` if it acts on none). For a Majorana
  operator this counts fermionic modes.

<a id="release-notes-0-4-0-python-api-upgrade-notes"></a>

### Python API Upgrade Notes

- [`generate_preset_jw_pass_manager()`](stubs/qiskit_fermions.transpiler.presets.generate_preset_jw_pass_manager.html.md#qiskit_fermions.transpiler.presets.generate_preset_jw_pass_manager) now registers the
  `HopEvolutionSynthesis` ahead of the methods that its
  `hls_config` lists for `PauliEvolution`, or ahead of the default method if none is given.
  This is unconditional, in the same way that the preset has always lowered an orbital rotation
  to [`XXPlusYYGate`](https://quantum.cloud.ibm.com/docs/api/qiskit/qiskit.circuit.library.XXPlusYYGate)s: a method that the given configuration lists
  (including `"default"`) only applies to what is not a hop. The given configuration is extended
  and not modified. For a hop with a complex amplitude, the
  [`XXPlusYYGate`](https://quantum.cloud.ibm.com/docs/api/qiskit/qiskit.circuit.library.XXPlusYYGate) replaces a product-formula approximation, so the
  circuit is both shorter and exact where it was previously only accurate up to the Trotter error.
  To opt out, assemble a pipeline from the individual stages instead of using the preset.

- The `FermionicEvolutionSynthesis` base class was removed. A synthesis method for an
  [`Evolution`](stubs/qiskit_fermions.circuit.library.Evolution.html.md#qiskit_fermions.circuit.library.Evolution) is any object with a `synthesize(gate)`
  method that returns a [`FermionicCircuit`](stubs/qiskit_fermions.circuit.FermionicCircuit.html.md#qiskit_fermions.circuit.FermionicCircuit); it no longer needs to
  derive from a class. The type of the `synthesis` argument is now
  [`F2FSynthesisPlugin`](stubs/qiskit_fermions.circuit.library.synthesis.F2FSynthesisPlugin.html.md#qiskit_fermions.circuit.library.synthesis.F2FSynthesisPlugin).

- [`FermionicSuzukiTrotter`](stubs/qiskit_fermions.circuit.library.synthesis.FermionicSuzukiTrotter.html.md#qiskit_fermions.circuit.library.synthesis.FermionicSuzukiTrotter) now fuses
  neighboring gates of the same factor by default, so for `reps > 1` or `order >= 4` it
  emits fewer, longer-evolving gates than before. The result is mathematically identical. Pass
  `merge_adjacent=False` to keep the previous gate sequence.

- A custom `weights` array of the qDRIFT sampling is no longer rejected up front for a circuit
  with more than one [`Evolution`](stubs/qiskit_fermions.circuit.library.Evolution.html.md#qiskit_fermions.circuit.library.Evolution) gate, since the method
  that holds it is stateless and sees one gate at a time. Its length is still checked against
  every gate it is given, so a mismatch raises a `ValueError` as before.

<a id="release-notes-0-4-0-python-api-deprecation-notes"></a>

### Python API Deprecation Notes

- The `FermionicTrotterization` transpiler pass is deprecated in favor of
  [`F2FSynthesis`](stubs/qiskit_fermions.transpiler.passes.F2FSynthesis.html.md#qiskit_fermions.transpiler.passes.F2FSynthesis), which acts on any gate that can be
  broken down and not only on an [`Evolution`](stubs/qiskit_fermions.circuit.library.Evolution.html.md#qiskit_fermions.circuit.library.Evolution).
  Where `FermionicTrotterization(method, apply=..., filter=...)` was used, write
  `F2FSynthesis({"Evolution": method}, apply=..., filter=...)`, or
  name a registered method such as `{"Evolution": "LieTrotter"}`.

- The `OrbitalRotation.GivensDecomposition` and
  `PrepareSlaterDeterminant.GivensDecompositionSlater` fermion-to-qubit synthesis plugins (the
  classes `GivensDecompositionOrbitalRotationSynthesis` and
  `GivensDecompositionSlaterDeterminantSynthesis`) are deprecated. They still work by running
  the fermionic decomposition of [`F2FSynthesis`](stubs/qiskit_fermions.transpiler.passes.F2FSynthesis.html.md#qiskit_fermions.transpiler.passes.F2FSynthesis) directly
  and mapping the result under Jordan-Wigner, emitting the same gates as before. Instead, configure
  [`F2FSynthesis`](stubs/qiskit_fermions.transpiler.passes.F2FSynthesis.html.md#qiskit_fermions.transpiler.passes.F2FSynthesis) with `{"OrbitalRotation": "Givens"}`
  or `{"PrepareSlaterDeterminant": "Givens"}` in the `optimization` stage, after which any
  encoding that can map an [`Evolution`](stubs/qiskit_fermions.circuit.library.Evolution.html.md#qiskit_fermions.circuit.library.Evolution) handles the gate.
  A pipeline assembled by hand also needs the
  `HopEvolutionSynthesis` in its `qubit` stage to
  obtain [`XXPlusYYGate`](https://quantum.cloud.ibm.com/docs/api/qiskit/qiskit.circuit.library.XXPlusYYGate)s, as the Jordan-Wigner preset has.
  The `minimize_2q_gate_count` argument of the Slater plugin, the peeling of disjoint
  unit-orbitals, was removed: it has no effect any more and warns.

- The former signature of [`QDriftTrotterization`](stubs/qiskit_fermions.transpiler.passes.QDriftTrotterization.html.md#qiskit_fermions.transpiler.passes.QDriftTrotterization),
  `QDriftTrotterization(num_terms, *, filter_trivial=False, weights=None, rng=None)`, is
  deprecated. Passing an `int` first returns a pass that samples by itself. Instead, write
  `F2FSynthesis({"Evolution": FermionicQDrift(num_terms, weights=..., rng=...)})` where
  `filter_trivial` was `False`, and
  `QDriftTrotterization(FermionicQDrift(num_terms, weights=..., rng=...))` where it was `True`.

<a id="release-notes-0-4-0-bug-fixes"></a>

### Bug Fixes

- [`F2QSynthesis`](stubs/qiskit_fermions.transpiler.passes.F2QSynthesis.html.md#qiskit_fermions.transpiler.passes.F2QSynthesis),
  [`RelabelModes`](stubs/qiskit_fermions.transpiler.passes.RelabelModes.html.md#qiskit_fermions.transpiler.passes.RelabelModes) and
  [`QDriftTrotterization`](stubs/qiskit_fermions.transpiler.passes.QDriftTrotterization.html.md#qiskit_fermions.transpiler.passes.QDriftTrotterization) now visit a circuit’s
  instructions in circuit order rather than in the order in which the DAG stores them. The two
  differ after a pass has replaced a node by a sub-circuit, for example when
  [`FermionicTrotterization`](stubs/qiskit_fermions.transpiler.passes.FermionicTrotterization.html.md#qiskit_fermions.transpiler.passes.FermionicTrotterization) expands several
  [`Evolution`](stubs/qiskit_fermions.circuit.library.Evolution.html.md#qiskit_fermions.circuit.library.Evolution) gates. These passes rebuild their output
  node by node, so the factors of two successive replacements could be interleaved, producing a
  well-formed circuit that implements a different unitary.

- [`FermionicSuzukiTrotter`](stubs/qiskit_fermions.circuit.library.synthesis.FermionicSuzukiTrotter.html.md#qiskit_fermions.circuit.library.synthesis.FermionicSuzukiTrotter) now raises a
  `ValueError` on construction when `order` is `< 1`. Previously these values were
  accepted and synthesis then failed with a `RecursionError`, unless the evolved operator
  had a single factor.

<a id="release-notes-0-4-0-other-notes"></a>

### Other Notes

- `qiskit~=2.6.0` is now supported in addition to `qiskit~=2.5.0`. The Qiskit requirement
  is now `qiskit>=2.5.0,<2.7`.
