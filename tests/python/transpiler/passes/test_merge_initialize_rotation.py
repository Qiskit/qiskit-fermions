# This code is a Qiskit project.
#
# (C) Copyright IBM 2026.
#
# This code is licensed under the Apache License, Version 2.0. You may
# obtain a copy of this license in the LICENSE.txt file in the root directory
# of this source tree or at https://www.apache.org/licenses/LICENSE-2.0.
#
# Any modifications or derivative works of this code must retain this
# copyright notice, and modified files need to carry a notice indicating
# that they have been altered from the originals.

"""Tests for the MergeSlaterDeterminantPreparation optimization pass."""

from __future__ import annotations

import numpy as np
import pytest
from qiskit import ClassicalRegister, QuantumRegister
from qiskit.dagcircuit import DAGCircuit
from qiskit.passmanager import MultiStagePassManager
from qiskit.quantum_info import Statevector
from qiskit_fermions.circuit import FermionicCircuit
from qiskit_fermions.circuit.library import (
    UCJ,
    Evolution,
    InitializeModes,
    OrbitalRotation,
    PrepareSlaterDeterminant,
)
from qiskit_fermions.operators import FermionOperator
from qiskit_fermions.operators.fermion_action import ann, cre
from qiskit_fermions.transpiler import FermionicCircuitToDAG
from qiskit_fermions.transpiler.passes import (
    MergeSlaterDeterminantPreparation,
    RelabelModes,
)

from ...utils import random_unitary, reference_pass_manager


def _nodes(dag) -> list[tuple[str, list[int]]]:
    """Returns the ``(op name, sorted global mode indices)`` of a DAG in topological order."""
    return [
        (node.op.name, sorted(dag.find_bit(qubit).index for qubit in node.qargs))
        for node in dag.topological_op_nodes()
    ]


def _merge(circ: FermionicCircuit) -> list[tuple[str, list[int]]]:
    """Runs the merge pass on ``circ`` and returns its post-merge node list."""
    dag = FermionicCircuitToDAG().run(circ)
    out = MergeSlaterDeterminantPreparation().run(dag)
    return _nodes(out)


def _block_diag(mat_a: np.ndarray, mat_b: np.ndarray) -> np.ndarray:
    """Assembles a block-spin orbital rotation from independent alpha/beta rotations."""
    norb = mat_a.shape[0]
    full = np.zeros((2 * norb, 2 * norb), dtype=complex)
    full[:norb, :norb] = mat_a
    full[norb:, norb:] = mat_b
    return full


# --- positive cases: the three supported patterns fuse -----------------------------------------


def test_merge_full_sector():
    """An InitializeModes followed by an OrbitalRotation on the same modes fuses into one gate."""
    circ = FermionicCircuit(4)
    circ.append(InitializeModes([1, 1, 0, 0]), circ.modes)
    circ.append(OrbitalRotation(random_unitary(4, seed=1)), circ.modes)

    assert _merge(circ) == [("PrepareSlaterDeterminant", [0, 1, 2, 3])]


def test_merge_per_sector():
    """Two separate per-sector init+rotation pairs each fuse independently."""
    circ = FermionicCircuit(4)
    circ.append(InitializeModes([1, 0]), circ.modes[:2])
    circ.append(OrbitalRotation(random_unitary(2, seed=1)), circ.modes[:2])
    circ.append(InitializeModes([1, 0]), circ.modes[2:])
    circ.append(OrbitalRotation(random_unitary(2, seed=2)), circ.modes[2:])

    assert _merge(circ) == [
        ("PrepareSlaterDeterminant", [0, 1]),
        ("PrepareSlaterDeterminant", [2, 3]),
    ]


def test_merge_global_init_per_spin_rotations():
    """A full-register init split by two per-spin rotations emits two gates (one per sector)."""
    circ = FermionicCircuit(4)
    circ.append(InitializeModes([1, 0, 1, 0]), circ.modes)
    circ.append(OrbitalRotation(random_unitary(2, seed=1)), circ.modes[:2])
    circ.append(OrbitalRotation(random_unitary(2, seed=2)), circ.modes[2:])

    assert _merge(circ) == [
        ("PrepareSlaterDeterminant", [0, 1]),
        ("PrepareSlaterDeterminant", [2, 3]),
    ]


def test_merge_global_init_per_spin_rotations_beta_first():
    """Pattern 3 fires regardless of the order the two per-spin rotations appear in."""
    circ = FermionicCircuit(4)
    circ.append(InitializeModes([1, 0, 1, 0]), circ.modes)
    circ.append(OrbitalRotation(random_unitary(2, seed=2)), circ.modes[2:])
    circ.append(OrbitalRotation(random_unitary(2, seed=1)), circ.modes[:2])

    assert _merge(circ) == [
        ("PrepareSlaterDeterminant", [0, 1]),
        ("PrepareSlaterDeterminant", [2, 3]),
    ]


def test_merge_splits_occupation_per_sector():
    """Pattern 3 splits the global occupation at the sector boundary onto the two gates."""
    circ = FermionicCircuit(4)
    circ.append(InitializeModes([True, False, False, True]), circ.modes)
    circ.append(OrbitalRotation(random_unitary(2, seed=1)), circ.modes[:2])
    circ.append(OrbitalRotation(random_unitary(2, seed=2)), circ.modes[2:])

    dag = FermionicCircuitToDAG().run(circ)
    out = MergeSlaterDeterminantPreparation().run(dag)
    gates = [node.op for node in out.topological_op_nodes()]

    assert all(isinstance(gate, PrepareSlaterDeterminant) for gate in gates)
    alpha, beta = gates
    np.testing.assert_array_equal(alpha.occupation, [True, False])
    np.testing.assert_array_equal(beta.occupation, [False, True])


# --- negative cases: unmatched shapes are left untouched ----------------------------------------


def test_no_merge_when_not_adjacent():
    """An operation between the init and rotation blocks the fusion."""
    circ = FermionicCircuit(2)
    circ.append(InitializeModes([1, 0]), circ.modes)
    number_op = FermionOperator.from_dict({(cre(0), ann(0)): 1.0})
    circ.append(Evolution(2, number_op, time=0.5), circ.modes)
    circ.append(OrbitalRotation(random_unitary(2, seed=1)), circ.modes)

    assert _merge(circ) == [
        ("InitializeModes", [0, 1]),
        ("Evolution", [0, 1]),
        ("OrbitalRotation", [0, 1]),
    ]


def test_no_merge_across_barrier():
    """A barrier between the init and the rotation blocks the fusion.

    This is the documented way to keep an initialization and the rotation following it as separate
    gates, so it is locked in here: the pattern requires the rotation to immediately follow the init,
    and a barrier is an intervening op node that breaks that adjacency.
    """
    circ = FermionicCircuit(2)
    circ.append(InitializeModes([1, 0]), circ.modes)
    circ.barrier()
    circ.append(OrbitalRotation(random_unitary(2, seed=1)), circ.modes)

    assert _merge(circ) == [
        ("InitializeModes", [0, 1]),
        ("barrier", [0, 1]),
        ("OrbitalRotation", [0, 1]),
    ]


def test_copied_node_keeps_its_classical_bits():
    """A node copied through the pass keeps the classical bits it acts on.

    ``DAGCircuit.apply_operation_back`` defaults ``cargs`` to an empty tuple and does *not* complain
    when it is omitted, so a pass that forwards only ``qargs`` silently turns a measurement into a
    zero-clbit one. That corrupts the circuit rather than failing, hence the explicit regression.
    """
    circ = FermionicCircuit(2)
    circ.append(InitializeModes([1, 0]), circ.modes)
    creg = ClassicalRegister(2, "meas")
    circ._inner.add_register(creg)
    for mode, clbit in zip(circ.modes, creg, strict=True):
        circ._inner.measure(mode, clbit)

    out = MergeSlaterDeterminantPreparation().run(FermionicCircuitToDAG().run(circ))

    measures = [node for node in out.topological_op_nodes() if node.op.name == "measure"]
    assert len(measures) == 2
    assert [
        (out.find_bit(node.qargs[0]).index, out.find_bit(node.cargs[0]).index) for node in measures
    ] == [(0, 0), (1, 1)]


def test_no_merge_across_measurement():
    """A measurement between the init and the rotation blocks the fusion.

    The fusion requires the rotation to *immediately* follow the initialization. A measurement is an
    intervening op node, so it breaks that adjacency exactly as a barrier does -- which matters
    because fusing across a readout would change what the circuit measures.
    """
    circ = FermionicCircuit(2)
    circ.append(InitializeModes([1, 0]), circ.modes)
    creg = ClassicalRegister(1, "c")
    circ._inner.add_register(creg)
    circ._inner.measure(circ.modes[0], creg[0])
    circ.append(OrbitalRotation(random_unitary(2, seed=1)), circ.modes)

    assert _merge(circ) == [
        ("InitializeModes", [0, 1]),
        ("measure", [0]),
        ("OrbitalRotation", [0, 1]),
    ]


def test_no_merge_when_rotation_is_not_a_spin_half():
    """A single rotation on a partial sub-range that is not a contiguous spin half does not fuse."""
    circ = FermionicCircuit(4)  # norb = 2: the only valid halves are [0, 1] and [2, 3]
    circ.append(InitializeModes([1, 1, 0, 0]), circ.modes)
    circ.append(OrbitalRotation(random_unitary(3, seed=1)), circ.modes[:3])

    assert _merge(circ) == [
        ("InitializeModes", [0, 1, 2, 3]),
        ("OrbitalRotation", [0, 1, 2]),
    ]


def test_no_merge_when_odd_number_of_modes():
    """An odd-mode register cannot be split into two spin halves, so Pattern 3 does not fire.

    The single rotation on modes ``[0, 1]`` does not cover the full init range ``[0, 1, 2]``, so
    Pattern 1/2 falls through to the Pattern 3 spin-half check, which bails out on the odd mode
    count and leaves the circuit unchanged.
    """
    circ = FermionicCircuit(3)
    circ.append(InitializeModes([1, 1, 0]), circ.modes)
    circ.append(OrbitalRotation(random_unitary(2, seed=1)), circ.modes[:2])

    assert _merge(circ) == [
        ("InitializeModes", [0, 1, 2]),
        ("OrbitalRotation", [0, 1]),
    ]


def test_run_rejects_multiple_registers():
    """``run`` only supports a single fermionic register."""
    dag = DAGCircuit()
    dag.add_qreg(QuantumRegister(2, "a"))
    dag.add_qreg(QuantumRegister(2, "b"))

    with pytest.raises(NotImplementedError, match=r"more than .*a single register"):
        MergeSlaterDeterminantPreparation().run(dag)


def test_no_merge_rotation_without_init():
    """An OrbitalRotation with no preceding InitializeModes is left untouched."""
    circ = FermionicCircuit(2)
    circ.append(OrbitalRotation(random_unitary(2, seed=1)), circ.modes)

    assert _merge(circ) == [("OrbitalRotation", [0, 1])]


def test_merge_only_one_per_spin_rotation():
    """A full-register init with only one per-spin rotation fuses, identity-padding the other half.

    The unrotated (beta) half is prepared with an identity rotation, which synthesizes to just its
    reference X gates -- so the fusion still emits two :class:`.PrepareSlaterDeterminant` gates at no
    extra gate cost while unlocking the reduced Slater synthesis on the rotated (alpha) half.
    """
    circ = FermionicCircuit(4)
    circ.append(InitializeModes([1, 0, 1, 0]), circ.modes)
    circ.append(OrbitalRotation(random_unitary(2, seed=1)), circ.modes[:2])

    assert _merge(circ) == [
        ("PrepareSlaterDeterminant", [0, 1]),
        ("PrepareSlaterDeterminant", [2, 3]),
    ]


def test_merge_only_one_per_spin_rotation_beta():
    """The single-rotation fusion also works when it is the beta half that is rotated."""
    circ = FermionicCircuit(4)
    circ.append(InitializeModes([1, 0, 1, 0]), circ.modes)
    circ.append(OrbitalRotation(random_unitary(2, seed=1)), circ.modes[2:])

    assert _merge(circ) == [
        ("PrepareSlaterDeterminant", [0, 1]),
        ("PrepareSlaterDeterminant", [2, 3]),
    ]


def test_merge_single_rotation_identity_pad_preserves_state():
    """Identity-padding the unrotated half preserves the state up to a global phase, no phase gates.

    Compares the merged circuit (one reduced Slater prep + one identity-padded prep) against the
    unmerged InitializeModes + single OrbitalRotation reference lowered by the same square path.
    """
    circ = FermionicCircuit(4)
    circ.append(InitializeModes([1, 0, 1, 0]), circ.modes)
    circ.append(OrbitalRotation(random_unitary(2, seed=3)), circ.modes[:2])

    reference = _reference_pass_manager().run(circ)
    merged = _merged_pass_manager().run(circ)

    _assert_equal_up_to_global_phase(reference, merged)
    # the identity-padded half adds no gates; the reduced decomposition carries no phase gates
    assert not {"p", "rz"} & set(merged.count_ops())


# --- equivalence + payoff -----------------------------------------------------------------------


def _reference_pass_manager() -> MultiStagePassManager:
    """The trusted square path for a separate InitializeModes + OrbitalRotation."""
    return reference_pass_manager(optimization_level=0)


def _merged_pass_manager() -> MultiStagePassManager:
    """The reduced Slater path plus the square fallbacks for anything not fused."""
    return reference_pass_manager([MergeSlaterDeterminantPreparation()], optimization_level=0)


def _assert_equal_up_to_global_phase(qc_a, qc_b):
    sv_a = Statevector(qc_a).data
    sv_b = Statevector(qc_b).data
    k = int(np.argmax(np.abs(sv_b)))
    phase = sv_a[k] / sv_b[k]
    np.testing.assert_allclose(sv_a, phase * sv_b, atol=1e-10)


def test_merge_preserves_state_and_reduces_gate_count():
    """Transpiling the merged circuit yields the same state, with fewer gates and no phases."""
    circ = FermionicCircuit(4)
    circ.append(InitializeModes([1, 1, 0, 0]), circ.modes)
    circ.append(OrbitalRotation(random_unitary(4, seed=9)), circ.modes)

    reference = _reference_pass_manager().run(circ)
    merged = _merged_pass_manager().run(circ)

    _assert_equal_up_to_global_phase(reference, merged)

    ref_ops = reference.count_ops()
    merged_ops = merged.count_ops()
    assert merged_ops.get("xx_plus_yy", 0) < ref_ops.get("xx_plus_yy", 0)
    # the reduced decomposition carries no diagonal phase gates
    assert not {"p", "rz"} & set(merged_ops)


@pytest.mark.parametrize(
    ("num_modes", "occupation", "init_wires", "rotation_wires"),
    [
        # pattern 1: the init, the rotation, or both on reversed wires
        (2, [1, 0], [0, 1], [[1, 0]]),
        (2, [1, 0], [1, 0], [[0, 1]]),
        (2, [1, 0], [1, 0], [[1, 0]]),
        # pattern 3: a per-spin rotation on reversed wires, in either half
        (4, [1, 0, 1, 0], [0, 1, 2, 3], [[1, 0]]),
        (4, [1, 0, 1, 0], [0, 1, 2, 3], [[3, 2]]),
        (4, [1, 0, 1, 0], [0, 1, 2, 3], [[1, 0], [3, 2]]),
        # pattern 3: a full-register init on permuted wires
        (4, [1, 0, 0, 1], [1, 0, 3, 2], [[0, 1], [2, 3]]),
    ],
)
def test_merge_on_permuted_wires_preserves_state(num_modes, occupation, init_wires, rotation_wires):
    """A gate on permuted wires fuses with its occupation and unitary in the order of its wires.

    Both gates index their payload in the order of their own wires, so fusing them as written onto
    sorted wires prepares a different state. The rotations act on adjacent modes here, on which the
    unmerged reference synthesis is exact.
    """
    circ = FermionicCircuit(num_modes)
    circ.append(InitializeModes(occupation), [circ.modes[i] for i in init_wires])
    for seed, wires in enumerate(rotation_wires, start=1):
        circ.append(OrbitalRotation(random_unitary(2, seed=seed)), [circ.modes[i] for i in wires])

    assert all(name == "PrepareSlaterDeterminant" for name, _ in _merge(circ))
    _assert_equal_up_to_global_phase(
        _reference_pass_manager().run(circ), _merged_pass_manager().run(circ)
    )


def test_merge_on_permuted_wires_reorders_payload():
    """The fused gate carries the occupation and unitary permuted into sorted mode order.

    This checks the payload directly rather than the synthesized state, so it covers a full
    permutation of a four-mode rotation, whose rotations are not all between adjacent modes.
    """
    occupation = np.array([1, 1, 0, 0], dtype=bool)
    unitary = random_unitary(4, seed=2)
    init_wires, rotation_wires = [2, 0, 3, 1], [3, 1, 0, 2]
    circ = FermionicCircuit(4)
    circ.append(InitializeModes(occupation), [circ.modes[i] for i in init_wires])
    circ.append(OrbitalRotation(unitary), [circ.modes[i] for i in rotation_wires])

    out = MergeSlaterDeterminantPreparation().run(FermionicCircuitToDAG().run(circ))
    (node,) = out.topological_op_nodes()

    assert [out.find_bit(qubit).index for qubit in node.qargs] == [0, 1, 2, 3]
    init_perm, rotation_perm = np.argsort(init_wires), np.argsort(rotation_wires)
    np.testing.assert_array_equal(node.op.occupation, occupation[init_perm])
    np.testing.assert_allclose(
        node.op.rotation_unitary, unitary[np.ix_(rotation_perm, rotation_perm)]
    )


@pytest.mark.parametrize(
    ("occupation", "rotations", "permutation"),
    [
        # pattern 1, with one and with two occupied modes
        ([1, 0, 0, 0], [(range(4), 1)], [2, 0, 3, 1]),
        ([1, 0, 1, 0], [(range(4), 2)], [2, 0, 3, 1]),
        # pattern 3: the relabeling permutes the modes within each spin half
        ([1, 0, 0, 0, 1, 0], [(range(3), 3), (range(3, 6), 4)], [1, 2, 0, 5, 3, 4]),
    ],
)
def test_merge_after_relabel_modes_preserves_state(occupation, rotations, permutation):
    """A merge that follows a RelabelModes places the fused gate on the relabeled modes.

    RelabelModes permutes the order of the bits in the register, so the position of a bit in the
    register no longer matches its index in the DAG. The oracle is the circuit relabeled by hand: the
    same gates with their occupation and unitary permuted into the new mode order, transpiled without
    any fusion. The permutations are asymmetric, since a symmetric one can hide a permutation that is
    applied twice.
    """
    num_modes = len(occupation)
    order = np.argsort(permutation)  # the old mode that ends up at each new mode
    circ = FermionicCircuit(num_modes)
    by_hand = FermionicCircuit(num_modes)
    circ.append(InitializeModes(occupation), circ.modes)
    by_hand.append(InitializeModes([occupation[i] for i in order]), by_hand.modes)
    for modes, seed in rotations:
        modes = list(modes)
        unitary = random_unitary(len(modes), seed=seed)
        circ.append(OrbitalRotation(unitary), [circ.modes[m] for m in modes])
        new_modes = [permutation[m] for m in modes]
        sort = np.argsort(new_modes)
        by_hand.append(
            OrbitalRotation(unitary[np.ix_(sort, sort)]),
            [by_hand.modes[new_modes[k]] for k in sort],
        )

    passes = [RelabelModes(permutation=permutation), MergeSlaterDeterminantPreparation()]
    relabeled = RelabelModes(permutation=permutation).run(FermionicCircuitToDAG().run(circ))
    assert all(
        name == "PrepareSlaterDeterminant"
        for name, _ in _nodes(MergeSlaterDeterminantPreparation().run(relabeled))
    )
    _assert_equal_up_to_global_phase(
        _reference_pass_manager().run(by_hand),
        reference_pass_manager(passes, optimization_level=0).run(circ),
    )


def test_merge_ucj_workflow():
    """The InitializeModes.from_hartree_fock + decomposed UCJ workflow fuses (pattern 3).

    A user places an :class:`.InitializeModes` at the front and appends a :class:`.UCJ`. After
    ``decompose()`` the ansatz expands to per-spin rotations and evolutions; the leading init and
    the ansatz's first two per-spin rotations directly follow one another and must fuse into two
    :class:`.PrepareSlaterDeterminant` gates. The later rotations follow an :class:`.Evolution`, not
    the init, and are correctly left untouched.
    """
    ffsim = pytest.importorskip("ffsim")

    norb, nelec, n_reps = 2, (1, 1), 1
    diag_coulomb_mats = np.zeros((n_reps, 2, norb, norb))
    orbital_rotations = np.stack([random_unitary(norb, seed=5) for _ in range(n_reps)])
    ucj = UCJ(ffsim.UCJOpSpinBalanced(diag_coulomb_mats, orbital_rotations))

    circ = FermionicCircuit(2 * norb)
    circ.append(InitializeModes.from_hartree_fock(norb, nelec), circ.modes)
    circ.append(ucj, circ.modes)

    merged = _merge(circ.decompose())

    # the two leading per-spin rotations fused; the post-Evolution rotations remain
    assert merged[:2] == [
        ("PrepareSlaterDeterminant", [0, 1]),
        ("PrepareSlaterDeterminant", [2, 3]),
    ]
    assert ("Evolution", [0, 1, 2, 3]) in merged
    assert merged.count(("OrbitalRotation", [0, 1])) == 1
    assert merged.count(("OrbitalRotation", [2, 3])) == 1
