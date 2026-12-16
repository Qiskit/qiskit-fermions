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

"""A factor of a product formula that acts on no mode is a global phase, never a gate."""

from __future__ import annotations

import numpy as np
import pytest
from qiskit.circuit import Parameter
from qiskit_fermions.circuit.library import Evolution
from qiskit_fermions.circuit.library.synthesis import FermionicSuzukiTrotter
from qiskit_fermions.operators import FermionOperator, MajoranaOperator

HOPPING = [(((True, 0), (False, 1)), 1.0), (((True, 1), (False, 0)), 1.0)]
TIME = 0.8


def _definition(hamil, synthesis=None, time=TIME):
    synthesis = FermionicSuzukiTrotter() if synthesis is None else synthesis
    return Evolution(2, hamil, time=time, synthesis=synthesis).definition


@pytest.mark.parametrize(
    "hamil",
    [
        FermionOperator.from_terms_with_groups([(a, c, 0) for a, c in HOPPING] + [((), 0.5, 1)]),
        FermionOperator.from_terms([*HOPPING, ((), 0.5)]),
        MajoranaOperator.from_terms([((), 0.5)]),
    ],
    ids=["grouped", "ungrouped", "majorana"],
)
@pytest.mark.parametrize(("order", "reps"), [(1, 1), (2, 1), (4, 3)])
def test_a_constant_term_becomes_the_global_phase(hamil, order, reps):
    definition = _definition(hamil, FermionicSuzukiTrotter(order=order, reps=reps))
    assert all(instruction.operation.num_qubits > 0 for instruction in definition.data)
    assert float(definition.global_phase) == pytest.approx((-0.5 * TIME) % (2 * np.pi))


def test_several_constant_terms_in_one_group_are_summed():
    definition = _definition(FermionOperator.from_terms_with_groups([((), 0.25, 0), ((), 0.5, 0)]))
    assert not definition.data
    assert float(definition.global_phase) == pytest.approx((-0.75 * TIME) % (2 * np.pi))


def test_an_empty_group_emits_nothing():
    """A gap in the group indices is unsupported, but must not produce a zero-mode gate."""
    hamil = FermionOperator.from_terms_with_groups([(a, c, 0) for a, c in HOPPING])
    hamil.groups = [1, 1]  # group 0 is empty
    definition = _definition(hamil)
    assert len(definition.data) == 1
    assert float(definition.global_phase) == 0.0


def test_a_parametrized_time_gives_a_parametrized_phase():
    time = Parameter("t")
    definition = _definition(FermionOperator.from_terms([((), 0.5)]), time=time)
    bound = definition.assign_parameters({time: TIME})
    assert float(bound.global_phase) == pytest.approx((-0.5 * TIME) % (2 * np.pi))


def test_a_complex_constant_is_rejected():
    hamil = FermionOperator.from_terms([((), 0.5j)])
    with pytest.raises(ValueError, match="not unitary"):
        FermionicSuzukiTrotter().synthesize(Evolution(2, hamil, time=TIME))
