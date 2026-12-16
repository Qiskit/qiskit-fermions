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

"""A product formula must lower a factor that acts on no mode, as the global phase it is.

Such a factor used to become an :class:`.Evolution` gate on zero modes, which the fermion-to-qubit
stage could not place on any qubit.
"""

from __future__ import annotations

import pytest
from qiskit.passmanager import MultiStagePassManager
from qiskit.quantum_info import Operator
from qiskit_fermions.circuit import FermionicCircuit
from qiskit_fermions.circuit.library import Evolution
from qiskit_fermions.circuit.library.synthesis import FermionicLieTrotter, FermionicSuzukiTrotter
from qiskit_fermions.mappers.library import jordan_wigner
from qiskit_fermions.operators import FermionOperator
from qiskit_fermions.transpiler import (
    FermionicCircuitToDAG,
    FermionicPassManager,
    QuantumDAGToCircuit,
)
from qiskit_fermions.transpiler.passes import (
    F2FSynthesis,
    F2QSynthesis,
    MapperFnEvolutionSynthesis,
    TrivialF2QLayout,
)

TIME = 0.7
HOPPING = [(((True, 0), (False, 1)), 1.0), (((True, 1), (False, 0)), 1.0)]
NUMBERS = [(((True, 0), (False, 0)), 0.3), (((True, 1), (False, 1)), -0.2)]


def _lower(operator: FermionOperator, synthesis=None) -> Operator:
    """Lowers one evolution, in fermionic space with ``synthesis`` if given, else as a whole gate."""
    circuit = FermionicCircuit(2)
    circuit.append(Evolution(2, operator, time=TIME), circuit.modes)
    f2q = F2QSynthesis()
    # Jordan-Wigner encodes each mode in one qubit, so its argument is the same before and after
    # the mapper was given the number of modes rather than of qubits
    f2q.methods["Evolution"] = MapperFnEvolutionSynthesis(jordan_wigner)
    # the stages run in the order of their keywords
    stages = {"input": FermionicCircuitToDAG()}
    if synthesis is not None:
        stages["optimization"] = FermionicPassManager(F2FSynthesis({"Evolution": synthesis}))
    stages |= {
        "layout": TrivialF2QLayout(),
        "synthesis": f2q,
        "output": QuantumDAGToCircuit(),
    }
    return Operator(MultiStagePassManager(**stages).run(circuit))


# Each case's factors commute, so a product formula is exact and must match the whole gate,
# global phase included.
CASES = {
    "constant group": FermionOperator.from_terms_with_groups(
        [(a, c, 0) for a, c in HOPPING] + [((), 0.5, 1)]
    ),
    "constant term, ungrouped": FermionOperator.from_terms([*NUMBERS, ((), 0.5)]),
    "only a constant": FermionOperator.from_terms([((), -1.25)]),
}


@pytest.mark.parametrize("operator", CASES.values(), ids=CASES.keys())
@pytest.mark.parametrize(
    "synthesis",
    [FermionicLieTrotter(), FermionicSuzukiTrotter(order=2, reps=2)],
    ids=["lie", "suzuki2x2"],
)
def test_a_constant_factor_lowers_to_its_global_phase(operator, synthesis):
    assert _lower(operator, synthesis) == _lower(operator)


def test_an_empty_group_lowers_to_nothing():
    """A gap in the group indices is unsupported, but must not crash the lowering."""
    operator = FermionOperator.from_terms([*HOPPING, ((), 0.5)])
    operator.groups = [0, 0, 2]
    assert _lower(operator, FermionicLieTrotter()) == _lower(operator)
