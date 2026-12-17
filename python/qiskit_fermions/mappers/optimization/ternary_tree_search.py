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

"""Searching for a good ternary-tree encoding."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

from qiskit.transpiler import CouplingMap

from qiskit_fermions._lib.mappers.mappers_optimization.ternary_tree_search import (
    bonsai_tree as _bonsai_tree,
)
from qiskit_fermions._lib.mappers.mappers_optimization.ternary_tree_search import (
    hatt_tree as _hatt_tree,
)
from qiskit_fermions.mappers.library import majorana_operator
from qiskit_fermions.operators import MajoranaOperator

if TYPE_CHECKING:
    from qiskit_fermions.mappers import TernaryTree
    from qiskit_fermions.protocols import SupportsMajoranaOperator

__all__ = ["bonsai_tree", "hatt_tree"]


def _normalize_coupling(
    coupling: CouplingMap | Sequence[Sequence[int]],
    num_nodes: int | None,
) -> tuple[int, list[tuple[int, int]]]:
    """Returns ``(num_nodes, edges)`` from either a coupling map or a bare edge list.

    A :class:`~qiskit.transpiler.CouplingMap` is *directed* and reports both directions of every
    connection, but the native routine deduplicates, so its list can be passed straight through.
    """
    if isinstance(coupling, CouplingMap):
        if num_nodes is None:
            num_nodes = coupling.size()
        return num_nodes, list(coupling.get_edges())

    # The native routine reads each edge as a tuple, so a list of lists or the rows of a NumPy array
    # are converted. The indices are passed on as given: it accepts any integer type, NumPy's
    # included, and rejects anything else rather than truncating it.
    edges = [(source, target) for source, target in coupling]
    if num_nodes is None:
        if not edges:
            raise ValueError(
                "num_nodes must be given when the coupling graph is an empty edge list, since the "
                "node count cannot be inferred from no edges"
            )
        num_nodes = max(max(edge) for edge in edges) + 1
    return num_nodes, edges


def bonsai_tree(
    coupling: CouplingMap | Sequence[Sequence[int]],
    *,
    num_nodes: int | None = None,
    root: int | None = None,
    heterogeneous: bool = False,
) -> tuple[TernaryTree, list[tuple[int, int]]]:
    """Grow a ternary tree from a hardware coupling graph, following the Bonsai algorithm.

    A balanced tree minimizes Pauli weight but knows nothing about the device it will run on, so its
    operators are spread across qubits that may be far apart. Bonsai [1]_ instead grows a spanning
    tree of the coupling graph, so every tree edge is a connection the hardware provides, except the
    virtual edges it reports.

    The tree is grown breadth-first from the root, and each node adopts up to three of its
    not-yet-spanned neighbors as children. When that growth stalls with nodes left over, the leftover
    node nearest to a node with a free link is attached to that node through a virtual edge, and the
    growth resumes from it. Once the tree is complete, every link on the path from the root to the
    deepest node is labeled ``Z``, which minimizes the average delocalization of the modes'
    occupations. The remaining links follow the chosen localization strategy.

    Args:
        coupling: the device connectivity, as a :class:`~qiskit.transpiler.CouplingMap` or an
            undirected edge list of index pairs, such as a list of tuples or a NumPy array of shape
            ``(num_edges, 2)``. Duplicates, reversed pairs, and self-loops are ignored, so the
            directed edges of a coupling map are deduplicated for you.
        num_nodes: the number of qubits, which is also the number of fermionic modes. Inferred from a
            coupling map's size, or from the largest index in an edge list. Give it explicitly when
            the graph has isolated high-numbered qubits, since those cannot be inferred from the
            edges. Note, though, that an isolated qubit makes the graph disconnected, which the
            algorithm rejects.
        root: the node to root the tree at. Defaults to the node of least eccentricity, which
            tends to minimize the tree's depth. Rooting at one end of a longest path instead
            delocalizes the modes less, and on a chain it gives Jordan-Wigner.
        heterogeneous: which of the two labelings of reference 1 assigns the links that are not on
            the all-``Z`` path. The default, ``False``, is homogeneous localization (``X``, ``Y``,
            ``Z``); ``True`` is heterogeneous localization (``Z``, ``X``, ``Y``), which fully
            localizes more modes at the cost of strongly delocalizing a few. This changes which
            Pauli strings the encoding produces, but not the tree's shape.

    Returns:
        The tree, and the list of **virtual edges** it had to use, in the order they were attached
        and each with its lower endpoint first: tree edges that are *not* edges of the coupling
        graph. Each of those costs SWAP gates to realize, and they are the algorithm's only cost
        that is invisible in :attr:`.TernaryTree.max_weight`, so compare two trees on both. An empty
        list means the tree spans the graph exactly.

    Raises:
        ValueError: if the graph is empty, or has more nodes than a ternary tree can hold.
        ValueError: if the graph is not connected.
        ValueError: if an edge is not a pair of indices.
        ValueError: if an edge or the root is out of range.
        ValueError: if ``num_nodes`` is omitted for an empty edge list.
        TypeError: if an index is not an integer.
        OverflowError: if an index is negative or does not fit in 32 bits.

    Note:
        Reference 1 leaves several choices open and makes some of them at random, which would make
        the output irreproducible. This implementation pins each of them:

        - the root among nodes of equal eccentricity: the lowest index;
        - the neighbors a node adopts when more than three are available: the lowest indices. On
          heavy-hex graphs no node has more than three neighbors, so this never arises there;
        - the node attached through a virtual edge, and its host: the pair at the shortest
          distance, ties by the lowest indices;
        - the deepest node among equally deep ones: the lowest index;
        - the order in which a node's links are labeled: its children in the order they were
          attached.

        Growth also resumes breadth-first from a node attached through a virtual edge, so that its
        own real edges are used before another virtual one. Reference 1 instead attaches the
        leftover nodes one at a time without resuming the growth.

    .. doctest::

        >>> from qiskit.transpiler import CouplingMap
        >>> from qiskit_fermions.mappers.optimization import bonsai_tree
        >>>
        >>> coupling = CouplingMap.from_heavy_hex(3)
        >>> tree, virtual = bonsai_tree(coupling)
        >>> tree.num_nodes, tree.root, virtual
        (19, 4, [])

    Every edge of that tree is a real connection, and its Pauli weight is far below the 19 a
    Jordan-Wigner chain would need on the same device:

    .. doctest::

        >>> from qiskit_fermions.mappers import TernaryTree
        >>> tree.max_weight, TernaryTree.chain(19, "Z").max_weight
        (6, 19)

    A star needs virtual edges, since its center can adopt only three of its five leaves:

    .. doctest::

        >>> star, star_virtual = bonsai_tree([(0, leaf) for leaf in range(1, 6)])
        >>> len(star_virtual)
        2

    .. [1] A. Miller, Z. Zimborás, S. Knecht, S. Maniscalco, and G. García-Pérez, Bonsai algorithm:
           grow your own fermion-to-qubit mappings, PRX Quantum 4, 030314 (2023),
           `arXiv:2212.09731 <https://arxiv.org/abs/2212.09731>`_.
    """
    resolved_nodes, edges = _normalize_coupling(coupling, num_nodes)
    return _bonsai_tree(resolved_nodes, edges, root=root, heterogeneous=heterogeneous)


def hatt_tree(
    hamiltonian: MajoranaOperator | SupportsMajoranaOperator,
    num_modes: int | None = None,
    *,
    weighted: bool = False,
) -> TernaryTree:
    """Grow a ternary tree adapted to a Hamiltonian, following the HATT algorithm.

    Where :func:`bonsai_tree` uses the device's connectivity and ignores the operator, this does the
    opposite: it is topology-blind and shapes the tree around the Hamiltonian's term structure.
    It works on the Majorana representation, so any other operator is first converted with
    :func:`.majorana_operator`.

    The tree is grown bottom-up, one node per step, following the HATT algorithm [1]_. Each step
    chooses the subtrees for a new node's ``X`` and ``Z`` links so that the Hamiltonian's Pauli
    weight on that node's qubit is as small as possible. The ``Y`` link is not chosen freely: it gets
    the subtree holding the partner of the Majorana operator that the ``X`` side contributes, so the
    two Majorana operators of a mode always meet on one qubit as ``X`` and ``Y``. This is the
    vacuum-preserving variant of the algorithm, and its bookkeeping matches how a
    :class:`.TernaryTreeEncoding` pairs legs into Majorana operators. Node ``j`` of the returned tree
    hosts mode ``j``.

    The search is greedy: it minimizes each step's cost in turn, not their sum. Summed over all
    steps, these costs are the total Pauli weight of the Hamiltonian's Majorana terms as given, each
    term's image counted on its own. Nothing is normal-ordered, merged, or dropped first, so terms
    that would cancel, and terms with negligible coefficients, all count. To target the Pauli weight
    of the simplified mapped operator instead, normal-order and simplify the Majorana form yourself
    before passing it in: its distinct terms then map to distinct Pauli strings, and the summed cost
    equals the total Pauli weight of the mapped operator after the same simplification.

    Args:
        hamiltonian: the operator to adapt to, either a :class:`.MajoranaOperator` or any operator
            implementing :class:`.SupportsMajoranaOperator`.
        num_modes: the number of fermionic modes, which is also the number of qubits. Inferred from
            the operator's support when omitted, which is what you want unless the encoding should
            cover modes the Hamiltonian does not act on.
        weighted: whether to weight each term by ``|coefficient|`` when scoring a candidate merge.
            The default, ``False``, counts terms and ignores their coefficients, as in the HATT
            publication.

    Returns:
        The tree.

    Raises:
        ValueError: if ``num_modes`` is not given and the operator acts on no mode, for example
            because it is empty or a constant.
        ValueError: if ``num_modes`` is zero, or more than a ternary tree can hold.
        ValueError: if the Hamiltonian acts outside ``num_modes``.
        ValueError: if a coefficient is infinite or NaN.
        OverflowError: if ``num_modes`` is negative or does not fit in 32 bits.

    .. doctest::

        >>> from qiskit_fermions.mappers.library import majorana_operator
        >>> from qiskit_fermions.mappers.optimization import hatt_tree
        >>> from qiskit_fermions.operators import FermionOperator
        >>>
        >>> hamiltonian = FermionOperator.from_dict(
        ...     {((True, 0), (False, 1)): 1.0, ((True, 1), (False, 0)): 1.0}
        ... )
        >>> # The conversion keeps all eight Majorana terms; four of them cancel.
        >>> majorana = majorana_operator(hamiltonian)
        >>> len(majorana), len(majorana.normal_ordered().simplify(1e-10))
        (8, 2)
        >>> tree = hatt_tree(majorana.normal_ordered().simplify(1e-10))
        >>> tree.num_nodes, tree.num_legs
        (2, 5)

    Note:
        This is a greedy heuristic, and Pauli weight is not the circuit cost, so it does not always
        beat Jordan-Wigner. Against Jordan-Wigner, reference 1 reports on average about 15% lower
        Pauli weight and 26% fewer CNOT gates on molecular Hamiltonians, but also cases where
        Jordan-Wigner gives fewer CNOT gates or a shallower circuit. Measure on your own Hamiltonian
        rather than assuming an improvement.

    Note:
        Reference 1 does not say how to break ties between equal-cost candidates. Ties go to the
        lowest subtree indices (legs first, in Majorana order, then nodes in the order they were
        created), so the result is deterministic. Because legs are numbered by mode, relabeling the
        modes of the Hamiltonian changes which candidate wins a tie.

    .. [1] Y. Liu, K. Yao, J. Hong, J. Froustey, E. Rrapaj, C. Iancu, G. Li, and Y. Shi, HATT:
           Hamiltonian Adaptive Ternary Tree for Optimizing Fermion-to-Qubit Mapping (2024),
           `arXiv:2409.02010 <https://arxiv.org/abs/2409.02010>`_.
    """
    # A `MajoranaOperator` does not implement the protocol itself, so it is passed through as is.
    if not isinstance(hamiltonian, MajoranaOperator):
        hamiltonian = majorana_operator(hamiltonian)

    if num_modes is None:
        num_modes = hamiltonian.min_num_modes()
        if num_modes == 0:
            raise ValueError(
                "num_modes must be given when the Hamiltonian acts on no mode (for example, when it "
                "is empty or a constant), since the mode count cannot be inferred"
            )

    return _hatt_tree(hamiltonian, num_modes, weighted=weighted)
