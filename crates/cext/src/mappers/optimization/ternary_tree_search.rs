// This code is a Qiskit project.
//
// (C) Copyright IBM 2026.
//
// This code is licensed under the Apache License, Version 2.0. You may
// obtain a copy of this license in the LICENSE.txt file in the root directory
// of this source tree or at https://www.apache.org/licenses/LICENSE-2.0.
//
// Any modifications or derivative works of this code must retain this
// copyright notice, and modified files need to carry a notice indicating
// that they have been altered from the originals.

use crate::exit_codes::ExitCode;
use crate::operators::leak_edges;
use crate::pointers::{check_ptr, const_ptr_as_ref, try_slice_from_ptr};

use qiskit_fermions_core::mappers::optimization::ternary_tree_search::{bonsai_tree, hatt_tree};
use qiskit_fermions_core::mappers::ternary_tree::TernaryTree;
use qiskit_fermions_core::operators::majorana_operator::MajoranaOperator;

/// @ingroup qf_ternary_tree
///
/// @brief Grows a ternary tree from a hardware coupling graph, following the Bonsai algorithm.
///
/// @param num_nodes The number of qubits, which is also the number of fermionic modes.
/// @param num_edges The number of edges of the coupling graph.
/// @param sources A pointer to an array of ``num_edges`` node indices: one endpoint of each edge.
/// @param targets A pointer to an array of ``num_edges`` node indices: the other endpoint of each
///        edge, so that edge ``i`` joins ``sources[i]`` and ``targets[i]``. Duplicates, reversed
///        pairs and self-loops are ignored, so a directed edge list may be passed as-is.
/// @param root The node to root the tree at, or any negative value to let the algorithm pick the
///        node of least eccentricity, which tends to minimize the tree's depth.
/// @param heterogeneous Which of the two labelings of the Bonsai publication assigns the links that
///        are not on the all-``Z`` path from the root to the deepest node: ``false`` for homogeneous
///        localization (``X``, ``Y``, ``Z``), ``true`` for heterogeneous localization (``Z``, ``X``,
///        ``Y``).
/// @param out A pointer to where the created tree will be written on success. Free it with
///        :c:func:`qf_ternary_tree_free`.
/// @param virtual_edges_out A pointer to where the virtual edges will be written on success, as a
///        flat array of ``2 * num_virtual_edges`` node indices: edge ``i`` joins entries ``2 i`` and
///        ``2 i + 1``, the lower index first, in the order the edges were attached. Free it with
///        ``qf_edges_free``.
/// @param num_virtual_edges_out A pointer to where the number of virtual edges will be written.
///
/// @return An exit code. This is ``>0`` if an error occurred, in which case no output is written.
///         In particular, a ``QfExitCode_ValueError`` is returned if the graph is empty, not
///         connected or larger than a ternary tree can hold, or if an edge or the requested root is
///         out of range. A null or misaligned pointer is reported as
///         ``QfExitCode_NullPointerError`` or ``QfExitCode_AlignmentError``.
///
/// @rst
///
/// A balanced tree minimizes Pauli weight but knows nothing about the device it will run on, so its
/// operators are spread over qubits that may be far apart. Bonsai instead grows a spanning tree of
/// the coupling graph, so every tree edge is a connection the hardware provides, except the virtual
/// edges it reports. Each virtual edge costs SWAP gates to realize, and they are the algorithm's only
/// cost that is invisible in :c:func:`qf_ternary_tree_max_weight`, so compare two trees on both. Once
/// the tree is grown, every link from the root to the deepest node is labeled ``Z``, and the
/// remaining links follow the chosen localization strategy.
///
/// Example
/// -------
///
/// .. code-block:: c
///
///     // A path graph on 7 nodes: edge i joins sources[i] and targets[i].
///     uint32_t sources[6] = {0, 1, 2, 3, 4, 5};
///     uint32_t targets[6] = {1, 2, 3, 4, 5, 6};
///
///     QfTernaryTree *tree;
///     uint32_t *virtual_edges = NULL;
///     uint64_t num_virtual_edges = 0;
///     QfExitCode exit = qf_ternary_tree_bonsai(7, 6, sources, targets, -1, false, &tree,
///                                              &virtual_edges, &num_virtual_edges);
///     assert(exit == QfExitCode_Success);
///
///     // The algorithm roots a path at its center, so the tree is shallower than the chain.
///     assert(qf_ternary_tree_max_weight(tree) == 4);
///     assert(num_virtual_edges == 0);
///
///     qf_edges_free(virtual_edges, num_virtual_edges);
///     qf_ternary_tree_free(tree);
///
/// @endrst
///
/// # Safety
///
/// `sources` and `targets` must each point to at least `num_edges` `uint32_t` values (either may be
/// null when `num_edges` is zero), and the three output pointers must be non-null and aligned. A
/// null or misaligned pointer is otherwise reported rather than dereferenced.
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn qf_ternary_tree_bonsai(
    num_nodes: u32,
    num_edges: u64,
    sources: *const u32,
    targets: *const u32,
    root: i32,
    heterogeneous: bool,
    out: *mut *mut TernaryTree,
    virtual_edges_out: *mut *mut u32,
    num_virtual_edges_out: *mut u64,
) -> ExitCode {
    if let Err(err) = check_ptr(out)
        .and_then(|()| check_ptr(virtual_edges_out))
        .and_then(|()| check_ptr(num_virtual_edges_out))
    {
        return err.into();
    }
    // A count that does not fit a `usize` cannot describe arrays in this address space, so it is
    // rejected rather than truncated, which would silently read fewer edges.
    let Ok(num_edges) = usize::try_from(num_edges) else {
        return ExitCode::ValueError;
    };
    // SAFETY: Per documentation, `sources` and `targets` each point to `num_edges` values.
    let endpoints = unsafe {
        try_slice_from_ptr(sources, num_edges)
            .and_then(|sources| Ok((sources, try_slice_from_ptr(targets, num_edges)?)))
    };
    let (sources, targets) = match endpoints {
        Ok(endpoints) => endpoints,
        Err(err) => return err.into(),
    };
    let edge_list: Vec<(u32, u32)> = sources
        .iter()
        .copied()
        .zip(targets.iter().copied())
        .collect();

    // Every valid node index fits in a non-negative `i32`, since `MAX_NODES` is `i32::MAX`.
    let root = u32::try_from(root).ok();

    match bonsai_tree(num_nodes, &edge_list, root, heterogeneous) {
        Ok((tree, virtual_edges)) => {
            let virtual_edges = virtual_edges.into_iter().map(|(a, b)| [a, b]).collect();
            // SAFETY: All three output pointers were checked above to be non-null and aligned.
            unsafe {
                out.write(Box::into_raw(Box::new(tree)));
                leak_edges(virtual_edges, virtual_edges_out, num_virtual_edges_out);
            }
            ExitCode::Success
        }
        Err(_) => ExitCode::ValueError,
    }
}

/// @ingroup qf_ternary_tree
///
/// @brief Grows a ternary tree adapted to a Hamiltonian, following the HATT algorithm.
///
/// @param hamiltonian A pointer to the Majorana operator to adapt to.
/// @param num_modes The number of fermionic modes, which is also the number of qubits.
/// @param weighted Whether to weight each term by the magnitude of its coefficient when scoring a
///        candidate merge. ``false`` counts terms and ignores their coefficients, as in the HATT
///        publication.
/// @param out A pointer to where the created tree will be written on success. It is left untouched if
///        the search fails.
///
/// @return An exit code. This is ``>0`` if an error occurred. In particular, a
///         ``QfExitCode_ValueError`` is returned if ``num_modes`` is zero or larger than a ternary
///         tree can hold, if ``hamiltonian`` acts on a mode the requested encoding does not cover,
///         or if a coefficient is infinite or NaN. A null or misaligned pointer is reported as
///         ``QfExitCode_NullPointerError`` or ``QfExitCode_AlignmentError``.
///
/// @rst
///
/// Where :c:func:`qf_ternary_tree_bonsai` uses the device's connectivity and ignores the operator,
/// this does the opposite: it is topology-blind and shapes the tree around which Majorana operators
/// appear together in the Hamiltonian being mapped.
///
/// The tree is grown bottom-up. Each step picks the ``X`` and ``Z`` children of a new node to minimize
/// the Hamiltonian's Pauli weight on its qubit, and gives the ``Y`` link the subtree holding the
/// partner of the Majorana operator on the ``X`` side. That is the vacuum-preserving variant of the
/// algorithm, and it matches how :c:func:`qf_ternary_tree_encoding_new` pairs legs into Majorana
/// operators. Node ``j`` of the returned tree hosts mode ``j``.
///
/// Summed over all steps, the cost is the total Pauli weight of the terms of ``hamiltonian`` as given,
/// each term's image counted on its own: nothing is normal-ordered, merged or dropped first. If
/// ``hamiltonian`` is normal-ordered and simplified beforehand, its distinct terms map to distinct
/// Pauli strings, and the cost equals the total Pauli weight of the mapped operator after the same
/// simplification.
///
/// Ties between equal-cost candidates, which the reference leaves open, go to the lowest subtree
/// indices, legs first in Majorana order. So the result is deterministic, and relabeling the modes of
/// ``hamiltonian`` changes which candidate wins a tie.
///
/// .. code-block:: c
///
///     // gamma_0 gamma_3, one term of a hopping between modes 0 and 1.
///     uint32_t modes[2] = {0, 3};
///     QkComplex64 coeff = {0.0, 1.0};
///     QfMajoranaOperator *ham = qf_maj_op_zero();
///     qf_maj_op_add_term(ham, 2, modes, &coeff);
///
///     QfTernaryTree *tree;
///     QfExitCode code = qf_ternary_tree_hatt(ham, 2, false, &tree);
///     assert(code == QfExitCode_Success);
///
///     qf_ternary_tree_free(tree);
///     qf_maj_op_free(ham);
///
/// The tree that comes back is a valid encoding like any other, so it is passed to
/// :c:func:`qf_ternary_tree_encoding_new` and then to the mappers exactly as a
/// :c:func:`qf_ternary_tree_breadth_first` tree would be.
///
/// .. warning::
///
///     This is a greedy heuristic, and Pauli weight is not the circuit cost, so it does not always
///     win: the reference itself reports cases where Jordan-Wigner gives fewer CNOT gates or a
///     shallower circuit. Measure on your own Hamiltonian rather than assuming an improvement.
///
/// @endrst
///
/// # Safety
///
/// `hamiltonian` must be a valid pointer to a `QfMajoranaOperator`, and `out` must be non-null and
/// aligned. A null or misaligned pointer is reported rather than dereferenced.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn qf_ternary_tree_hatt(
    hamiltonian: *const MajoranaOperator,
    num_modes: u32,
    weighted: bool,
    out: *mut *mut TernaryTree,
) -> ExitCode {
    // Checked rather than left to `const_ptr_as_ref`, whose panic on a null pointer cannot unwind
    // out of an `extern "C"` function and would abort the caller instead.
    if let Err(err) = check_ptr(hamiltonian).and_then(|()| check_ptr(out)) {
        return err.into();
    }
    // SAFETY: Checked above to be non-null and aligned.
    let hamiltonian = unsafe { const_ptr_as_ref(hamiltonian) };

    match hatt_tree(hamiltonian, num_modes, weighted) {
        Ok(tree) => {
            // SAFETY: Checked above to be non-null and aligned.
            unsafe { out.write(Box::into_raw(Box::new(tree))) };
            ExitCode::Success
        }
        Err(_) => ExitCode::ValueError,
    }
}
