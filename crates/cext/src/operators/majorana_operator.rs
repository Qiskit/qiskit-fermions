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
use crate::pointers::{const_ptr_as_ref, mut_ptr_as_ref, slice_from_ptr};
use std::collections::HashSet;

use num_complex::Complex64;
use qiskit_fermions_core::operators::majorana_operator::MajoranaOperator;
use qiskit_fermions_core::operators::{CoherenceError, OperatorMacro, OperatorTrait};

/// @ingroup qf_maj_op
///
/// @brief Constructs a new operator.
///
/// @param num_terms The number of terms in the operator.
/// @param num_modes The number of modes summed over all terms.
/// @param coeffs A pointer to an array of term coefficients. The length of this array should be
///     ``num_terms``.
/// @param modes A pointer to an array of modes over all terms. The length of this array should
///     be ``num_modes``.
/// @param boundaries A pointer to an array of the boundaries between terms. The length of this
///     array should be ``num_terms + 1``.
///
/// @rst
///
/// Any of the pointer arguments can be ``NULL`` if and only if their corresponding length is zero.
///
/// Example
/// -------
///
/// .. code-block:: c
///     :linenos:
///
///     uint64_t num_terms = 3;
///     uint64_t num_modes = 4;
///     uint32_t modes[4] = {0, 1, 2, 3};
///     QkComplex64 coeffs[3] = {{1.0, 0.0}, {-1.0, 0.0}, {0.0, -1.0}};
///     uint32_t boundaries[4] = {0, 0, 2, 4};
///     QfMajoranaOperator *op = qf_maj_op_new(num_terms, num_modes, coeffs,
///                                            modes, boundaries);
///
/// @endrst
#[unsafe(no_mangle)]
pub unsafe extern "C" fn qf_maj_op_new(
    num_terms: u64,
    num_modes: u64,
    coeffs: *const Complex64,
    modes: *const u32,
    boundaries: *const u32,
) -> *mut MajoranaOperator {
    let num_terms = num_terms as usize;
    let num_modes = num_modes as usize;

    let op = MajoranaOperator {
        coeffs: unsafe { slice_from_ptr(coeffs, num_terms).to_vec() },
        modes: unsafe { slice_from_ptr(modes, num_modes).to_vec() },
        boundaries: unsafe {
            slice_from_ptr(boundaries, num_terms + 1)
                .iter()
                .map(|b| *b as usize)
                .collect()
        },
        groups: None,
    };
    Box::into_raw(Box::new(op))
}

/// @ingroup qf_maj_op
///
/// @brief Frees an existing operator.
///
/// @param op A pointer to the Majorana operator to be freed.
///
/// @rst
///
/// Example
/// -------
///
/// .. code-block:: c
///     :linenos:
///
///     QfMajoranaOperator *op = qf_maj_op_one();
///     qf_maj_op_free(op);
///
/// @endrst
#[unsafe(no_mangle)]
pub unsafe extern "C" fn qf_maj_op_free(op: *mut MajoranaOperator) {
    if !op.is_null() {
        if !op.is_aligned() {
            panic!("Attempted to free a non-aligned pointer.")
        }
        // SAFETY: We have verified the pointer is non-null and aligned, so it should be
        // readable by Box.
        unsafe {
            let _ = Box::from_raw(op);
        }
    }
}

/// @ingroup qf_maj_op
///
/// @brief Provides read-only access to the operator's coefficients.
///
/// @param op A pointer to the majorana operator whose coefficients to access.
/// @param coeffs_out A pointer to the array of complex values into which to write the coefficients.
/// @param coeffs_len A pointer to the integer into which to write the length of the output array.
///
/// @rst
///
/// .. note::
///    This function returns a **copy** of the internal data.
///
/// .. seealso::
///    The explanation of the internal data structure, :ref:`here <qf_maj_op-implementation>`.
///
/// Example
/// -------
///
/// .. code-block:: c
///     :linenos:
///
///     uint64_t num_terms = 2;
///     uint64_t num_modes = 0;
///     QkComplex64 coeffs[2] = {{1.0, 0.0}, {0.0, -1.0}};
///     uint32_t boundaries[3] = {0, 0, 0};
///     QfMajoranaOperator *op =
///         qf_maj_op_new(num_terms, num_modes, coeffs, NULL, boundaries);
///
///     QkComplex64 *coeffs_out;
///     uint64_t *coeffs_len;
///
///     qf_maj_op_get_coeffs(op, &coeffs_out, &coeffs_len);
///
///     assert(coeffs_len == 2);
///
/// @endrst
#[unsafe(no_mangle)]
pub unsafe extern "C" fn qf_maj_op_get_coeffs(
    op: *const MajoranaOperator,
    coeffs_out: *mut *mut Complex64,
    coeffs_len: *mut u64,
) {
    let op = unsafe { const_ptr_as_ref(op) };
    unsafe { coeffs_out.write(op.coeffs.as_ptr().cast_mut()) };
    unsafe { coeffs_len.write(op.coeffs.len().try_into().unwrap()) };
}

/// @ingroup qf_maj_op
///
/// @brief Provides read-only access to the operator's acted-upon mode indices.
///
/// @param op A pointer to the majorana operator whose modes to access.
/// @param modes_out A pointer to the array of boolean values into which to write the modes.
/// @param modes_len A pointer to the integer into which to write the length of the output array.
///
/// @rst
///
/// .. note::
///    This function returns a **copy** of the internal data.
///
/// .. seealso::
///    The explanation of the internal data structure, :ref:`here <qf_maj_op-implementation>`.
///
/// Example
/// -------
///
/// .. code-block:: c
///     :linenos:
///
///     uint64_t num_terms = 2;
///     bool actions[2] = {true, false};
///     uint32_t modes[2] = {0, 1};
///     QkComplex64 coeffs[2] = {{1.0, 0.0}, {0.0, -1.0}};
///     uint32_t boundaries[3] = {0, 0, 2};
///     QfMajoranaOperator *op =
///         qf_maj_op_new(num_terms, num_actions, coeffs, modes, boundaries);
///
///     QkComplex64 *modes_out;
///     uint64_t *modes_len;
///
///     qf_maj_op_get_modes(op, &modes_out, &modes_len);
///
///     assert(modes_len == 2);
///
/// @endrst
#[unsafe(no_mangle)]
pub unsafe extern "C" fn qf_maj_op_get_modes(
    op: *const MajoranaOperator,
    modes_out: *mut *mut u32,
    modes_len: *mut u64,
) {
    let op = unsafe { const_ptr_as_ref(op) };
    unsafe { modes_out.write(op.modes.as_ptr().cast_mut()) };
    unsafe { modes_len.write(op.modes.len().try_into().unwrap()) };
}

/// @ingroup qf_maj_op
///
/// @brief Provides read-only access to the indices indicating the boundaries between operator terms.
///
/// @param op A pointer to the majorana operator whose boundaries to access.
/// @param boundaries_out A pointer to the array of boolean values into which to write the boundaries.
/// @param boundaries_len A pointer to the integer into which to write the length of the output array.
///
/// @rst
///
/// .. note::
///    This function returns a **copy** of the internal data.
///
/// .. seealso::
///    The explanation of the internal data structure, :ref:`here <qf_maj_op-implementation>`.
///
/// Example
/// -------
///
/// .. code-block:: c
///     :linenos:
///
///     uint64_t num_terms = 2;
///     uint64_t num_modes = 2;
///     uint32_t modes[2] = {0, 1};
///     QkComplex64 coeffs[2] = {{1.0, 0.0}, {0.0, -1.0}};
///     uint32_t boundaries[3] = {0, 0, 2};
///     QfMajoranaOperator *op =
///         qf_maj_op_new(num_terms, num_modes, coeffs, modes, boundaries);
///
///     QkComplex64 *boundaries_out;
///     uint64_t *boundaries_len;
///
///     qf_maj_op_get_boundaries(op, &boundaries_out, &boundaries_len);
///
///     assert(boundaries_len == 3);
///
/// @endrst
#[unsafe(no_mangle)]
pub unsafe extern "C" fn qf_maj_op_get_boundaries(
    op: *const MajoranaOperator,
    boundaries_out: *mut *mut usize,
    boundaries_len: *mut u64,
) {
    let op = unsafe { const_ptr_as_ref(op) };
    unsafe { boundaries_out.write(op.boundaries.as_ptr().cast_mut()) };
    unsafe { boundaries_len.write(op.boundaries.len().try_into().unwrap()) };
}

/// @ingroup qf_maj_op
///
/// @brief Gets the size of the support of an operator, counted in fermionic modes.
///
/// @param op A pointer to the Majorana operator whose support size to get.
///
/// @return The number of distinct fermionic modes acted upon by the operator.
///
/// @rst
///
/// Use this to size the output buffer of :c:func:`qf_maj_op_get_support`, which does not report a
/// length of its own.
///
/// Example
/// -------
///
/// .. code-block:: c
///     :linenos:
///
///     uint32_t modes[3] = {0, 3, 2};
///     QkComplex64 coeffs[2] = {{1.0, 0.0}, {1.0, 0.0}};
///     uint32_t boundaries[3] = {0, 2, 3};
///     QfMajoranaOperator *op = qf_maj_op_new(2, 3, coeffs, modes, boundaries);
///
///     uint32_t num_support = qf_maj_op_num_support(op);
///
///     assert(num_support == 2);
///
/// @endrst
#[unsafe(no_mangle)]
pub unsafe extern "C" fn qf_maj_op_num_support(op: *const MajoranaOperator) -> u32 {
    // SAFETY: Per documentation, the pointer is non-null and aligned.
    let op = unsafe { const_ptr_as_ref(op) };

    op.get_support()
        .len()
        .try_into()
        .expect("the number of distinct modes cannot exceed u32::MAX")
}

/// @ingroup qf_maj_op
///
/// @brief Gets the support of an operator, i.e. the fermionic modes acted upon by the operator.
///
/// @param op A pointer to the Majorana operator whose support to get.
/// @param support_out A pointer to the integer array into which to write the support. It must be
///     sized to at least :c:func:`qf_maj_op_num_support` elements.
///
/// @rst
///
/// The modes are written in **ascending** order, and every mode appears exactly once no matter
/// how many terms act upon it.
///
/// .. note::
///    Unlike the other getters, this does not hand out a pointer into the operator: the support is
///    computed on demand rather than stored, so the caller provides the output buffer. Query its
///    required length with :c:func:`qf_maj_op_num_support` first.
///
/// .. note::
///    These are *fermionic* modes, not Majorana indices: Majorana index ``m`` belongs to fermionic
///    mode ``m / 2``. Use :c:func:`qf_maj_op_get_majorana_support` for the Majorana indices
///    themselves.
///
/// Example
/// -------
///
/// .. code-block:: c
///     :linenos:
///
///     uint32_t modes[3] = {0, 3, 2};
///     QkComplex64 coeffs[2] = {{1.0, 0.0}, {1.0, 0.0}};
///     uint32_t boundaries[3] = {0, 2, 3};
///     QfMajoranaOperator *op = qf_maj_op_new(2, 3, coeffs, modes, boundaries);
///
///     uint32_t num_support = qf_maj_op_num_support(op);
///     uint32_t *support_out = malloc(num_support * sizeof(uint32_t));
///
///     qf_maj_op_get_support(op, support_out);
///
///     assert(support_out[0] == 0);
///     assert(support_out[1] == 1);
///
///     free(support_out);
///
/// @endrst
#[unsafe(no_mangle)]
pub unsafe extern "C" fn qf_maj_op_get_support(op: *const MajoranaOperator, support_out: *mut u32) {
    // SAFETY: Per documentation, the pointer is non-null and aligned.
    let op = unsafe { const_ptr_as_ref(op) };

    // SAFETY: Per documentation, `support_out` is sized to hold the whole support.
    unsafe { write_sorted(op.get_support(), support_out) };
}

/// @ingroup qf_maj_op
///
/// @brief Gets the size of the Majorana support of an operator.
///
/// @param op A pointer to the Majorana operator whose Majorana support size to get.
///
/// @return The number of distinct Majorana indices acted upon by the operator.
///
/// @rst
///
/// Use this to size the output buffer of :c:func:`qf_maj_op_get_majorana_support`, which does not
/// report a length of its own.
///
/// Example
/// -------
///
/// .. code-block:: c
///     :linenos:
///
///     uint32_t modes[3] = {0, 3, 2};
///     QkComplex64 coeffs[2] = {{1.0, 0.0}, {1.0, 0.0}};
///     uint32_t boundaries[3] = {0, 2, 3};
///     QfMajoranaOperator *op = qf_maj_op_new(2, 3, coeffs, modes, boundaries);
///
///     uint32_t num_support = qf_maj_op_num_majorana_support(op);
///
///     assert(num_support == 3);
///
/// @endrst
#[unsafe(no_mangle)]
pub unsafe extern "C" fn qf_maj_op_num_majorana_support(op: *const MajoranaOperator) -> u32 {
    // SAFETY: Per documentation, the pointer is non-null and aligned.
    let op = unsafe { const_ptr_as_ref(op) };

    op.get_majorana_support()
        .len()
        .try_into()
        .expect("the number of distinct Majorana indices cannot exceed u32::MAX")
}

/// @ingroup qf_maj_op
///
/// @brief Gets the Majorana support of an operator, i.e. the Majorana indices acted upon by it.
///
/// @param op A pointer to the Majorana operator whose Majorana support to get.
/// @param support_out A pointer to the integer array into which to write the support. It must be
///     sized to at least :c:func:`qf_maj_op_num_majorana_support` elements.
///
/// @rst
///
/// The indices are written in **ascending** order, and every index appears exactly once no matter
/// how many terms act upon it. Unlike :c:func:`qf_maj_op_get_support`, these are the Majorana
/// indices themselves, not divided by two: an operator on fermionic mode ``j`` reports the indices
/// ``2 * j`` and/or ``2 * j + 1``.
///
/// .. note::
///    Unlike the other getters, this does not hand out a pointer into the operator: the support is
///    computed on demand rather than stored, so the caller provides the output buffer. Query its
///    required length with :c:func:`qf_maj_op_num_majorana_support` first.
///
/// Example
/// -------
///
/// .. code-block:: c
///     :linenos:
///
///     uint32_t modes[3] = {0, 3, 2};
///     QkComplex64 coeffs[2] = {{1.0, 0.0}, {1.0, 0.0}};
///     uint32_t boundaries[3] = {0, 2, 3};
///     QfMajoranaOperator *op = qf_maj_op_new(2, 3, coeffs, modes, boundaries);
///
///     uint32_t num_support = qf_maj_op_num_majorana_support(op);
///     uint32_t *support_out = malloc(num_support * sizeof(uint32_t));
///
///     qf_maj_op_get_majorana_support(op, support_out);
///
///     assert(support_out[0] == 0);
///     assert(support_out[1] == 2);
///     assert(support_out[2] == 3);
///
///     free(support_out);
///
/// @endrst
#[unsafe(no_mangle)]
pub unsafe extern "C" fn qf_maj_op_get_majorana_support(
    op: *const MajoranaOperator,
    support_out: *mut u32,
) {
    // SAFETY: Per documentation, the pointer is non-null and aligned.
    let op = unsafe { const_ptr_as_ref(op) };

    // SAFETY: Per documentation, `support_out` is sized to hold the whole support.
    unsafe { write_sorted(op.get_majorana_support(), support_out) };
}

/// Writes `indices` into `out` in ascending order.
///
/// The indices are gathered into a `HashSet`, whose iteration order is not reproducible. Sorting
/// makes the output deterministic, which is what lets a caller index into it meaningfully.
///
/// # Safety
///
/// `out` must be valid for writing `indices.len()` elements.
unsafe fn write_sorted(indices: HashSet<u32>, out: *mut u32) {
    let mut sorted: Vec<u32> = indices.into_iter().collect();
    sorted.sort_unstable();

    for (i, index) in sorted.iter().enumerate() {
        // SAFETY: Per the contract of this function, `out` holds `indices.len()` elements.
        unsafe { out.add(i).write(*index) };
    }
}

/// @ingroup qf_maj_op
///
/// @brief Gets the smallest number of fermionic modes that can host an operator.
///
/// @param op A pointer to the Majorana operator whose minimum number of modes to get.
///
/// @return One more than the largest fermionic mode acted upon by the operator, or 0 if it acts on
///     no mode.
///
/// @rst
///
/// Majorana index ``m`` belongs to fermionic mode ``m / 2``, so this is ``max_index / 2 + 1`` and
/// counts fermionic modes (which is what determines, for example, the number of qubits a mapping
/// requires), not Majorana indices.
///
/// Example
/// -------
///
/// .. code-block:: c
///     :linenos:
///
///     uint32_t modes[3] = {2, 0, 2};
///     QkComplex64 coeffs[2] = {{1.0, 0.0}, {1.0, 0.0}};
///     uint32_t boundaries[3] = {0, 2, 3};
///     QfMajoranaOperator *op = qf_maj_op_new(2, 3, coeffs, modes, boundaries);
///
///     uint32_t min_num_modes = qf_maj_op_min_num_modes(op);
///
///     assert(min_num_modes == 2);
///
/// @endrst
#[unsafe(no_mangle)]
pub unsafe extern "C" fn qf_maj_op_min_num_modes(op: *const MajoranaOperator) -> u32 {
    // SAFETY: Per documentation, the pointer is non-null and aligned.
    let op = unsafe { const_ptr_as_ref(op) };

    op.min_num_modes()
}

/// @ingroup qf_maj_op
///
/// @brief Constructs the additive identity operator.
///
/// @return A pointer to the created operator.
///
/// @rst
///
/// Adding the operator that is constructed by this method to another one has no effect.
///
/// Example
/// -------
///
/// .. code-block:: c
///     :linenos:
///
///     QfMajoranaOperator *zero = qf_maj_op_zero();
///
///     QfMajoranaOperator *op_plus_zero = qf_maj_op_add(op, zero);
///
///     assert(qf_maj_op_equal(op, op_plus_zero));
///
/// @endrst
#[unsafe(no_mangle)]
pub unsafe extern "C" fn qf_maj_op_zero() -> *mut MajoranaOperator {
    let op = MajoranaOperator::zero();
    Box::into_raw(Box::new(op))
}

/// @ingroup qf_maj_op
///
/// @brief Constructs the multiplicative identity operator.
///
/// @return A pointer to the created operator.
///
/// @rst
///
/// Composing the operator that is constructed by this method with another one has no effect.
///
/// Example
/// -------
///
/// .. code-block:: c
///     :linenos:
///
///     QfMajoranaOperator *one = qf_maj_op_one();
///
///     QfMajoranaOperator *op_times_one = qf_maj_op_compose(op, one);
///
///     assert(qf_maj_op_equal(op, op_times_one));
///
/// @endrst
#[unsafe(no_mangle)]
pub unsafe extern "C" fn qf_maj_op_one() -> *mut MajoranaOperator {
    let op = MajoranaOperator::one();
    Box::into_raw(Box::new(op))
}

/// @ingroup qf_maj_op
///
/// @brief Checks whether this operator tracks group indices.
///
/// @param op A pointer to the majorana operator to be checked.
///
/// @return Whether the provided operator has a ``groups`` attribute.
///
/// @rst
///
/// .. seealso::
///    The explanation on :ref:`grouping_explanation`.
///
/// Example
/// -------
///
/// .. code-block:: c
///     :linenos:
///
///     QfMajoranaOperator *op = ...;
///
///     bool has_groups = qf_maj_op_has_groups(op);
///
/// @endrst
#[unsafe(no_mangle)]
pub unsafe extern "C" fn qf_maj_op_has_groups(op: *const MajoranaOperator) -> bool {
    let op = unsafe { const_ptr_as_ref(op) };
    op.has_groups()
}

/// @ingroup qf_maj_op
///
/// @brief Gets the number of groups from an operator.
///
/// @param op A pointer to the majorana operator whose number of groups to get.
///
/// @return The number of group indices from the operator's ``groups`` attribute.
///
/// @rst
///
/// .. note::
///    The number of groups is evaluated lazily as the largest occurring group index plus 1. Since
///    the group indices must be contiguous (see :c:func:`qf_maj_op_set_groups`), this is also the
///    number of distinct indices.
///
/// .. seealso::
///    The explanation on :ref:`grouping_explanation`.
///
/// Example
/// -------
///
/// .. code-block:: c
///     :linenos:
///
///     QfMajoranaOperator *op = ...;
///
///     uint32_t num_groups = qf_maj_op_num_groups(op);
///
/// @endrst
#[unsafe(no_mangle)]
pub unsafe extern "C" fn qf_maj_op_num_groups(op: *const MajoranaOperator) -> u32 {
    let op = unsafe { const_ptr_as_ref(op) };
    op.num_groups().expect(
        "Expected groups to be present. It is the user's responsibility to check this via \
        qf_maj_op_has_groups before calling this function.",
    )
}

/// @ingroup qf_maj_op
///
/// @brief Gets the group indices for all operator terms.
///
/// @param op A pointer to the majorana operator whose group indices to get.
/// @param groups_out A pointer to the integer array into which to write the group indices.
/// @param groups_len A pointer to the integer into which to write the length of the output array.
///
/// @rst
///
/// .. seealso::
///    The explanation on :ref:`grouping_explanation`.
///
/// Example
/// -------
///
/// .. code-block:: c
///     :linenos:
///
///     QfMajoranaOperator *op = ...;
///     uint32_t *groups_out;
///     uint32_t groups_len;
///
///     qf_maj_op_get_groups(op, &groups_out, &groups_len);
///
/// @endrst
#[unsafe(no_mangle)]
pub unsafe extern "C" fn qf_maj_op_get_groups(
    op: *const MajoranaOperator,
    groups_out: *mut *mut u32,
    groups_len: *mut u64,
) {
    let op = unsafe { const_ptr_as_ref(op) };
    let groups = &op.groups.as_ref().expect(
        "Expected groups to be present. It is the user's responsibility to check this via \
        qf_maj_op_has_groups before calling this function.",
    );
    unsafe { groups_out.write(groups.as_ptr().cast_mut()) };
    unsafe { groups_len.write(groups.len().try_into().unwrap()) };
}

/// @ingroup qf_maj_op
///
/// @brief Sets the ``groups`` attribute of the provided operator.
///
/// @param op A pointer to the majorana operator whose ``groups`` attribute to write.
/// @param groups_in A pointer to the ``groups`` integer array to write into the operator.
/// @param groups_len The number of terms in the ``groups_in`` array.
///
/// @return An exit code.
/// * ``QfExitCode_Success`` upon success
/// * ``QfExitCode_ValueError`` if ``groups_len`` differs from the number of terms in the operator,
///   or if the indices do not form the contiguous range ``0, 1, ..., num_groups - 1``
///
/// @rst
///
/// The length is validated here because nothing downstream re-checks it: too few indices would
/// silently drop the trailing terms wherever terms are iterated together with their groups, and too
/// many would make :c:func:`qf_maj_op_num_groups` report groups that no term carries.
///
/// The indices must also form the contiguous range ``0, 1, ..., num_groups - 1``: every index up to
/// the largest one must be carried by at least one term. Everything that consumes a grouping counts
/// its groups with :c:func:`qf_maj_op_num_groups`, so an index that no term carries is an empty
/// group to them. Indices with a gap are therefore rejected with ``QfExitCode_ValueError``.
///
/// .. seealso::
///    The explanation on :ref:`grouping_explanation`.
///
/// Example
/// -------
///
/// .. code-block:: c
///     :linenos:
///
///     QfMajoranaOperator *op = ...;
///
///     uint32_t num_terms = 4;
///     uint32_t groups_in[4] = {0, 1, 0, 1};
///     qf_maj_op_set_groups(op, groups_in, num_terms);
///
/// @endrst
#[unsafe(no_mangle)]
pub unsafe extern "C" fn qf_maj_op_set_groups(
    op: *mut MajoranaOperator,
    groups_in: *const u32,
    groups_len: u64,
) -> ExitCode {
    let op = unsafe { mut_ptr_as_ref(op) };
    let groups_in = unsafe { const_ptr_as_ref(groups_in) };
    let mut groups = vec![0; groups_len as usize];
    groups.copy_from_slice(unsafe { slice_from_ptr(groups_in, groups_len as usize) });
    match op.set_groups(Some(groups)) {
        Ok(()) => ExitCode::Success,
        Err(_) => ExitCode::ValueError,
    }
}

/// @ingroup qf_maj_op
///
/// @brief Deletes the ``groups`` attribute from the provided operator.
///
/// @param op A pointer to the majorana operator whose ``groups`` attribute to delete.
///
/// @rst
///
/// .. seealso::
///    The explanation on :ref:`grouping_explanation`.
///
/// Example
/// -------
///
/// .. code-block:: c
///     :linenos:
///
///     QfMajoranaOperator *op = ...;
///
///     qf_maj_op_del_groups(op);
///
/// @endrst
#[unsafe(no_mangle)]
pub unsafe extern "C" fn qf_maj_op_del_groups(op: *mut MajoranaOperator) {
    let op = unsafe { mut_ptr_as_ref(op) };
    op.clear_groups();
}

/// @ingroup qf_maj_op
///
/// @brief Splits this operator into a list of new operators based on its ``groups`` attribute.
///
/// @param op A pointer to the majorana operator whose ``groups`` to split out.
/// @param group_indices A pointer to the array of group indices for which to build operators, in
///     the desired output order. May be ``NULL``, in which case every group is built, in index
///     order (equivalent to passing every index from ``0`` to
///     :c:func:`qf_maj_op_num_groups` ``- 1``).
/// @param num_indices The number of indices in the ``group_indices`` array. Ignored if
///     ``group_indices`` is ``NULL``.
/// @param group_ops_out A pointer to the array of :c:struct:`QfMajoranaOperator` into which to
///     write the operators for each requested group. Must be sized to ``num_indices`` when
///     ``group_indices`` is non-``NULL``, or to :c:func:`qf_maj_op_num_groups` when it is
///     ``NULL``.
///
/// @rst
///
/// A duplicate index in ``group_indices`` is written once per occurrence in ``group_ops_out``.
/// Requesting only a small number of groups out of a much larger total is significantly cheaper
/// than requesting all of them, since terms belonging to a group that is not requested are
/// skipped rather than appended anywhere.
///
/// .. seealso::
///    The explanation on :ref:`grouping_explanation`.
///
/// Example
/// -------
///
/// .. code-block:: c
///     :linenos:
///
///     uint64_t num_terms = 4;
///     uint64_t num_modes = 8;
///     uint32_t modes[8] = {0, 1, 2, 3, 1, 0, 3, 2};
///     QkComplex64 coeffs[4] = {{1.0, 0.0}, {1.0, 0.0}, {1.0, 0.0}, {1.0, 0.0}};
///     uint32_t boundaries[5] = {0, 2, 4, 6, 8};
///     QfMajoranaOperator *op = qf_maj_op_new(num_terms, num_modes, coeffs, modes, boundaries);
///
///     uint32_t groups_in[4] = {0, 1, 0, 1};
///     qf_maj_op_set_groups(op, groups_in, num_terms);
///
///     // build every group, in index order
///     QfMajoranaOperator *group_ops[2];
///     qf_maj_op_split_out_groups(op, NULL, 0, group_ops);
///
///     // build only group 1
///     uint32_t group_indices[1] = {1};
///     QfMajoranaOperator *group_op[1];
///     qf_maj_op_split_out_groups(op, group_indices, 1, group_op);
///
/// @endrst
#[unsafe(no_mangle)]
pub unsafe extern "C" fn qf_maj_op_split_out_groups(
    op: *const MajoranaOperator,
    group_indices: *const u32,
    num_indices: u64,
    group_ops_out: *mut *mut MajoranaOperator,
) {
    let op = unsafe { const_ptr_as_ref(op) };
    let group_indices = if group_indices.is_null() {
        None
    } else {
        Some(unsafe { slice_from_ptr(group_indices, num_indices as usize) })
    };
    let groups = op.split_out_groups(group_indices).expect(
        "Expected groups to be present. It is the user's responsibility to check this via \
        qf_maj_op_has_groups before calling this function.",
    );
    let cgroups: Vec<*mut MajoranaOperator> = groups
        .into_iter()
        .map(|g| Box::into_raw(Box::new(g)))
        .collect();
    for (i, ptr) in cgroups.iter().enumerate() {
        unsafe { group_ops_out.add(i).write(*ptr) };
    }
}

/// @ingroup qf_maj_op
///
/// @brief Adds a term to an existing operator.
///
/// @param op A pointer to the Majorana operator to be modified.
/// @param num_modes The length of the modes array.
/// @param modes A pointer to an array of mode indices. The length of this array should be
///     ``num_modes``.
/// @param coeff A pointer to the complex coefficient.
///
/// @rst
///
/// Any of the pointer arguments can be ``NULL`` if and only if their corresponding length is zero.
///
/// .. caution::
///    This function resets the operator's ``groups`` attribute to ``NULL``.
///
/// Example
/// -------
///
/// .. code-block:: c
///     :linenos:
///
///     QfMajoranaOperator *one = qf_maj_op_one();
///
///     QfMajoranaOperator *op = qf_maj_op_zero();
///     uint32_t modes[0] = {};
///     QkComplex64 coeff = {1.0, 0.0};
///
///     qf_maj_op_add_term(op, 0, modes, &coeff);
///
///     assert(qf_maj_op_equal(op, one));
///
/// @endrst
#[unsafe(no_mangle)]
pub unsafe extern "C" fn qf_maj_op_add_term(
    op: *mut MajoranaOperator,
    num_modes: u64,
    modes: *const u32,
    coeff: *const Complex64,
) {
    // SAFETY: Per documentation, the pointers are non-null and aligned.
    let op = unsafe { mut_ptr_as_ref(op) };
    let coeff = unsafe { const_ptr_as_ref(coeff) };

    let num_modes = num_modes as usize;

    op.coeffs.push(*coeff);
    op.modes
        .extend_from_slice(unsafe { slice_from_ptr(modes, num_modes) });
    op.boundaries.push(op.modes.len());

    op.clear_groups();
}

/// @ingroup qf_maj_op
///
/// @brief Adds two operators together.
///
/// @param left A pointer to the left operator.
/// @param right A pointer to the right operator.
///
/// @return A pointer to the resulting operator.
///
/// @rst
///
/// Example
/// -------
///
/// .. code-block:: c
///     :linenos:
///
///     QfMajoranaOperator *one = qf_maj_op_one();
///     QfMajoranaOperator *zero = qf_maj_op_zero();
///
///     QfMajoranaOperator *result = qf_maj_op_add(one, zero);
///
///     assert(qf_maj_op_equal(result, one));
///
/// @endrst
#[unsafe(no_mangle)]
pub unsafe extern "C" fn qf_maj_op_add(
    left: *const MajoranaOperator,
    right: *const MajoranaOperator,
) -> *mut MajoranaOperator {
    // SAFETY: Per documentation, the pointers are non-null and aligned.
    let left = unsafe { const_ptr_as_ref(left) };
    let right = unsafe { const_ptr_as_ref(right) };

    let result = left.__add__(right);
    Box::into_raw(Box::new(result))
}

/// @ingroup qf_maj_op
///
/// @brief Adds two operators together, scaling the coefficients of the right one.
///
/// @param left A pointer to the left operator.
/// @param right A pointer to the right operator.
/// @param factor A pointer to the factor to scale the right operator's coefficients with.
///
/// @return A pointer to the resulting operator, ``left + factor * right``.
///
/// @rst
///
/// This fuses the scaling into the addition, which avoids building a fully scaled copy of ``right``
/// just to append it. Passing a factor of ``-1`` therefore subtracts, which is why no separate
/// subtraction function is provided.
///
/// .. note::
///    Like :c:func:`qf_maj_op_add`, this appends the terms of ``right`` without combining them with
///    those of ``left``, so the result tracks no group indices. Call :c:func:`qf_maj_op_simplify` to
///    collect equal terms afterwards.
///
/// Example
/// -------
///
/// .. code-block:: c
///     :linenos:
///
///     QfMajoranaOperator *one = qf_maj_op_one();
///     QfMajoranaOperator *other = qf_maj_op_one();
///
///     // Subtracting via a factor of -1 leaves the two terms canceling each other out.
///     QkComplex64 factor = {-1.0, 0.0};
///     QfMajoranaOperator *result = qf_maj_op_scaled_add(one, other, &factor);
///
///     QfMajoranaOperator *simplified = qf_maj_op_simplify(result, 1e-10);
///     assert(qf_maj_op_num_terms(simplified) == 0);
///
/// @endrst
#[unsafe(no_mangle)]
pub unsafe extern "C" fn qf_maj_op_scaled_add(
    left: *const MajoranaOperator,
    right: *const MajoranaOperator,
    factor: *const Complex64,
) -> *mut MajoranaOperator {
    // SAFETY: Per documentation, the pointers are non-null and aligned.
    let left = unsafe { const_ptr_as_ref(left) };
    let right = unsafe { const_ptr_as_ref(right) };
    let factor = unsafe { const_ptr_as_ref(factor) };

    let result = left.__scaled_add__(right, *factor);
    Box::into_raw(Box::new(result))
}

/// @ingroup qf_maj_op
///
/// @brief Adds an operator into another one, in place.
///
/// @param left A pointer to the operator to add into.
/// @param right A pointer to the operator to add.
///
/// @rst
///
/// The in-place counterpart of :c:func:`qf_maj_op_add`, which saves copying ``left`` into a freshly
/// allocated result.
///
/// .. caution::
///    This function resets the operator's ``groups`` attribute to ``NULL``.
///
/// Example
/// -------
///
/// .. code-block:: c
///     :linenos:
///
///     QfMajoranaOperator *left = qf_maj_op_one();
///     QfMajoranaOperator *right = qf_maj_op_one();
///
///     qf_maj_op_add_inplace(left, right);
///
///     assert(qf_maj_op_num_terms(left) == 2);
///
/// @endrst
#[unsafe(no_mangle)]
pub unsafe extern "C" fn qf_maj_op_add_inplace(
    left: *mut MajoranaOperator,
    right: *const MajoranaOperator,
) {
    // SAFETY: Per documentation, the pointers are non-null and aligned.
    let left = unsafe { mut_ptr_as_ref(left) };
    let right = unsafe { const_ptr_as_ref(right) };

    left.__iadd__(right);
}

/// @ingroup qf_maj_op
///
/// @brief Adds an operator into another one in place, scaling the coefficients of the right one.
///
/// @param left A pointer to the operator to add into.
/// @param right A pointer to the operator to add.
/// @param factor A pointer to the factor to scale the right operator's coefficients with.
///
/// @rst
///
/// The in-place counterpart of :c:func:`qf_maj_op_scaled_add`, computing ``left + factor * right``
/// without allocating a result. As there, a factor of ``-1`` subtracts.
///
/// .. caution::
///    This function resets the operator's ``groups`` attribute to ``NULL``.
///
/// Example
/// -------
///
/// .. code-block:: c
///     :linenos:
///
///     QfMajoranaOperator *left = qf_maj_op_one();
///     QfMajoranaOperator *right = qf_maj_op_one();
///
///     // Subtract, leaving two terms that cancel each other out.
///     QkComplex64 factor = {-1.0, 0.0};
///     qf_maj_op_scaled_add_inplace(left, right, &factor);
///
///     QfMajoranaOperator *simplified = qf_maj_op_simplify(left, 1e-10);
///     assert(qf_maj_op_num_terms(simplified) == 0);
///
/// @endrst
#[unsafe(no_mangle)]
pub unsafe extern "C" fn qf_maj_op_scaled_add_inplace(
    left: *mut MajoranaOperator,
    right: *const MajoranaOperator,
    factor: *const Complex64,
) {
    // SAFETY: Per documentation, the pointers are non-null and aligned.
    let left = unsafe { mut_ptr_as_ref(left) };
    let right = unsafe { const_ptr_as_ref(right) };
    let factor = unsafe { const_ptr_as_ref(factor) };

    left.__iscaled_add__(right, *factor);
}

/// @ingroup qf_maj_op
///
/// @brief Multiplies an operator by a scalar, in place.
///
/// @param op A pointer to the operator to scale.
/// @param scalar A pointer to the scalar.
///
/// @rst
///
/// The in-place counterpart of :c:func:`qf_maj_op_mul`, which saves copying the operator into a
/// freshly allocated result.
///
/// .. note::
///    Unlike the two in-place additions above, this **preserves** the ``groups`` attribute: scaling
///    the coefficients leaves the number of terms, and hence the one-index-per-term invariant,
///    untouched.
///
/// Example
/// -------
///
/// .. code-block:: c
///     :linenos:
///
///     QfMajoranaOperator *op = qf_maj_op_one();
///     QkComplex64 scalar = {2.0, 0.0};
///
///     qf_maj_op_mul_inplace(op, &scalar);
///
/// @endrst
#[unsafe(no_mangle)]
pub unsafe extern "C" fn qf_maj_op_mul_inplace(
    op: *mut MajoranaOperator,
    scalar: *const Complex64,
) {
    // SAFETY: Per documentation, the pointers are non-null and aligned.
    let op = unsafe { mut_ptr_as_ref(op) };
    let scalar = unsafe { const_ptr_as_ref(scalar) };

    op.__imul__(*scalar);
}

/// @ingroup qf_maj_op
///
/// @brief Multiplies an operator by a scalar.
///
/// @param op A pointer to the operator.
/// @param scalar A pointer to the scalar.
///
/// @return A pointer to the resulting operator.
///
/// @rst
///
/// Example
/// -------
///
/// .. code-block:: c
///     :linenos:
///
///     QfMajoranaOperator *one = qf_maj_op_one();
///     QkComplex64 coeff = {2.0, 0.0};
///     QfMajoranaOperator *result = qf_maj_op_mul(one, &coeff);
///
///     QfMajoranaOperator *expected = qf_maj_op_zero();
///     uint32_t modes[0] = {};
///     qf_maj_op_add_term(expected, 0, modes, &coeff);
///
///     assert(qf_maj_op_equal(result, expected));
///
/// @endrst
#[unsafe(no_mangle)]
pub unsafe extern "C" fn qf_maj_op_mul(
    op: *const MajoranaOperator,
    scalar: *const Complex64,
) -> *mut MajoranaOperator {
    // SAFETY: Per documentation, the pointers are non-null and aligned.
    let op = unsafe { const_ptr_as_ref(op) };
    let scalar = unsafe { const_ptr_as_ref(scalar) };

    let result = op.__mul__(*scalar);
    Box::into_raw(Box::new(result))
}

/// @ingroup qf_maj_op
///
/// @brief Composes two operators with each other.
///
/// @param left A pointer to the left operator.
/// @param right A pointer to the right operator.
///
/// @return A pointer to ``left.compose(right)``, which equals the operator
///     ``result = right @ left`` in terms of the matrix multiplication ``@``. In other words,
///     ``right`` is applied first. To obtain ``left @ right``, swap the arguments.
///
/// @rst
///
/// .. note::
///    The composition of two operators tracks no groups, even when both operands do.
///
/// Example
/// -------
///
/// .. code-block:: c
///     :linenos:
///
///     QfMajoranaOperator *one = qf_maj_op_one();
///     QfMajoranaOperator *zero = qf_maj_op_zero();
///
///     QfMajoranaOperator *result = qf_maj_op_compose(one, zero);
///
///     assert(qf_maj_op_equal(result, zero));
///
/// @endrst
#[unsafe(no_mangle)]
pub unsafe extern "C" fn qf_maj_op_compose(
    left: *const MajoranaOperator,
    right: *const MajoranaOperator,
) -> *mut MajoranaOperator {
    // SAFETY: Per documentation, the pointers are non-null and aligned.
    let left = unsafe { const_ptr_as_ref(left) };
    let right = unsafe { const_ptr_as_ref(right) };

    let result = left.__and__(right);
    Box::into_raw(Box::new(result))
}

/// @ingroup qf_maj_op
///
/// @brief Returns the Hermitian conjugate (or adjoint) of an operator.
///
/// This affects the terms and coefficients as follows:
///
/// - the actions in each term reverse their order
/// - the coefficients are complex conjugated
///
/// @param op A pointer to the operator.
///
/// @return A pointer to the created operator.
///
/// @rst
///
/// Example
/// -------
///
/// .. code-block:: c
///     :linenos:
///
///     QfMajoranaOperator *op = qf_maj_op_zero();
///     uint32_t modes[0] = {};
///     QkComplex64 coeff = {0.0, 1.0};
///     qf_maj_op_add_term(op, 0, modes, &coeff);
///
///     QfMajoranaOperator *adjoint = qf_maj_op_adjoint(op);
///
///     QfMajoranaOperator *expected = qf_maj_op_zero();
///     QkComplex64 coeff_adj = {0.0, -1.0};
///     qf_maj_op_add_term(expected, 0, modes, &coeff_adj);
///
///     assert(qf_maj_op_equal(adjoint, expected));
///
/// @endrst
#[unsafe(no_mangle)]
pub unsafe extern "C" fn qf_maj_op_adjoint(op: *const MajoranaOperator) -> *mut MajoranaOperator {
    // SAFETY: Per documentation, the pointers are non-null and aligned.
    let op = unsafe { const_ptr_as_ref(op) };

    let result = op.adjoint();
    Box::into_raw(Box::new(result))
}

/// @ingroup qf_maj_op
///
/// @brief Removes terms whose coefficient magnitude lies below the provided threshold.
///
/// @param op A pointer to the operator.
/// @param atol The absolute tolerance for coefficient truncation.
///
/// @rst
///
/// .. caution::
///    This functions truncates coefficients greedily! If the acted upon operator might contain
///    separate coefficients for duplicate terms consider calling :c:func:`qf_maj_op_simplify`
///    instead!
///
/// Example
/// -------
///
/// .. code-block:: c
///     :linenos:
///
///     QfMajoranaOperator *op = qf_maj_op_zero();
///     uint32_t modes[0] = {};
///     QkComplex64 coeff = {1e-8};
///     qf_maj_op_add_term(op, 0, modes, &coeff);
///
///     qf_maj_op_ichop(op, 1e-6);
///
///     QfMajoranaOperator *expected = qf_maj_op_zero();
///
///     assert(qf_maj_op_equal(op, expected));
///
/// @endrst
#[unsafe(no_mangle)]
pub unsafe extern "C" fn qf_maj_op_ichop(op: *mut MajoranaOperator, atol: f64) {
    // SAFETY: Per documentation, the pointers are non-null and aligned.
    let op = unsafe { mut_ptr_as_ref(op) };

    op.ichop(atol);
}

/// @ingroup qf_maj_op
///
/// @brief Returns an equivalent but simplified operator.
///
/// @param op A pointer to the Majorana operator to be simplified.
/// @param atol The absolute tolerance for coefficient truncation.
///
/// @return An equivalent but simplified operator.
///
/// @rst
/// The simplification process first sums all coefficients that belong to equal terms and then
/// only retains those whose total coefficient exceeds the specified tolerance (just like
/// :c:func:`qf_maj_op_ichop`).
///
/// When an operator has been arithmetically manipulated or constructed in a way that does not
/// guarantee unique terms, this method should be called before applying any method that
/// filters numerically small coefficients to avoid loss of information. See the example below
/// which showcases how :c:func:`qf_maj_op_ichop` can truncate terms that sum to a total
/// coefficient magnitude which should not be truncated:
///
/// .. code-block:: c
///     :linenos:
///
///     uint64_t num_terms = 100000;
///     uint64_t num_modes = 0;
///     uint32_t modes[0] = {};
///     QkComplex64 coeffs[100000];
///     uint32_t boundaries[100001];
///     for (int i = 0; i < 100000; i++) {
///       coeffs[i].re = 1e-5;
///       coeffs[i].im = 0.0;
///       boundaries[i] = 0;
///     }
///     boundaries[100000] = 0;
///     QfMajoranaOperator *op =
///         qf_maj_op_new(num_terms, num_modes, coeffs, modes, boundaries);
///
///     QfMajoranaOperator *canon = qf_maj_op_simplify(op, 1e-4);
///
///     QfMajoranaOperator *one = qf_maj_op_one();
///     bool canon_is_equal = qf_maj_op_equiv(canon, one, 1e-6);
///
///     qf_maj_op_ichop(op, 1e-4);
///
///     QfMajoranaOperator *zero = qf_maj_op_zero();
///     bool ichop_is_equal = qf_maj_op_equiv(op, zero, 1e-6);
///
/// @endrst
#[unsafe(no_mangle)]
pub unsafe extern "C" fn qf_maj_op_simplify(
    op: *const MajoranaOperator,
    atol: f64,
) -> *mut MajoranaOperator {
    // SAFETY: Per documentation, the pointers are non-null and aligned.
    let op = unsafe { const_ptr_as_ref(op) };

    let result = op.simplify(atol);
    Box::into_raw(Box::new(result))
}

/// @ingroup qf_maj_op
///
/// @brief Returns an equivalent operator with normal ordered terms.
///
/// The normal order of an operator term is defined such that all actions are ordered
/// lexicographically. Whether they ascend or descend depends on the value of the ``ascending``
/// parameter.
///
/// @param op A pointer to the operator.
/// @param ascending Whether indices should ascend or descend.
/// @param reduce Whether to reduce each term to its minimal form by removing actions that square
/// to the identity.
///
/// @return A pointer to the created operator.
///
/// @rst
///
/// Example
/// -------
///
/// .. code-block:: c
///     :linenos:
///
///     QfMajoranaOperator *op = qf_maj_op_zero();
///     uint32_t modes[4] = {0, 2, 1, 3};
///     QkComplex64 coeff = {1.0, 0.0};
///     qf_maj_op_add_term(op, 4, modes, &coeff);
///
///     QfMajoranaOperator *normal_ordered = qf_maj_op_normal_ordered(op, false, true);
///
///     QkComplex64 coeff_minus = {-1.0, 0.0};
///     QfMajoranaOperator *expected = qf_maj_op_zero();
///     uint32_t modes_exp[4] = {3, 2, 1, 0};
///     qf_maj_op_add_term(expected, 4, modes_exp, &coeff_minus);
///
///     assert(qf_maj_op_equal(normal_ordered, expected));
///
/// @endrst
#[unsafe(no_mangle)]
pub unsafe extern "C" fn qf_maj_op_normal_ordered(
    op: *const MajoranaOperator,
    ascending: bool,
    reduce: bool,
) -> *mut MajoranaOperator {
    // SAFETY: Per documentation, the pointers are non-null and aligned.
    let op = unsafe { const_ptr_as_ref(op) };

    let result = op.normal_ordered(ascending, reduce);
    Box::into_raw(Box::new(result))
}

/// @ingroup qf_maj_op
///
/// @brief Checks whether an operator is Hermitian.
///
/// @param op A pointer to the Majorana operator to be checked.
/// @param atol The absolute tolerance upto which coefficients are considered equal.
///
/// @return Whether the provided operator is Hermitian.
///
/// @rst
///
/// .. note::
///    This check is implemented using :c:func:`qf_maj_op_equiv` on the
///    :c:func:`qf_maj_op_normal_ordered` difference of ``op`` and its
///    :c:func:`qf_maj_op_adjoint` and :c:func:`qf_maj_op_zero`.
///
/// Example
/// -------
///
/// .. code-block:: c
///     :linenos:
///
///     QfMajoranaOperator *op = qf_maj_op_zero();
///     uint32_t modes1[2] = {0, 1};
///     QkComplex64 coeff1 = {0.0, 1.00001};
///     qf_maj_op_add_term(op, 2, modes1, &coeff1);
///     uint32_t modes2[2] = {0, 1};
///     QkComplex64 coeff2 = {0.0, -1};
///     qf_maj_op_add_term(op, 2, modes2, &coeff2);
///
///     assert(qf_maj_op_is_hermitian(op, 1e-4));
///     assert(!qf_maj_op_is_hermitian(op, 1e-8));
///
/// @endrst
#[unsafe(no_mangle)]
pub unsafe extern "C" fn qf_maj_op_is_hermitian(op: *const MajoranaOperator, atol: f64) -> bool {
    // SAFETY: Per documentation, the pointers are non-null and aligned.
    let op = unsafe { const_ptr_as_ref(op) };

    op.is_hermitian(atol)
}

/// @ingroup qf_maj_op
///
/// @brief Checks the maximum rank of an operator.
///
/// @param op A pointer to the Majorana operator to be checked.
///
/// @return The maximum rank of the operator.
///
/// @rst
///
/// .. note::
///    The length of the longest term can depend on the operator's form which means that (for
///    example) operator simplification or normal-ordering can result in a different maximum rank.
///
/// Example
/// -------
///
/// .. code-block:: c
///     :linenos:
///
///     QfMajoranaOperator *op = qf_maj_op_zero();
///     uint32_t modes[4] = {0, 1, 2, 3};
///     QkComplex64 coeff = {1.0, 0.0};
///     qf_maj_op_add_term(op, 4, modes, &coeff);
///
///     assert(qf_maj_op_max_rank(op), 4);
///
/// @endrst
#[unsafe(no_mangle)]
pub unsafe extern "C" fn qf_maj_op_max_rank(op: *const MajoranaOperator) -> u32 {
    // SAFETY: Per documentation, the pointers are non-null and aligned.
    let op = unsafe { const_ptr_as_ref(op) };

    op.max_rank()
}

/// @ingroup qf_maj_op
///
/// @brief Checks whether an operator is even.
///
/// @param op A pointer to the Majorana operator to be checked.
///
/// @return Whether the provided operator is even.
///
/// @rst
///
/// .. note::
///    An operator is considered even when all of its terms contain an even number of actions.
///
/// Example
/// -------
///
/// .. code-block:: c
///     :linenos:
///
///     QfMajoranaOperator *op = qf_maj_op_zero();
///     QkComplex64 coeff = {1.0, 0.0};
///     uint32_t modes1[2] = {0, 1};
///     qf_maj_op_add_term(op, 2, modes1, &coeff);
///
///     assert(qf_maj_op_is_even(op));
///
///     uint32_t modes2[1] = {2};
///     qf_maj_op_add_term(op, 1, modes2, &coeff);
///
///     assert(!qf_maj_op_is_even(op));
///
/// @endrst
#[unsafe(no_mangle)]
pub unsafe extern "C" fn qf_maj_op_is_even(op: *const MajoranaOperator) -> bool {
    // SAFETY: Per documentation, the pointers are non-null and aligned.
    let op = unsafe { const_ptr_as_ref(op) };

    op.is_even()
}

/// @ingroup qf_maj_op
///
/// @brief Compare two operators for equality.
///
/// @param left A pointer to the left operator.
/// @param right A pointer to the right operator.
///
/// @return Whether the two operators are equal.
///
/// @rst
///
/// Example
/// -------
///
/// .. code-block:: c
///     :linenos:
///
///     QfMajoranaOperator *one = qf_maj_op_one();
///     QfMajoranaOperator *zero = qf_maj_op_zero();
///
///     assert(qf_maj_op_equal(one, one));
///     assert(!qf_maj_op_equal(one, zero));
///
/// @endrst
#[unsafe(no_mangle)]
pub unsafe extern "C" fn qf_maj_op_equal(
    left: *const MajoranaOperator,
    right: *const MajoranaOperator,
) -> bool {
    // SAFETY: Per documentation, the pointers are non-null and aligned.
    let left = unsafe { const_ptr_as_ref(left) };
    let right = unsafe { const_ptr_as_ref(right) };

    left.eq(right)
}

/// @ingroup qf_maj_op
///
/// @brief Compare two operators for equivalence.
///
/// Equivalence in this context means approximate equality up to the specified absolute tolerance.
/// To be more precise, this method returns ``True``, when all the absolute values of the
/// coefficients in the difference ``other - self`` are below the specified threshold ``atol``.
///
/// @param left A pointer to the left operator.
/// @param right A pointer to the right operator.
/// @param atol The absolute tolerance for coefficient equivalence.
///
/// @return Whether the two operators are equivalent.
///
/// @rst
///
/// Example
/// -------
///
/// .. code-block:: c
///     :linenos:
///
///     QfMajoranaOperator *zero = qf_maj_op_zero();
///
///     QfMajoranaOperator *op = qf_maj_op_zero();
///     uint32_t modes[0] = {};
///     QkComplex64 coeff = {1e-7, 0.0};
///     qf_maj_op_add_term(op, 0, modes, &coeff);
///
///     assert(qf_maj_op_equiv(op, zero, 1e-6));
///     assert(!qf_maj_op_equiv(op, zero, 1e-8));
///
/// @endrst
#[unsafe(no_mangle)]
pub unsafe extern "C" fn qf_maj_op_equiv(
    left: *const MajoranaOperator,
    right: *const MajoranaOperator,
    atol: f64,
) -> bool {
    // SAFETY: Per documentation, the pointers are non-null and aligned.
    let left = unsafe { const_ptr_as_ref(left) };
    let right = unsafe { const_ptr_as_ref(right) };

    left.equiv(right, atol)
}

/// @ingroup qf_maj_op
///
/// @brief Returns the length (or number of terms) of the provided operator.
///
/// @param op A pointer to the Majorana operator.
///
/// @return The length (or number of terms) of the operator.
///
/// @rst
///
/// Example
/// -------
///
/// .. code-block:: c
///     :linenos:
///
///     QfMajoranaOperator *op = qf_maj_op_zero();
///     uint32_t modes[4] = {0, 1, 2, 3};
///     QkComplex64 coeff = {1.0, 0.0};
///     qf_maj_op_add_term(op, 4, modes, &coeff);
///
///     assert(qf_maj_op_num_terms(op) == 1);
///
/// @endrst
#[unsafe(no_mangle)]
pub unsafe extern "C" fn qf_maj_op_num_terms(op: *const MajoranaOperator) -> usize {
    // SAFETY: Per documentation, the pointers are non-null and aligned.
    let op = unsafe { const_ptr_as_ref(op) };

    OperatorTrait::num_terms(op)
}

/// @ingroup qf_maj_op
///
/// @brief Relabels the fermionic modes of the provided operator.
///
/// @param op A pointer to the Majorana operator.
/// @param num_modes The number of fermionic modes in the provided permutation list.
/// @param permutation The index permutation list, with one entry per fermionic mode.
///
/// @return An exit code.
/// * ``QfExitCode_Success`` upon success
/// * ``QfExitCode_DuplicateIndexError`` if duplicate indices were found in the permutation
/// * ``QfExitCode_IndexError`` for any other index errors, such as invalid indices.
///
/// @rst
///
/// Fermionic mode ``k`` is relabeled to ``p = permutation[k]``, which moves both of its Majorana
/// operators together: Majorana index ``2 * k`` becomes ``2 * p`` and ``2 * k + 1`` becomes
/// ``2 * p + 1``. The permutation therefore needs at least :c:func:`qf_maj_op_min_num_modes`
/// entries.
///
/// Example
/// -------
///
/// .. code-block:: c
///     :linenos:
///
///     QfMajoranaOperator *op = qf_maj_op_zero();
///     uint32_t modes[4] = {0, 1, 2, 3};
///     QkComplex64 coeff = {1.0, 0.0};
///     qf_maj_op_add_term(op, 4, modes, &coeff);
///
///     uint32_t permutation[2] = {1, 0};
///
///     QfExitCode exit = qf_maj_op_relabel_modes(op, 2, permutation);
///
///     assert(exit == QfExitCode_Success);
///
/// @endrst
#[unsafe(no_mangle)]
pub unsafe extern "C" fn qf_maj_op_relabel_modes(
    op: *mut MajoranaOperator,
    num_modes: u64,
    permutation: *const u32,
) -> ExitCode {
    // SAFETY: Per documentation, the pointers are non-null and aligned.
    let op = unsafe { mut_ptr_as_ref(op) };

    let permutation = unsafe { slice_from_ptr(permutation, num_modes as usize).to_vec() };

    let relabeled_op = match op.relabel_modes(permutation) {
        Ok(relabeled) => relabeled,
        Err(e) => {
            return match e {
                CoherenceError::DuplicateIndices => ExitCode::DuplicateIndexError,
                _ => ExitCode::IndexError,
            };
        }
    };

    *op = relabeled_op;
    ExitCode::Success
}

/// @ingroup qf_maj_op
///
/// @brief Gets the pairs of terms of an operator that do not commute.
///
/// @param op A pointer to the operator whose terms to relate.
/// @param edges_out A pointer to the array pointer into which to write the edges. The array is
///     allocated by this function and must be released with :c:func:`qf_edges_free`.
/// @param num_edges_out A pointer to the integer into which to write the number of edges.
///
/// @return An exit code. ``QfExitCode_ValueError`` is returned if the operator has more than
///     :math:`2^{32}` terms, which the ``uint32_t`` indices cannot address, in which case nothing is
///     allocated and the out-pointers are left untouched.
///
/// @rst
///
/// This is the operator's *clash graph*: one node per term, and an edge between every pair of terms
/// that do **not** commute. Each pair is reported once as ``(i, j)`` with ``i < j``, in ascending
/// order, flattened into ``2 * num_edges_out`` indices. The indices refer to the operator's current
/// term order.
///
/// A term whose coefficient is exactly zero commutes with every other term, so it never has an edge.
/// Every other term counts as written, so call :c:func:`qf_maj_op_simplify` first: it removes
/// near-zero terms and merges duplicates, either of which would otherwise inflate the graph. It can
/// also reorder the terms, so compute the edges on its result.
///
/// The array holds one pair per clash, so it grows quadratically with the number of terms. To group a
/// large operator, use :c:func:`qf_maj_op_group_terms_by_non_commutation`, which never builds it.
///
/// Unlike the ``qf_maj_op_num_*``/``qf_maj_op_get_*`` pairs elsewhere in this API, the edge count is not
/// available separately: it is only known once the graph has been built, and building it is the
/// quadratic part. Allocating here therefore pays that cost once rather than twice.
///
/// .. code-block:: c
///     :linenos:
///
///     uint32_t *edges = NULL;
///     uint64_t num_edges = 0;
///     QfExitCode exit = qf_maj_op_non_commutation_edges(op, &edges, &num_edges);
///
///     for (uint64_t i = 0; i < num_edges; i++) {
///         uint32_t left = edges[2 * i];
///         uint32_t right = edges[2 * i + 1];
///     }
///
///     qf_edges_free(edges, num_edges);
///
/// @endrst
#[unsafe(no_mangle)]
pub unsafe extern "C" fn qf_maj_op_non_commutation_edges(
    op: *const MajoranaOperator,
    edges_out: *mut *mut u32,
    num_edges_out: *mut u64,
) -> ExitCode {
    // SAFETY: Per documentation, the pointer is non-null and aligned.
    let op = unsafe { const_ptr_as_ref(op) };

    let Ok(edges) = op.non_commutation_edges() else {
        return ExitCode::ValueError;
    };
    // SAFETY: Per documentation, both out-pointers are non-null and aligned.
    unsafe { leak_edges(edges, edges_out, num_edges_out) };
    ExitCode::Success
}
