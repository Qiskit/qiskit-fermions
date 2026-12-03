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

use crate::operators::terms::grouping::clash::{ClashError, Edge};
use crate::operators::terms::grouping::group_term_range;
use crate::operators::terms::majorana_expansion::{
    MajoranaExpansion, Monomial, product_support, single_monomial,
};
use crate::operators::{
    CoherenceError, GroupedTerm, OperatorMacro, OperatorTrait, ScaledTerm, TermSortKey,
};
use num_complex::{Complex64, ComplexFloat};
use std::collections::{HashMap, HashSet};
use std::ops::{
    Add, AddAssign, BitAnd, BitAndAssign, Div, DivAssign, Mul, MulAssign, Neg, Sub, SubAssign,
};

pub type MajoranaAction<'a> = &'a u32;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MajoranaOperatorTermView<'a> {
    pub coeff: Complex64,
    pub modes: &'a [u32],
}

impl MajoranaOperatorTermView<'_> {
    pub fn iter(&'_ self) -> impl ExactSizeIterator<Item = MajoranaAction<'_>> + '_ {
        self.modes.iter()
    }

    pub fn to_vec(&'_ self) -> Vec<MajoranaAction<'_>> {
        self.modes.iter().collect()
    }

    pub fn into_vec(&'_ self) -> Vec<u32> {
        self.modes.to_vec()
    }
}

impl TermSortKey for MajoranaOperatorTermView<'_> {
    fn sort_key(&self) -> impl Ord {
        // A Majorana term is fully described by its (ordered) mode indices. This matches `into_vec`
        // (and hence the sorted display order), so the canonical order agrees with how terms are
        // printed.
        self.into_vec()
    }
}

impl ScaledTerm for MajoranaOperatorTermView<'_> {
    fn scaled(mut self, factor: Complex64) -> Self {
        self.coeff *= factor;
        self
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MajoranaOperatorGroupTermView<'a> {
    pub coeff: Complex64,
    pub modes: &'a [u32],
    pub group: u32,
}

impl MajoranaOperatorGroupTermView<'_> {
    pub fn iter(&'_ self) -> impl ExactSizeIterator<Item = MajoranaAction<'_>> + '_ {
        self.modes.iter()
    }

    pub fn to_vec(&'_ self) -> Vec<MajoranaAction<'_>> {
        self.modes.iter().collect()
    }

    pub fn into_vec(&'_ self) -> Vec<u32> {
        self.modes.to_vec()
    }
}

impl TermSortKey for MajoranaOperatorGroupTermView<'_> {
    fn sort_key(&self) -> impl Ord {
        // Match the ungrouped `TermView` key exactly (ignoring `group`), so ordering a grouped
        // operator agrees with ordering the same terms ungrouped.
        self.into_vec()
    }
}

impl ScaledTerm for MajoranaOperatorGroupTermView<'_> {
    fn scaled(mut self, factor: Complex64) -> Self {
        self.coeff *= factor;
        self
    }
}

impl GroupedTerm for MajoranaOperatorGroupTermView<'_> {
    fn group(&self) -> u32 {
        self.group
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct MajoranaOperator {
    pub coeffs: Vec<Complex64>,
    pub modes: Vec<u32>,
    pub boundaries: Vec<usize>,
    pub groups: Option<Vec<u32>>,
}

crate::impl_operator_macro!(MajoranaOperator);

impl MajoranaOperator {
    #[inline]
    pub fn modes(&self) -> &[u32] {
        &self.modes
    }

    #[inline]
    pub fn boundaries(&self) -> &[usize] {
        &self.boundaries
    }

    /// Appends a single term to the operator. Low-level building block for construction.
    ///
    /// # Warning
    ///
    /// This does **not** maintain `groups`: it pushes a coefficient and a boundary but no group
    /// index. Only call it while `self.groups` is `None` (e.g. on a fresh [`Self::zero`]); calling
    /// it on an operator that tracks groups leaves `coeffs.len()` out of sync with `groups.len()`,
    /// after which [`iter_with_groups`](Self::iter_with_groups) silently drops the trailing terms.
    pub fn _append_term(&mut self, coeff: Complex64, modes: &[u32]) {
        self.coeffs.push(coeff);
        self.modes.extend_from_slice(modes);
        self.boundaries.push(self.modes.len());
    }

    /// Splits this operator into new operators based on its [`groups`](Self::groups).
    ///
    /// If `group_indices` is `None`, every group is materialized once, in index order (`0` to
    /// [`num_groups`](Self::num_groups) `- 1`). If `group_indices` is `Some`, only the requested
    /// indices are materialized, in the given order; a duplicate index is materialized once
    /// internally and cloned once per occurrence in the output. This is significantly cheaper than
    /// requesting all indices when only a small number of groups out of a much larger total are
    /// needed, e.g. when subsampling groups for a randomized product formula, since terms
    /// belonging to a group that is not requested are skipped rather than appended anywhere.
    ///
    /// Returns `None` if `self.groups` is `None`, regardless of `group_indices`.
    pub fn split_out_groups(&self, group_indices: Option<&[u32]>) -> Option<Vec<Self>> {
        match group_indices {
            None => {
                let mut groups = vec![Self::zero(); self.num_groups()? as usize];
                for term in self.iter_with_groups() {
                    groups[term.group as usize]._append_term(term.coeff, term.modes);
                }
                Some(groups)
            }
            Some(group_indices) => {
                let groups = self.groups.as_ref()?;
                if groups.is_sorted() {
                    // See `FermionOperator::split_out_groups` for why this fast path exists.
                    return Some(
                        group_indices
                            .iter()
                            .map(|&idx| {
                                let mut acc = Self::zero();
                                if let Some(range) = group_term_range(groups, idx) {
                                    for i in range {
                                        let (start, end) =
                                            (self.boundaries[i], self.boundaries[i + 1]);
                                        acc._append_term(self.coeffs[i], &self.modes[start..end]);
                                    }
                                }
                                acc
                            })
                            .collect(),
                    );
                }
                let mut wanted: HashMap<u32, Self> = group_indices
                    .iter()
                    .map(|&idx| (idx, Self::zero()))
                    .collect();
                for term in self.iter_with_groups() {
                    if let Some(acc) = wanted.get_mut(&term.group) {
                        acc._append_term(term.coeff, term.modes);
                    }
                }
                Some(
                    group_indices
                        .iter()
                        .map(|idx| {
                            wanted
                                .get(idx)
                                .expect("every requested index was inserted above")
                                .clone()
                        })
                        .collect(),
                )
            }
        }
    }

    /// Returns the pairs of terms that do **not** commute, i.e. this operator's *clash graph*.
    ///
    /// Each pair is reported once as `(i, j)` with `i < j`, in ascending order, indexing into this
    /// operator's current term order. Pass the edges to a graph library to color or draw them.
    ///
    /// # Errors
    ///
    /// Returns [`ClashError::TooManyTerms`] if the operator has more terms than `u32` indices can
    /// address.
    pub fn non_commutation_edges(&self) -> Result<Vec<Edge>, ClashError> {
        crate::operators::terms::grouping::clash::non_commutation_edges(self)
    }

    pub fn normal_ordered(&self, ascending: bool, reduce: bool) -> Self {
        let mut coeffs = vec![];
        let mut modes = vec![];
        let mut boundaries = vec![0];

        for term in self.iter() {
            let (mut sorted_term, sign) = sort_and_parity(term.modes, ascending);
            if reduce {
                sorted_term = reduce_pairs(&sorted_term);
            }
            coeffs.push(Complex64::new(sign as f64, 0.0) * term.coeff);
            modes.extend_from_slice(&sorted_term);
            boundaries.push(modes.len());
        }
        Self {
            coeffs,
            modes,
            boundaries,
            groups: None,
        }
    }

    /// Returns the set of Majorana indices the operator acts upon.
    ///
    /// Unlike [`get_support`](OperatorTrait::get_support), which reports fermionic modes, this
    /// reports the stored Majorana indices themselves.
    pub fn get_majorana_support(&self) -> HashSet<u32> {
        self.modes.iter().copied().collect()
    }

    pub fn max_rank(&self) -> u32 {
        self.boundaries
            .windows(2)
            .map(|p| p[1] - p[0])
            .max()
            .unwrap_or(0) as u32
    }

    pub fn is_even(&self) -> bool {
        let mut prev_b = 0;
        for b in self.boundaries[1..].iter() {
            if (b - prev_b) % 2 != 0 {
                return false;
            }
            prev_b = *b;
        }
        true
    }
}

/// FIXME: follow rustdoc standards
///
/// Compute the parity of a permutation using cycle decomposition.
///
/// Args:
///     perm: array of modes representing the permutation.
///
/// Returns:
///     +1 if the permutation is even, -1 if it is odd.
fn permutation_parity(perm: &[usize]) -> i32 {
    let n = perm.len();
    let mut visited = vec![false; n];
    let mut sign = 1;

    for i in 0..n {
        if !visited[i] {
            let mut cycle_len = 0;
            let mut j = i;
            while !visited[j] {
                visited[j] = true;
                j = perm[j];
                cycle_len += 1;
            }
            if cycle_len > 0 && cycle_len % 2 == 0 {
                sign = -sign;
            }
        }
    }

    sign
}

/// FIXME: follow rustdoc standards
///
/// Sort a list and compute the parity of the sorting permutation.
///
/// Args:
///     tpl: tuple of integers to be sorted.
///     ascending: whether indices should ascend or descend.
///
/// Returns:
///     A tuple (sorted_tpl, sign):
///     - sorted_tpl: tuple containing the sorted integers.
///     - sign: +1 if the sorting permutation is even, -1 if it is odd.
fn sort_and_parity(tpl: &[u32], ascending: bool) -> (Vec<u32>, i32) {
    let mut indexed: Vec<(usize, u32)> = tpl.iter().cloned().enumerate().collect();
    // we need stable sort to ensure that the parity is correctly computed
    let sign = if ascending { 1 } else { -1 };
    indexed.sort_by_key(|&(_, val)| sign * (val as i32));

    let perm: Vec<usize> = indexed.iter().map(|&(i, _)| i).collect();
    let sorted_tpl: Vec<u32> = indexed.iter().map(|&(_, val)| val).collect();

    (sorted_tpl, permutation_parity(&perm))
}

/// FIXME: follow rustdoc standards
///
/// Remove pairs of (consecutive) equal integers from a list.
///
/// Args:
///     tpl: tuple of integers.
///
/// Returns:
///     A tuple of integers after removing pairs.
fn reduce_pairs(tpl: &[u32]) -> Vec<u32> {
    let mut reduced = Vec::new();
    let mut i = 0;
    let n = tpl.len();

    while i < n {
        let mut count = 1;
        while i + count < n && tpl[i + count] == tpl[i] {
            count += 1;
        }
        if count % 2 == 1 {
            reduced.push(tpl[i]);
        }
        i += count;
    }

    reduced
}

fn _compose(a: &MajoranaOperator, b: &MajoranaOperator) -> (Vec<Complex64>, Vec<u32>, Vec<usize>) {
    // The output size is known exactly: one term per (left, right) pair, each holding the factors
    // of both inputs. Reserving up front turns the inner loop's repeated `extend_from_slice` into
    // plain memcpy without the reallocation-and-copy rounds an unreserved vector would incur.
    let num_terms = a.num_terms() * b.num_terms();
    let num_factors = a.modes.len() * b.num_terms() + b.modes.len() * a.num_terms();
    let mut coeffs = Vec::with_capacity(num_terms);
    let mut modes = Vec::with_capacity(num_factors);
    let mut boundaries = Vec::with_capacity(num_terms + 1);
    boundaries.push(0);

    for left in a.iter() {
        for right in b.iter() {
            coeffs.push(left.coeff * right.coeff);
            modes.extend_from_slice(right.modes);
            modes.extend_from_slice(left.modes);
            boundaries.push(modes.len());
        }
    }
    (coeffs, modes, boundaries)
}

impl OperatorTrait for MajoranaOperator {
    type TermView<'a> = MajoranaOperatorTermView<'a>;
    type GroupTermView<'a> = MajoranaOperatorGroupTermView<'a>;

    fn zero() -> Self {
        Self {
            coeffs: vec![],
            modes: vec![],
            boundaries: vec![0],
            groups: None,
        }
    }

    fn one() -> Self {
        Self {
            coeffs: vec![Complex64::new(1.0, 0.0)],
            modes: vec![],
            boundaries: vec![0, 0],
            groups: None,
        }
    }

    fn equiv(&self, other: &Self, atol: f64) -> bool {
        let mut diff = self.__sub__(other);
        diff = diff.simplify(atol);
        for c in diff.coeffs {
            if c.abs() > atol {
                return false;
            }
        }
        true
    }

    fn is_hermitian(&self, atol: f64) -> bool {
        let mut diff = self.__sub__(&self.adjoint()).normal_ordered(false, true);
        diff.ichop(atol);
        diff.equiv(&Self::zero(), atol)
    }

    fn simplify(&self, atol: f64) -> Self {
        let mut terms = HashMap::new();
        for term in self.iter() {
            terms
                .entry(term.modes)
                .and_modify(|c| *c += term.coeff)
                .or_insert(term.coeff);
        }
        let mut out = Self::zero();
        terms
            .iter()
            .filter(|(_, coeff)| coeff.abs() > atol)
            .for_each(|(modes, coeff)| out._append_term(*coeff, modes));
        out
    }

    fn adjoint(&self) -> Self {
        let mut coeffs = vec![];
        let mut modes = vec![];

        self.iter().for_each(|term| {
            coeffs.push(term.coeff.conj());
            modes.extend(term.modes.iter().rev());
        });

        Self {
            coeffs,
            modes,
            boundaries: self.boundaries.clone(),
            groups: self.groups.clone(),
        }
    }

    fn __iadd__(&mut self, other: &Self) {
        self.coeffs.extend_from_slice(&other.coeffs);
        self.modes.extend_from_slice(&other.modes);
        let offset = self.boundaries[self.boundaries.len() - 1];
        self.boundaries
            .extend(other.boundaries[1..].iter().map(|b| b + offset));
        self.clear_groups();
    }

    fn __imul__(&mut self, other: Complex64) {
        self.coeffs.iter_mut().for_each(|c| *c *= other);
    }

    fn __iscaled_add__(&mut self, other: &Self, factor: Complex64) {
        self.coeffs.extend(other.coeffs.iter().map(|c| c * factor));
        self.modes.extend_from_slice(&other.modes);
        let offset = self.boundaries[self.boundaries.len() - 1];
        self.boundaries
            .extend(other.boundaries[1..].iter().map(|b| b + offset));
        self.clear_groups();
    }

    fn composed(&self, other: &Self) -> Self {
        let (coeffs, modes, boundaries) = _compose(self, other);
        Self {
            coeffs,
            modes,
            boundaries,
            groups: None,
        }
    }

    fn matmul(&self, other: &Self) -> Self {
        let (coeffs, modes, boundaries) = _compose(other, self);
        Self {
            coeffs,
            modes,
            boundaries,
            groups: None,
        }
    }

    fn __iand__(&mut self, other: &Self) {
        *self = self.composed(other);
    }

    fn __imatmul__(&mut self, other: &Self) {
        *self = self.matmul(other);
    }

    fn ichop(&mut self, atol: f64) {
        let mut coeffs = vec![];
        let mut modes = vec![];
        let mut boundaries = vec![0];

        self.iter()
            .filter(|term| term.coeff.abs() > atol)
            .for_each(|term| {
                coeffs.push(term.coeff);
                modes.extend_from_slice(term.modes);
                boundaries.push(modes.len());
            });

        self.coeffs = coeffs;
        self.modes = modes;
        self.boundaries = boundaries;
        self.clear_groups();
    }

    fn iter(&self) -> impl ExactSizeIterator<Item = Self::TermView<'_>> {
        self.coeffs.iter().enumerate().map(|(i, coeff)| {
            let start = self.boundaries[i];
            let end = self.boundaries[i + 1];
            MajoranaOperatorTermView {
                coeff: *coeff,
                modes: &self.modes[start..end],
            }
        })
    }

    #[inline]
    fn coeffs(&self) -> &[Complex64] {
        &self.coeffs
    }

    fn groups(&self) -> Option<&[u32]> {
        self.groups.as_deref()
    }

    #[inline]
    fn _write_groups(&mut self, groups: Option<Vec<u32>>) {
        self.groups = groups;
    }

    fn iter_with_groups(&self) -> impl ExactSizeIterator<Item = Self::GroupTermView<'_>> {
        if let Some(groups) = &self.groups {
            return self
                .coeffs
                .iter()
                .zip(groups)
                .enumerate()
                .map(|(i, (coeff, gidx))| {
                    let start = self.boundaries[i];
                    let end = self.boundaries[i + 1];
                    MajoranaOperatorGroupTermView {
                        coeff: *coeff,
                        modes: &self.modes[start..end],
                        group: *gidx,
                    }
                });
        }
        panic!("This method can only be called when groups are present!");
    }

    fn from_terms<'a, I>(terms: I) -> Self
    where
        Self: 'a,
        I: IntoIterator<Item = Self::TermView<'a>>,
    {
        let mut out = Self::zero();
        for term in terms {
            out._append_term(term.coeff, term.modes);
        }
        out
    }

    fn from_terms_with_groups<'a, I>(terms: I) -> Self
    where
        Self: 'a,
        I: IntoIterator<Item = Self::GroupTermView<'a>>,
    {
        let mut out = Self::zero();
        let mut groups = Vec::new();
        for term in terms {
            out._append_term(term.coeff, term.modes);
            groups.push(term.group);
        }
        // One group index is pushed per appended term above, so the length check cannot fire; going
        // through the checked setter anyway keeps that a property of this loop rather than an
        // assumption spread across the file.
        out.set_groups(Some(groups))
            .expect("one group index is pushed per appended term");
        out
    }

    /// Returns the set of *fermionic modes* the operator acts upon.
    ///
    /// Majorana index `m` belongs to fermionic mode `m / 2`, so this reports `m / 2` for every
    /// stored index, consistently with [`max_mode`](OperatorTrait::max_mode) and
    /// [`relabel_modes`](OperatorTrait::relabel_modes). The Majorana indices themselves are reported
    /// by [`MajoranaOperator::get_majorana_support`].
    fn get_support(&self) -> HashSet<u32> {
        self.modes.iter().map(|&idx| idx / 2).collect()
    }

    /// Returns the largest *fermionic mode* the operator acts upon, i.e. `max_index / 2`.
    ///
    /// Majorana index `m` belongs to fermionic mode `m / 2`, so this is deliberately **not** the
    /// largest Majorana index. It is the quantity the mappers bound-check against the number of
    /// qubits, and it cannot overflow [`min_num_modes`](OperatorTrait::min_num_modes).
    fn max_mode(&self) -> Option<u32> {
        self.modes.iter().copied().max().map(|max_maj| max_maj / 2)
    }

    /// Relabels the *fermionic modes* of the operator.
    ///
    /// Mode `k` is relabeled to `permutation[k]`, which moves both of its Majorana operators
    /// together: Majorana index `2k → 2p` and `2k + 1 → 2p + 1` with `p = permutation[k]`. A
    /// permutation of individual Majorana operators that splits such a pair is not a relabeling of
    /// modes but a Bogoliubov transformation, and is deliberately not offered here.
    ///
    /// # Panics
    ///
    /// Panics if a target mode exceeds `u32::MAX / 2`, whose Majorana indices are not
    /// representable.
    fn relabel_modes(&self, permutation: Vec<u32>) -> Result<Self, CoherenceError> {
        if permutation.iter().collect::<HashSet<_>>().len() != permutation.len() {
            return Err(CoherenceError::DuplicateIndices);
        }
        // The relabeled modes are computed before anything is copied, so that the error path does
        // not first clone the entire operator only to discard it.
        let modes: Vec<u32> = self
            .modes
            .iter()
            .map(|&idx| {
                permutation
                    .get((idx / 2) as usize)
                    .map(|&mode| {
                        mode.checked_mul(2)
                            .and_then(|even| even.checked_add(idx % 2))
                            .expect("a Majorana index cannot exceed u32::MAX")
                    })
                    .ok_or(CoherenceError::IndexMapTooSmall)
            })
            .collect::<Result<_, _>>()?;
        Ok(Self {
            coeffs: self.coeffs.clone(),
            modes,
            boundaries: self.boundaries.clone(),
            // Relabeling permutes mode indices without reordering, splitting or merging terms, so
            // any grouping of those terms carries over unchanged. This is the one operation that
            // preserves `groups` rather than dropping it.
            groups: self.groups.clone(),
        })
    }
}

impl MajoranaExpansion for MajoranaOperator {
    fn majorana_monomials_into(&self, index: usize, out: &mut Vec<Monomial>) {
        // The stored mode indices already *are* Majorana generator indices.
        let generators = self.modes[self.boundaries[index]..self.boundaries[index + 1]]
            .iter()
            .map(|&generator| u64::from(generator))
            .collect();
        single_monomial(product_support(generators), out);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_zero() {
        let zero = MajoranaOperator::zero();
        assert_eq!(
            zero,
            MajoranaOperator {
                coeffs: vec![],
                modes: vec![],
                boundaries: vec![0],
                groups: None,
            }
        );
    }

    #[test]
    fn test_one() {
        let one = MajoranaOperator::one();
        assert_eq!(
            one,
            MajoranaOperator {
                coeffs: vec![Complex64::new(1.0, 0.0)],
                modes: vec![],
                boundaries: vec![0, 0],
                groups: None,
            }
        );
    }

    #[test]
    fn test_add() {
        let one = MajoranaOperator::one();
        let two = MajoranaOperator {
            coeffs: vec![Complex64::new(2.0, 0.0)],
            modes: vec![],
            boundaries: vec![0, 0],
            groups: None,
        };
        let three = one + two;
        assert_eq!(
            three,
            MajoranaOperator {
                coeffs: vec![Complex64::new(1.0, 0.0), Complex64::new(2.0, 0.0)],
                modes: vec![],
                boundaries: vec![0, 0, 0],
                groups: None,
            }
        );
    }

    #[test]
    fn test_add_assign() {
        let mut op = MajoranaOperator::one();
        let two = MajoranaOperator {
            coeffs: vec![Complex64::new(2.0, 0.0)],
            modes: vec![],
            boundaries: vec![0, 0],
            groups: None,
        };
        op += two;
        assert_eq!(
            op,
            MajoranaOperator {
                coeffs: vec![Complex64::new(1.0, 0.0), Complex64::new(2.0, 0.0)],
                modes: vec![],
                boundaries: vec![0, 0, 0],
                groups: None,
            }
        );
    }

    #[test]
    fn test_sub() {
        let one = MajoranaOperator::one();
        let two = MajoranaOperator {
            coeffs: vec![Complex64::new(2.0, 0.0)],
            modes: vec![],
            boundaries: vec![0, 0],
            groups: None,
        };
        let new_one = two - one;
        assert_eq!(
            new_one,
            MajoranaOperator {
                coeffs: vec![Complex64::new(2.0, 0.0), Complex64::new(-1.0, 0.0)],
                modes: vec![],
                boundaries: vec![0, 0, 0],
                groups: None,
            }
        );
    }

    #[test]
    fn test_sub_assign() {
        let mut op = MajoranaOperator::one();
        let two = MajoranaOperator {
            coeffs: vec![Complex64::new(2.0, 0.0)],
            modes: vec![],
            boundaries: vec![0, 0],
            groups: None,
        };
        op -= two;
        assert_eq!(
            op,
            MajoranaOperator {
                coeffs: vec![Complex64::new(1.0, 0.0), Complex64::new(-2.0, 0.0)],
                modes: vec![],
                boundaries: vec![0, 0, 0],
                groups: None,
            }
        );
    }

    #[test]
    fn test_mul() {
        let one = MajoranaOperator::one();
        let three = one * Complex64::new(3.0, 0.0);
        assert_eq!(
            three,
            MajoranaOperator {
                coeffs: vec![Complex64::new(3.0, 0.0)],
                modes: vec![],
                boundaries: vec![0, 0],
                groups: None,
            }
        );
    }

    #[test]
    fn test_rmul() {
        let one = MajoranaOperator::one();
        let three = Complex64::new(3.0, 0.0) * one;
        assert_eq!(
            three,
            MajoranaOperator {
                coeffs: vec![Complex64::new(3.0, 0.0)],
                modes: vec![],
                boundaries: vec![0, 0],
                groups: None,
            }
        );
    }

    #[test]
    fn test_mul_assign() {
        let mut op = MajoranaOperator::one();
        op *= Complex64::new(3.0, 0.0);
        assert_eq!(
            op,
            MajoranaOperator {
                coeffs: vec![Complex64::new(3.0, 0.0)],
                modes: vec![],
                boundaries: vec![0, 0],
                groups: None,
            }
        );
    }

    #[test]
    fn test_div() {
        let three = MajoranaOperator {
            coeffs: vec![Complex64::new(3.0, 0.0)],
            modes: vec![],
            boundaries: vec![0, 0],
            groups: None,
        };
        let one_half = three / Complex64::new(2.0, 0.0);
        assert_eq!(
            one_half,
            MajoranaOperator {
                coeffs: vec![Complex64::new(1.5, 0.0)],
                modes: vec![],
                boundaries: vec![0, 0],
                groups: None,
            }
        );
    }

    #[test]
    fn test_idiv() {
        let mut op = MajoranaOperator {
            coeffs: vec![Complex64::new(3.0, 0.0)],
            modes: vec![],
            boundaries: vec![0, 0],
            groups: None,
        };
        op /= Complex64::new(2.0, 0.0);
        assert_eq!(
            op,
            MajoranaOperator {
                coeffs: vec![Complex64::new(1.5, 0.0)],
                modes: vec![],
                boundaries: vec![0, 0],
                groups: None,
            }
        );
    }

    #[test]
    fn test_neg() {
        let one = MajoranaOperator::one();
        assert_eq!(
            -one,
            MajoranaOperator {
                coeffs: vec![Complex64::new(-1.0, 0.0)],
                modes: vec![],
                boundaries: vec![0, 0],
                groups: None,
            }
        );
    }

    #[test]
    fn test_and() {
        let op1 = MajoranaOperator {
            coeffs: vec![Complex64::new(2.0, 0.0), Complex64::new(3.0, 0.0)],
            modes: vec![0, 1],
            boundaries: vec![0, 0, 2],
            groups: None,
        };
        let op2 = MajoranaOperator {
            coeffs: vec![Complex64::new(1.5, 0.0), Complex64::new(4.0, 0.0)],
            modes: vec![1, 0],
            boundaries: vec![0, 0, 2],
            groups: None,
        };
        let result = op1 & op2;
        assert_eq!(
            result,
            MajoranaOperator {
                coeffs: vec![
                    Complex64::new(3.0, 0.0),
                    Complex64::new(8.0, 0.0),
                    Complex64::new(4.5, 0.0),
                    Complex64::new(12.0, 0.0),
                ],
                modes: vec![1, 0, 0, 1, 1, 0, 0, 1],
                boundaries: vec![0, 0, 2, 4, 8],
                groups: None,
            }
        );
    }

    #[test]
    fn test_and_assign() {
        let mut op1 = MajoranaOperator {
            coeffs: vec![Complex64::new(2.0, 0.0), Complex64::new(3.0, 0.0)],
            modes: vec![0, 1],
            boundaries: vec![0, 0, 2],
            groups: None,
        };
        let op2 = MajoranaOperator {
            coeffs: vec![Complex64::new(1.5, 0.0), Complex64::new(4.0, 0.0)],
            modes: vec![1, 0],
            boundaries: vec![0, 0, 2],
            groups: None,
        };
        op1 &= op2;
        assert_eq!(
            op1,
            MajoranaOperator {
                coeffs: vec![
                    Complex64::new(3.0, 0.0),
                    Complex64::new(8.0, 0.0),
                    Complex64::new(4.5, 0.0),
                    Complex64::new(12.0, 0.0),
                ],
                modes: vec![1, 0, 0, 1, 1, 0, 0, 1],
                boundaries: vec![0, 0, 2, 4, 8],
                groups: None,
            }
        );
    }

    #[test]
    fn test_matmul() {
        let op1 = MajoranaOperator {
            coeffs: vec![Complex64::new(2.0, 0.0), Complex64::new(3.0, 0.0)],
            modes: vec![0, 1],
            boundaries: vec![0, 0, 2],
            groups: None,
        };
        let op2 = MajoranaOperator {
            coeffs: vec![Complex64::new(1.5, 0.0), Complex64::new(4.0, 0.0)],
            modes: vec![1, 0],
            boundaries: vec![0, 0, 2],
            groups: None,
        };
        let result = op2.__matmul__(&op1);
        assert_eq!(
            result,
            MajoranaOperator {
                coeffs: vec![
                    Complex64::new(3.0, 0.0),
                    Complex64::new(8.0, 0.0),
                    Complex64::new(4.5, 0.0),
                    Complex64::new(12.0, 0.0),
                ],
                modes: vec![1, 0, 0, 1, 1, 0, 0, 1],
                boundaries: vec![0, 0, 2, 4, 8],
                groups: None,
            }
        );
    }

    #[test]
    fn test_matmul_assign() {
        let op1 = MajoranaOperator {
            coeffs: vec![Complex64::new(2.0, 0.0), Complex64::new(3.0, 0.0)],
            modes: vec![0, 1],
            boundaries: vec![0, 0, 2],
            groups: None,
        };
        let mut op2 = MajoranaOperator {
            coeffs: vec![Complex64::new(1.5, 0.0), Complex64::new(4.0, 0.0)],
            modes: vec![1, 0],
            boundaries: vec![0, 0, 2],
            groups: None,
        };
        op2.__imatmul__(&op1);
        assert_eq!(
            op2,
            MajoranaOperator {
                coeffs: vec![
                    Complex64::new(3.0, 0.0),
                    Complex64::new(8.0, 0.0),
                    Complex64::new(4.5, 0.0),
                    Complex64::new(12.0, 0.0),
                ],
                modes: vec![1, 0, 0, 1, 1, 0, 0, 1],
                boundaries: vec![0, 0, 2, 4, 8],
                groups: None,
            }
        );
    }

    #[test]
    fn test_pow() {
        let op = MajoranaOperator {
            coeffs: vec![Complex64::new(2.0, 0.0)],
            modes: vec![0],
            boundaries: vec![0, 1],
            groups: None,
        };
        // exponent=0
        let one = MajoranaOperator::one();
        assert_eq!(op.__pow__(0), one);

        // exponent=1
        assert_eq!(op.__pow__(1), op);

        // exponent=2
        let squared = op.__pow__(2);
        assert_eq!(
            squared,
            MajoranaOperator {
                coeffs: vec![Complex64::new(4.0, 0.0),],
                modes: vec![0, 0],
                boundaries: vec![0, 2],
                groups: None,
            }
        );
    }

    #[test]
    fn test_ichop() {
        let mut op = MajoranaOperator {
            coeffs: vec![
                Complex64::new(1e-4, 0.0),
                Complex64::new(1e-6, 0.0),
                Complex64::new(1e-8, 0.0),
            ],
            modes: vec![0, 1],
            boundaries: vec![0, 0, 1, 2],
            groups: None,
        };

        op.ichop(1e-7);

        let expected1 = MajoranaOperator {
            coeffs: vec![Complex64::new(1e-4, 0.0), Complex64::new(1e-6, 0.0)],
            modes: vec![0],
            boundaries: vec![0, 0, 1],
            groups: None,
        };

        assert_eq!(op, expected1);

        op.ichop(1e-5);

        let expected2 = MajoranaOperator {
            coeffs: vec![Complex64::new(1e-4, 0.0)],
            modes: vec![],
            boundaries: vec![0, 0],
            groups: None,
        };

        assert_eq!(op, expected2);
    }

    #[test]
    fn test_ichop_preserves_complex_coeffs() {
        let mut op = MajoranaOperator {
            coeffs: vec![
                Complex64::new(1.0, 2.0),
                Complex64::new(0.0, -3.0),
                Complex64::new(1e-8, 1e-8),
            ],
            modes: vec![0, 1],
            boundaries: vec![0, 0, 1, 2],
            groups: None,
        };

        op.ichop(1e-7);

        let expected = MajoranaOperator {
            coeffs: vec![Complex64::new(1.0, 2.0), Complex64::new(0.0, -3.0)],
            modes: vec![0],
            boundaries: vec![0, 0, 1],
            groups: None,
        };

        assert_eq!(op, expected);
    }

    #[test]
    fn test_adjoint() {
        let op1 = MajoranaOperator {
            coeffs: vec![Complex64::new(0.0, 2.0), Complex64::new(3.0, 0.0)],
            modes: vec![0, 1],
            boundaries: vec![0, 0, 2],
            groups: None,
        };
        let adj = op1.adjoint();
        assert_eq!(
            adj,
            MajoranaOperator {
                coeffs: vec![Complex64::new(0.0, -2.0), Complex64::new(3.0, 0.0)],
                modes: vec![1, 0],
                boundaries: vec![0, 0, 2],
                groups: None,
            }
        );
    }

    #[test]
    fn test_equiv() {
        let zero = MajoranaOperator::zero();
        let op = MajoranaOperator {
            coeffs: vec![Complex64::new(1e-8, 0.0)],
            modes: vec![],
            boundaries: vec![0, 0],
            groups: None,
        };
        assert!(op.equiv(&zero, 1e-6));
        assert!(!op.equiv(&zero, 1e-10));
    }

    #[test]
    fn test_normal_ordered_1() {
        let op = MajoranaOperator {
            coeffs: vec![Complex64::new(1.0, 0.0)],
            modes: vec![1, 0],
            boundaries: vec![0, 2],
            groups: None,
        };

        assert_eq!(op.normal_ordered(false, false), op);

        let expected = MajoranaOperator {
            coeffs: vec![Complex64::new(-1.0, 0.0)],
            modes: vec![0, 1],
            boundaries: vec![0, 2],
            groups: None,
        };

        assert_eq!(op.normal_ordered(true, false), expected);
    }

    #[test]
    fn test_normal_ordered_2() {
        let op = MajoranaOperator {
            coeffs: vec![Complex64::new(1.0, 0.0)],
            modes: vec![0, 1],
            boundaries: vec![0, 2],
            groups: None,
        };

        assert_eq!(op.normal_ordered(true, false), op);

        let expected = MajoranaOperator {
            coeffs: vec![Complex64::new(-1.0, 0.0)],
            modes: vec![1, 0],
            boundaries: vec![0, 2],
            groups: None,
        };

        assert_eq!(op.normal_ordered(false, false), expected);
    }

    #[test]
    fn test_normal_ordered_3() {
        let op = MajoranaOperator {
            coeffs: vec![Complex64::new(1.0, 0.0)],
            modes: vec![0, 0],
            boundaries: vec![0, 2],
            groups: None,
        };

        let expected = MajoranaOperator {
            coeffs: vec![Complex64::new(1.0, 0.0)],
            modes: vec![],
            boundaries: vec![0, 0],
            groups: None,
        };

        assert_eq!(op.normal_ordered(false, true), expected);
    }

    #[test]
    fn test_is_hermitian() {
        let op = MajoranaOperator {
            coeffs: vec![Complex64::new(0.0, 1.00001), Complex64::new(0.0, -1.0)],
            modes: vec![0, 1, 2, 3, 3, 2, 1, 0],
            boundaries: vec![0, 4, 8],
            groups: None,
        };
        assert!(op.is_hermitian(1e-4));
        assert!(!op.is_hermitian(1e-6));
    }

    #[test]
    fn test_max_rank() {
        assert_eq!(MajoranaOperator::zero().max_rank(), 0);

        assert_eq!(MajoranaOperator::one().max_rank(), 0);

        assert_eq!(
            MajoranaOperator {
                coeffs: vec![Complex64::new(1.0, 0.0)],
                modes: vec![0],
                boundaries: vec![0, 1],
                groups: None,
            }
            .max_rank(),
            1
        );

        assert_eq!(
            MajoranaOperator {
                coeffs: vec![Complex64::new(1.0, 0.0)],
                modes: vec![0, 1],
                boundaries: vec![0, 2],
                groups: None,
            }
            .max_rank(),
            2
        );
    }

    #[test]
    fn test_is_even() {
        assert!(MajoranaOperator::zero().is_even());
        assert!(MajoranaOperator::one().is_even());
        assert!(
            !MajoranaOperator {
                coeffs: vec![Complex64::new(1.0, 0.0)],
                modes: vec![0],
                boundaries: vec![0, 1],
                groups: None,
            }
            .is_even()
        );
        assert!(
            MajoranaOperator {
                coeffs: vec![Complex64::new(1.0, 0.0)],
                modes: vec![0, 1, 2, 3],
                boundaries: vec![0, 4],
                groups: None,
            }
            .is_even()
        );
    }

    #[test]
    fn test_min_num_modes() {
        let op = |modes: Vec<u32>| MajoranaOperator {
            coeffs: vec![Complex64::new(1.0, 0.0)],
            boundaries: vec![0, modes.len()],
            modes,
            groups: None,
        };

        // Majorana indices 6 and 7 both belong to fermionic mode 3
        assert_eq!(op(vec![6]).min_num_modes(), 4);
        assert_eq!(op(vec![7]).min_num_modes(), 4);
        assert_eq!(op(vec![0, 7]).max_mode(), Some(3));
        assert_eq!(op(vec![0, 7]).min_num_modes(), 4);
        assert_eq!(MajoranaOperator::zero().max_mode(), None);
        // halving first means the largest index cannot overflow
        assert_eq!(op(vec![u32::MAX]).min_num_modes(), 1 << 31);
    }

    #[test]
    fn test_get_support() {
        let op = MajoranaOperator {
            coeffs: vec![Complex64::new(1.0, 0.0), Complex64::new(1.0, 0.0)],
            modes: vec![0, 4, 1, 3, 4, 7],
            boundaries: vec![0, 2, 4],
            groups: None,
        };

        // fermionic modes: Majorana index `m` belongs to mode `m / 2`
        assert_eq!(op.get_support(), HashSet::from([0, 1, 2, 3]));
        assert_eq!(op.get_majorana_support(), HashSet::from([0, 1, 3, 4, 7]));
        assert_eq!(op.max_mode(), op.get_support().into_iter().max());
    }

    #[test]
    fn test_relabel_modes() {
        let op = MajoranaOperator {
            coeffs: vec![Complex64::new(1.0, 0.0), Complex64::new(1.0, 0.0)],
            modes: vec![0, 1, 0, 0, 2, 3],
            boundaries: vec![0, 2, 6],
            groups: None,
        };

        // mode 0 -> 2 and mode 1 -> 0: both Majorana operators of a mode move together
        let permutation = vec![2, 0];

        let relabeled = op.relabel_modes(permutation).ok();

        let expected = MajoranaOperator {
            coeffs: vec![Complex64::new(1.0, 0.0), Complex64::new(1.0, 0.0)],
            modes: vec![4, 5, 4, 4, 0, 1],
            boundaries: vec![0, 2, 6],
            groups: None,
        };

        assert_eq!(relabeled, Some(expected));
    }

    #[test]
    #[should_panic(expected = "a Majorana index cannot exceed u32::MAX")]
    fn test_relabel_modes_unrepresentable_target_panics() {
        let op = MajoranaOperator {
            coeffs: vec![Complex64::new(1.0, 0.0)],
            modes: vec![1],
            boundaries: vec![0, 1],
            groups: None,
        };

        let _ = op.relabel_modes(vec![1 << 31]);
    }

    #[test]
    fn test_relabel_modes_duplicate_err() {
        let op = MajoranaOperator {
            coeffs: vec![Complex64::new(1.0, 0.0), Complex64::new(1.0, 0.0)],
            modes: vec![0, 1, 0, 0, 2, 3],
            boundaries: vec![0, 2, 6],
            groups: None,
        };

        let permutation = vec![1, 1];

        let relabeled = op.relabel_modes(permutation);

        assert!(matches!(relabeled, Err(CoherenceError::DuplicateIndices)));
    }

    #[test]
    fn test_relabel_modes_index_too_small_err() {
        let op = MajoranaOperator {
            coeffs: vec![Complex64::new(1.0, 0.0), Complex64::new(1.0, 0.0)],
            modes: vec![0, 1, 0, 0, 2, 3],
            boundaries: vec![0, 2, 6],
            groups: None,
        };

        // one entry per fermionic mode is needed, and the operator acts on modes 0 and 1
        let permutation = vec![1];

        let relabeled = op.relabel_modes(permutation);

        assert!(matches!(relabeled, Err(CoherenceError::IndexMapTooSmall)));
    }

    #[test]
    fn test_has_and_num_groups() {
        let mut zero = MajoranaOperator::zero();

        assert!(!zero.has_groups());
        assert!(zero.num_groups().is_none());

        zero.groups = Some(vec![]);

        // an operator may track groups while holding no terms at all
        assert!(zero.has_groups());
        assert_eq!(zero.num_groups(), Some(0));

        let mut one = MajoranaOperator::one();
        one.groups = Some(vec![0]);

        assert!(one.has_groups());
        assert_eq!(one.num_groups(), Some(1));
    }

    #[test]
    fn test_split_out_groups() {
        let op = MajoranaOperator {
            coeffs: vec![
                Complex64::new(1.0, 0.0),
                Complex64::new(1.0, 0.0),
                Complex64::new(2.0, 0.0),
            ],
            modes: vec![0, 1, 1, 0, 0, 0, 1, 1],
            boundaries: vec![0, 2, 4, 8],
            groups: Some(vec![0, 0, 1]),
        };

        let expected = vec![
            MajoranaOperator {
                coeffs: vec![Complex64::new(1.0, 0.0), Complex64::new(1.0, 0.0)],
                modes: vec![0, 1, 1, 0],
                boundaries: vec![0, 2, 4],
                groups: None,
            },
            MajoranaOperator {
                coeffs: vec![Complex64::new(2.0, 0.0)],
                modes: vec![0, 0, 1, 1],
                boundaries: vec![0, 4],
                groups: None,
            },
        ];

        let groups = op.split_out_groups(None);
        assert_eq!(groups, Some(expected.clone()));

        // reversed and non-exhaustive: asserts order-preservation and partial selection.
        let selected = op.split_out_groups(Some(&[1, 0]));
        assert_eq!(
            selected,
            Some(vec![expected[1].clone(), expected[0].clone()])
        );

        // a duplicate index must be returned once per occurrence, not deduplicated.
        let duplicated = op.split_out_groups(Some(&[0, 0]));
        assert_eq!(
            duplicated,
            Some(vec![expected[0].clone(), expected[0].clone()])
        );

        // an empty request returns an empty (not `None`) result, since `groups` is present.
        let empty = op.split_out_groups(Some(&[]));
        assert_eq!(empty, Some(vec![]));
    }

    #[test]
    fn test_split_out_groups_err() {
        let op = MajoranaOperator {
            coeffs: vec![
                Complex64::new(1.0, 0.0),
                Complex64::new(1.0, 0.0),
                Complex64::new(2.0, 0.0),
            ],
            modes: vec![0, 1, 1, 0, 0, 0, 1, 1],
            boundaries: vec![0, 2, 4, 8],
            groups: None,
        };

        assert!(op.split_out_groups(None).is_none());
        assert!(op.split_out_groups(Some(&[0])).is_none());
    }

    #[test]
    #[should_panic(expected = "This method can only be called when groups are present!")]
    fn test_iter_with_groups_panics_without_groups() {
        // The documented contract is that `iter_with_groups` panics on an operator that carries no
        // group indices (see `has_groups`). `zero()` produces exactly such an operator.
        let op = MajoranaOperator::zero();
        let _ = op.iter_with_groups();
    }

    #[test]
    fn test_iter_with_groups() {
        let op = MajoranaOperator {
            coeffs: vec![
                Complex64::new(1.0, 0.0),
                Complex64::new(1.0, 0.0),
                Complex64::new(2.0, 0.0),
            ],
            modes: vec![0, 1, 1, 0, 0, 0, 1, 1],
            boundaries: vec![0, 2, 4, 8],
            groups: Some(vec![0, 0, 1]),
        };

        let terms: Vec<MajoranaOperatorGroupTermView> = op.iter_with_groups().collect();

        let expected = vec![
            MajoranaOperatorGroupTermView {
                coeff: Complex64::new(1.0, 0.0),
                modes: &[0, 1],
                group: 0,
            },
            MajoranaOperatorGroupTermView {
                coeff: Complex64::new(1.0, 0.0),
                modes: &[1, 0],
                group: 0,
            },
            MajoranaOperatorGroupTermView {
                coeff: Complex64::new(2.0, 0.0),
                modes: &[0, 0, 1, 1],
                group: 1,
            },
        ];

        assert_eq!(terms, expected);
    }

    #[test]
    fn test_iter_from_terms_round_trip() {
        let op = MajoranaOperator {
            coeffs: vec![Complex64::new(1.0, 0.0), Complex64::new(2.0, 0.0)],
            modes: vec![0, 1, 0, 0, 1, 1],
            boundaries: vec![0, 2, 6],
            groups: None,
        };

        let round_trip = MajoranaOperator::from_terms(op.iter());

        assert_eq!(round_trip, op);
    }

    #[test]
    fn test_iter_with_groups_from_terms_with_groups_round_trip() {
        let op = MajoranaOperator {
            coeffs: vec![
                Complex64::new(1.0, 0.0),
                Complex64::new(1.0, 0.0),
                Complex64::new(2.0, 0.0),
            ],
            modes: vec![0, 1, 1, 0, 0, 0, 1, 1],
            boundaries: vec![0, 2, 4, 8],
            groups: Some(vec![0, 0, 1]),
        };

        let round_trip = MajoranaOperator::from_terms_with_groups(op.iter_with_groups());

        assert_eq!(round_trip, op);
    }

    /// Two grouped, non-commuting operands for the allocation-free rewrites below.
    ///
    /// Grouped so that the tests can also assert that the out-of-place operations drop `groups`
    /// exactly where their in-place counterparts do, and non-commuting so that an operand swap
    /// cannot pass unnoticed.
    fn operand_pair() -> (MajoranaOperator, MajoranaOperator) {
        let op1 = MajoranaOperator {
            coeffs: vec![Complex64::new(2.0, -1.0), Complex64::new(3.0, 0.5)],
            modes: vec![0, 1],
            boundaries: vec![0, 1, 2],
            groups: Some(vec![0, 1]),
        };
        let op2 = MajoranaOperator {
            coeffs: vec![Complex64::new(1.5, 2.0), Complex64::new(0.0, 4.0)],
            modes: vec![1, 2],
            boundaries: vec![0, 1, 2],
            groups: Some(vec![0, 0]),
        };
        (op1, op2)
    }

    // Not redundant with `test_and`/`test_and_assign`, despite looking like it: `__and__` delegates
    // to `composed`, which is implemented separately from `__iand__` for every operator type (the
    // trait docs on `composed` explain why it is not a clone followed by `__iand__`). So this pins
    // that two independent implementations agree, which is exactly what a shared one would not need.
    #[test]
    fn test_and_matches_clone_then_and_assign() {
        let (op1, op2) = operand_pair();

        let mut expected = op1.clone();
        expected.__iand__(&op2);

        assert_eq!(op1.__and__(&op2), expected);
        assert!(!op1.__and__(&op2).has_groups());
    }

    #[test]
    fn test_matmul_matches_clone_then_matmul_assign() {
        let (op1, op2) = operand_pair();

        let mut expected = op1.clone();
        expected.__imatmul__(&op2);

        assert_eq!(op1.__matmul__(&op2), expected);
        assert!(!op1.__matmul__(&op2).has_groups());
    }

    #[test]
    fn test_sub_matches_add_of_negation() {
        let (op1, op2) = operand_pair();

        // The formulation `__sub__` used before it was fused, spelled out here so that the fused
        // version is pinned to it. Complex coefficients matter: a sign error in the real part alone
        // would survive real-only operands.
        let mut expected = op1.clone();
        expected.__iadd__(&op2.__neg__());

        assert_eq!(op1.__sub__(&op2), expected);

        let mut in_place = op1.clone();
        in_place.__isub__(&op2);
        assert_eq!(in_place, expected);
    }

    /// The out-of-place operations must not write through to either operand.
    ///
    /// `composed`/`matmul` take `&self`, so this cannot regress without a signature change, but the
    /// in-place counterparts they now back (`*self = self.composed(other)`) make the property worth
    /// stating outright.
    #[test]
    fn test_out_of_place_operations_leave_operands_untouched() {
        let (op1, op2) = operand_pair();
        let (op1_before, op2_before) = (op1.clone(), op2.clone());

        let _ = op1.__and__(&op2);
        let _ = op1.__matmul__(&op2);
        let _ = op1.__sub__(&op2);
        let _ = op1.__add__(&op2);
        let _ = op1.__neg__();
        let _ = op1.__pow__(2);
        let _ = op1.adjoint();
        let _ = op1.relabel_modes(vec![1, 0]);

        assert_eq!(op1, op1_before);
        assert_eq!(op2, op2_before);
    }

    #[test]
    fn test_relabel_modes_preserves_groups() {
        let op = MajoranaOperator {
            coeffs: vec![Complex64::new(1.0, 0.0), Complex64::new(2.0, 0.0)],
            modes: vec![0, 1, 2, 3],
            boundaries: vec![0, 2, 4],
            groups: Some(vec![0, 1]),
        };

        let relabeled = op.relabel_modes(vec![1, 0]).unwrap();

        assert_eq!(
            relabeled,
            MajoranaOperator {
                coeffs: vec![Complex64::new(1.0, 0.0), Complex64::new(2.0, 0.0)],
                modes: vec![2, 3, 0, 1],
                boundaries: vec![0, 2, 4],
                groups: Some(vec![0, 1]),
            }
        );
    }
}
