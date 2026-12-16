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

"""A protocol for operator types."""

from __future__ import annotations

from collections.abc import Iterable, Iterator, Sequence
from typing import Protocol, Self


class OperatorTrait(Protocol):
    """A protocol indicating all methods implemented by operator classes."""

    @classmethod
    def zero(cls) -> Self:
        """Constructs the additive identity operator."""

    @classmethod
    def one(cls) -> Self:
        """Constructs the multiplicative identity operator."""

    def __iadd__(self, other: Self) -> None:
        """Adds another operator to this one."""

    def __add__(self, other: Self) -> Self:
        """Adds two operators."""

    def __isub__(self, other: Self) -> None:
        """Subtracts another operator from this one."""

    def __sub__(self, other: Self) -> Self:
        """Subtracts two operators."""

    def __imul__(self, other: complex) -> None:
        """Multiplies this operator by a scalar."""

    def __mul__(self, other: complex) -> Self:
        """Multiplies an operator by a scalar."""

    def __itruediv__(self, other: complex) -> None:
        """Divides this operator by a scalar."""

    def __truediv__(self, other: complex) -> Self:
        """Divides an operator by a scalar."""

    def __neg__(self) -> Self:
        """Negates this operator."""

    def __iand__(self, other: Self) -> None:
        """Composes (left-multiplies) another operator onto this one."""

    def __and__(self, other: Self) -> Self:
        """Composes (left-multiplies) two operators."""

    def __imatmul__(self, other: Self) -> None:
        """Takes the dot-product (right-multiplication) of another operator onto this one."""

    def __matmul__(self, other: Self) -> Self:
        """Takes the dot-product (right-multiplication) two operators."""

    def __pow__(self, exponent: int, modulo: int | None = None) -> Self:
        """Exponentiates this operator by the integer exponent."""

    def __len__(self) -> int:
        """Returns the length of this operator."""

    def iter_terms(self) -> Iterator:
        """Iterates over the terms of this operator."""

    @classmethod
    def from_terms(cls, terms: Iterable) -> Self:
        """Constructs a new operator from an iterator (see also :meth:`.iter_terms`)."""

    def iter_terms_with_groups(self) -> Iterator:
        """Iterates over the terms of this operator with their group indices."""

    @classmethod
    def from_terms_with_groups(cls, terms: Iterable) -> Self:
        """Constructs a new operator from an iterator (see also :meth:`.iter_terms_with_groups`).

        Raises:
            ValueError: if the group indices do not form the contiguous range
                ``0, 1, ..., num_groups() - 1``.
        """

    def equiv(self, other: Self, atol: float) -> bool:
        """Checks this operator with another for equivalence up to the specified absolute tolerance."""

    def ichop(self, atol: float):
        """Trims coefficients below the absolute tolerance from this operator."""

    def simplify(self, atol: float) -> Self:
        """Simplifies the terms of this operator, discarding those below the absolute tolerance."""

    def adjoint(self) -> Self:
        """Returns the adjoint of this operator."""

    def is_hermitian(self, atol: float = 1e-8) -> bool:
        """Returns whether this operator is Hermitian.

        The check reduces the difference of this operator and its :meth:`adjoint` to a normal form
        (see :meth:`normal_ordered`) and compares the result against :meth:`zero`. It is therefore
        only as strong as the normal form that the specific operator type reduces through.

        .. note::
           A ``True`` result is always reliable. A ``False`` result is reliable only for operator
           types whose normal form is a genuine canonical form; for the others this check is
           *conservative* and can return ``False`` for an operator that is in fact Hermitian.
           Consult the specific implementation to find out which of the two applies.

        Args:
            atol: The numerical accuracy upto which coefficients are considered equal. This value
                defaults to ``1e-8``.

        Returns:
            Whether this operator is Hermitian.
        """

    def get_support(self) -> frozenset[int]:
        """Returns the set of fermionic modes which this operator acts upon.

        For Majorana operators, these are fermionic modes as well, not Majorana indices: Majorana
        index ``m`` belongs to fermionic mode ``m // 2``.
        """

    def min_num_modes(self) -> int:
        """Returns the smallest number of modes that can host this operator.

        This is one more than the largest fermionic mode which the operator acts upon (for Majorana
        operators: ``max_index // 2 + 1``), or ``0`` if the operator acts on no mode. It is not the
        number of distinct modes in :meth:`get_support`.
        """

    def relabel_modes(self, permutation: list[int]) -> Self:
        """Relabels the fermionic modes of the operator.

        Fermionic mode ``i`` is relabeled to ``permutation[i]``, so ``permutation`` needs at least
        :meth:`min_num_modes` entries. For Majorana operators, both Majorana operators of a mode
        move together.
        """

    def normal_ordered(self, *args, **kwargs) -> Self:
        """Returns the normal-ordered form of this operator.

        .. note::
           A specific implementation of this method may take additional arguments.
        """

    def get_coeffs(self) -> list[complex]:
        """Returns the term coefficients."""

    @property
    def groups(self) -> list[int] | None:
        """Returns the groups indices.

        The indices must form the contiguous range ``0, 1, ..., num_groups() - 1``: every index up
        to the largest one must be carried by at least one term. See
        :attr:`.FermionOperator.groups` for why it matters.
        """

    @groups.setter
    def groups(self, groups: list[int] | None) -> None:
        """Sets the groups indices.

        Raises:
            ValueError: if the number of group indices differs from the number of terms, or if they
                do not form the contiguous range ``0, 1, ..., num_groups() - 1``. Assigning ``None``
                to clear them is always allowed.
        """

    def has_groups(self) -> bool:
        """Returns whether this operator tracks group indices.

        This is equivalent to (but cheaper than) checking ``op.groups is not None``, because it does
        not copy the group indices out of the operator in order to inspect them.
        """

    def num_groups(self) -> int | None:
        """Returns the number of groups.

        This is the largest group index plus 1, or ``None`` if the operator tracks no groups. Since
        the group indices must be contiguous, it is also the number of distinct indices.
        """

    def non_commutation_edges(self) -> list[tuple[int, int]]:
        """Returns the pairs of terms that do not commute, i.e. this operator's clash graph."""

    def split_out_groups(self, group_indices: Sequence[int] | None = None) -> list[Self]:
        """Splits this operator into an optional list of new operators based on its :attr:`.groups`.

        .. note::
           If ``group_indices`` is omitted, every group is built, in index order. Otherwise, only
           the requested indices are built, in the given order.
        """
