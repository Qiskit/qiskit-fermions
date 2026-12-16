# MajoranaOperator

### *class* MajoranaOperator(coeffs, modes, boundaries)

A Majorana fermion operator.

Bases: [`object`](https://docs.python.org/3/builtins/functions.html#object)

## Definition

This operator is defined by a linear combination of products of Majorana operators <sup>[1](#id2)</sup>, which
can be defined in terms of the standard fermionic second-quantization creation and annihilation
operators (see also [`FermionOperator`](qiskit_fermions.operators.FermionOperator.html.md#qiskit_fermions.operators.FermionOperator)):

$$
\gamma = a^\dagger + a ~~\text{and}~~ \gamma' = i(a^\dagger - a)
$$

The key property that a Majorana fermion is its own antiparticle becomes immediately apparent:

$$
\gamma_i = \gamma_i^\dagger ~~\text{and}~~ \gamma_i^2 = (\gamma_i^\dagger)^2 = 1
$$

This result in the following anti-commutation relations for $2n$ Majorana fermions:

$$
\left\{\gamma_i,\gamma_j\right\} = 2\delta_{ij}
$$

This makes the definition of the entire operator the following:

$$
\text{\texttt{MajoranaOperator}} = \sum_i c_i \bigotimes_j \hat{\gamma_j} \, ,
$$

where $c_i$ is the (complex) coefficient making up the linear combination of products of
$\gamma_j$. The index $j$ can take any value between 0 and the number of majorana
fermionic modes acted upon by the operator minus 1.

<a id="majoranaoperator-implementation"></a>

## Implementation

This class stores the terms and coefficients in multiple sparse vectors, akin to the
[compressed sparse row format](https://en.wikipedia.org/wiki/Sparse_matrix#Compressed_sparse_row_(CSR,_CRS_or_Yale_format))
commonly used for sparse matrices. More concretely, a single operator contains 4 arrays:

| `coeffs`     | A vector of complex coefficients consisting of two 64-bit floating point numbers.   |
|--------------|-------------------------------------------------------------------------------------|
| `modes`      | A vector of 32-bit integers storing the majorana mode indices acted upon.           |
| `boundaries` | A vector of integers indicating the boundaries in `modes`.                          |

The integers in `modes` index the Majorana modes, $j$. When using the convenience
function [`gamma()`](qiskit_fermions.operators.gamma.html.md#qiskit_fermions.operators.gamma), even (odd) indices are used for $\gamma$ ($\gamma'$).

#### NOTE
You can access **read-only copies** of these internal arrays via their respective methods:
[`get_coeffs()`](#qiskit_fermions.operators.MajoranaOperator.get_coeffs), [`get_modes()`](#qiskit_fermions.operators.MajoranaOperator.get_modes), and [`get_boundaries()`](#qiskit_fermions.operators.MajoranaOperator.get_boundaries).

This data structure allows for very efficient construction and manipulation of operators.
However, it implies that duplicate terms might be contained in an operator at any moment.
These must be resolved manually through the use of [`simplify()`](#qiskit_fermions.operators.MajoranaOperator.simplify).

### Construction

An operator can be constructed directly by providing the arrays outlined above:

```pycon
>>> from qiskit_fermions.operators import MajoranaOperator
>>> coeffs = [1.0, -2.0, 3.0j, -0.5j]
>>> modes = [0, 1, 0, 2, 0, 1, 2, 3]
>>> boundaries = [0, 0, 2, 4, 8]
>>> op = MajoranaOperator(coeffs, modes, boundaries)
>>> print(format(op))
  1.000000e0 +0.000000e0j * ()
 -2.000000e0 +0.000000e0j * (γ0 γ'0)
 -0.000000e0-5.000000e-1j * (γ0 γ'0 γ1 γ'1)
  0.000000e0 +3.000000e0j * (γ0 γ1)
```

For convenience, it is possible to construct an operator from a Python dictionary like so:

```pycon
>>> from qiskit_fermions.operators import gamma
>>> op = MajoranaOperator.from_dict(
...     {
...         (): 1.0,
...         (gamma(0, False), gamma(0, True)): -2.0,
...         (gamma(0, False), gamma(1, False)): 3.0j,
...         (gamma(0, False), gamma(0, True), gamma(1, False), gamma(1, True)): -0.5j,
...     }
... )
>>> print(format(op))
  1.000000e0 +0.000000e0j * ()
 -2.000000e0 +0.000000e0j * (γ0 γ'0)
 -0.000000e0-5.000000e-1j * (γ0 γ'0 γ1 γ'1)
  0.000000e0 +3.000000e0j * (γ0 γ1)
```

In this example, we have leveraged [`gamma()`](qiskit_fermions.operators.gamma.html.md#qiskit_fermions.operators.gamma) for creating the Majorana operators.

In addition, the following construction and quick helper methods are available:

### Formatting

In the examples above, the constructed operators have been printed using the output from
[`format()`](https://docs.python.org/3/builtins/functions.html#format), which results in a human-readable form of the operator.

```pycon
>>> print(format(op))
  1.000000e0 +0.000000e0j * ()
 -2.000000e0 +0.000000e0j * (γ0 γ'0)
 -0.000000e0-5.000000e-1j * (γ0 γ'0 γ1 γ'1)
  0.000000e0 +3.000000e0j * (γ0 γ1)
```

#### NOTE
The printing order of `format(op)` gets explicitly sorted before printing. As such, it
does not reflect the order of the terms inside the operator.

An alternative form can be obtained from the [`repr()`](https://docs.python.org/3/builtins/functions.html#repr) function, which results in a
Python-interpretable representation. In other words, this output can readily be copied and
pasted into a Python shell:

```pycon
>>> print(repr(op))
MajoranaOperator.from_dict({...})
```

Finally, for large operators both of these outputs might be very long and undesirable. Then, a
very simple form with minimal information can be obtained from the `str()` function:

```pycon
>>> print(str(op))
<MajoranaOperator with 4 terms>
```

### Iteration

Since the underlying data structure is implemented in Rust and has a non-trivial layout, it
cannot be iterated over directly:

```pycon
>>> list(iter(op))
Traceback (most recent call last):
  ...
TypeError: 'qiskit_fermions.operators.majorana_operator.MajoranaOperator' object is not iterable
```

Instead, this class provides custom iterators to fulfill this purpose:

```pycon
>>> list(sorted(op.iter_terms()))
[([], (1+0j)), ([0, 1], (-2+0j)), ([0, 1, 2, 3], (-0-0.5j)), ([0, 2], 3j)]
```

#### SEE ALSO
[`iter_terms()`](#qiskit_fermions.operators.MajoranaOperator.iter_terms)
: For more relevant implementation details.

The table below lists all available iterators:

### Arithmetics

The following arithmetic operations are supported:

#### Addition/Subtraction

```pycon
>>> op = MajoranaOperator.one()
>>> (op + op).simplify()
MajoranaOperator.from_dict({(): 2+0j})
>>> (op - op).simplify()
MajoranaOperator.from_dict({})
>>> op += op
>>> op.simplify()
MajoranaOperator.from_dict({(): 2+0j})
>>> op -= op
>>> op.simplify()
MajoranaOperator.from_dict({})
```

#### Scalar Multiplication/Divison

```pycon
>>> op = MajoranaOperator.one()
>>> (2 * op).simplify()
MajoranaOperator.from_dict({(): 2+0j})
>>> (op / 2).simplify()
MajoranaOperator.from_dict({(): 0.5+0j})
>>> op *= 2
>>> op.simplify()
MajoranaOperator.from_dict({(): 2+0j})
>>> op /= 2
>>> op.simplify()
MajoranaOperator.from_dict({(): 1+0j})
```

#### Operator Composition

#### NOTE
Operator composition corresponds to left-multiplication: `c = a & b` corresponds to
$C = B A$. In other words, the composition of two operators returns a resulting
operator that performs “first `a` and then `b`”.

```pycon
>>> op1 = MajoranaOperator.from_dict({(): 2.0, (gamma(0, False),): 3.0})
>>> op2 = MajoranaOperator.from_dict({(): 1.5, (gamma(0, True),): 4.0})
>>> comp = (op1 & op2).simplify()
>>> print(format(comp))
  3.000000e0 +0.000000e0j * ()
  4.500000e0 +0.000000e0j * (γ0)
  8.000000e0 +0.000000e0j * (γ'0)
  1.200000e1 +0.000000e0j * (γ'0 γ0)
>>> op2 &= op1
>>> print(format(op2.simplify()))
  3.000000e0 +0.000000e0j * ()
  4.500000e0 +0.000000e0j * (γ0)
  1.200000e1 +0.000000e0j * (γ0 γ'0)
  8.000000e0 +0.000000e0j * (γ'0)
>>> squared = (op1 ** 2).simplify()
>>> print(format(squared))
  4.000000e0 +0.000000e0j * ()
  1.200000e1 +0.000000e0j * (γ0)
  9.000000e0 +0.000000e0j * (γ0 γ0)
```

#### NOTE
For convenience, the right-multiplication is implemented by `c = a @ b` (resulting in
$C = A B$).

```pycon
>>> (op1 @ op2).equiv(op2 & op1)
True
```

#### Other Operations

In addition to the magic methods that correspond to the arithmetic operations outlined above,
the following methods are available:

#### Properties

Finally, various methods exist to check certain properties of an operator:

* <a id='id2'>**[1]**</a> [https://en.wikipedia.org/wiki/Majorana_fermion](https://en.wikipedia.org/wiki/Majorana_fermion)

### Attributes

#### groups

An optional vector of group indices for each term.

The indices must form the contiguous range `0, 1, ..., num_groups() - 1`: every index up
to the largest one must be carried by at least one term. Everything that consumes a grouping
counts its groups with [`num_groups()`](#qiskit_fermions.operators.MajoranaOperator.num_groups), so an index that no term carries is an empty group
to them. Assigning indices with a gap therefore raises a `ValueError`.

For more information refer to the [Group operator terms: use the operator structure](../guides/grouping.html.md#grouping-explanation) guide.

### Methods

#### adjoint()

Returns the Hermitian conjugate (or adjoint) of this operator.

This affects the terms and coefficients as follows:

- the actions in each term reverse their order
- the coefficients are complex conjugated

```pycon
>>> from qiskit_fermions.operators import MajoranaOperator
>>> op = MajoranaOperator.from_dict({(): -1.0j, (gamma(0, False), gamma(0, True)): 1.0})
>>> adj = op.adjoint()
>>> print(format(adj))
 -0.000000e0 +1.000000e0j * ()
  1.000000e0 -0.000000e0j * (γ'0 γ0)
```

#### equiv(other, atol=1e-08)

Checks this operator for equivalence with another operator.

Equivalence in this context means approximate equality up to the specified absolute
tolerance. To be more precise, this method returns `True`, when all the absolute values
of the coefficients in the difference `other - self` are below the specified threshold
`atol`.

#### NOTE
This is the mathematical comparison you almost always want. It differs from the `==`
operator, which tests exact equality of the *stored* terms (their coefficients, modes,
and internal term boundaries) with no tolerance and no simplification. Two
mathematically equal operators can therefore compare unequal under `==` if they are
stored differently – for example an unsimplified `a + a` versus `2 * a`, or terms
held in a different order. Use `equiv` to compare operators up to numerical tolerance.

```pycon
>>> from qiskit_fermions.operators import MajoranaOperator
>>> op = MajoranaOperator.from_dict({(): 1e-7})
>>> zero = MajoranaOperator.zero()
>>> op.equiv(zero)
False
>>> op.equiv(zero, 1e-6)
True
>>> op.equiv(zero, 1e-9)
False
```

* **Parameters:**
  * **other** – the other operator to compare with.
  * **atol** – the absolute tolerance for the comparison. This value defaults to `1e-8`.

#### *classmethod* from_dict(data)

Constructs a new operator from a dictionary.

```pycon
>>> from qiskit_fermions.operators import MajoranaOperator
>>> op = MajoranaOperator.from_dict(
...     {
...         (): 1.0-1.0j,
...         (0, 1): 2.0,
...     }
... )
>>> print(format(op))
  1.000000e0 -1.000000e0j * ()
  2.000000e0 +0.000000e0j * (γ0 γ'0)
```

* **Parameters:**
  **data** – a dictionary mapping tuples of terms to complex coefficients. Each key is a tuple
  of integers, indexing the Majorana modes. You may use [`gamma()`](qiskit_fermions.operators.gamma.html.md#qiskit_fermions.operators.gamma) to simplify
  the assignment of even and odd indices to $\gamma$ and $\gamma'$.
* **Returns:**
  A new operator.

#### *classmethod* from_terms(terms)

Constructs a new operator from an iterator of terms (see also [`iter_terms()`](#qiskit_fermions.operators.MajoranaOperator.iter_terms)).

```pycon
>>> from qiskit_fermions.operators import MajoranaOperator
>>> op = MajoranaOperator.from_dict({(): 2.0, (0,): 1.0, (1,): -1.0j})
>>> op.equiv(MajoranaOperator.from_terms(op.iter_terms()))
True
```

* **Parameters:**
  **terms** – an iterator of terms as produced by [`iter_terms()`](#qiskit_fermions.operators.MajoranaOperator.iter_terms).
* **Returns:**
  A new operator.

#### *classmethod* from_terms_with_groups(terms)

Constructs a new operator from an iterator of terms with groups (see also
[`iter_terms_with_groups()`](#qiskit_fermions.operators.MajoranaOperator.iter_terms_with_groups)).

The group indices must be contiguous, as described for [`groups`](#qiskit_fermions.operators.MajoranaOperator.groups).

```pycon
>>> from qiskit_fermions.operators import MajoranaOperator
>>> op = MajoranaOperator([2.0, 1.0, -1.0j], [0, 1], [0, 0, 1, 2])
>>> op.groups = [0, 1, 1]
>>> reconstructed = MajoranaOperator.from_terms_with_groups(op.iter_terms_with_groups())
>>> op.equiv(reconstructed) and op.groups == reconstructed.groups
True
```

* **Parameters:**
  **terms** – an iterator of terms as produced by [`iter_terms_with_groups()`](#qiskit_fermions.operators.MajoranaOperator.iter_terms_with_groups).
* **Returns:**
  A new operator.
* **Raises:**
  [**ValueError**](https://docs.python.org/3/builtins/exceptions.html#ValueError) – if the group indices do not form the contiguous range
      `0, 1, ..., num_groups() - 1`.

#### get_boundaries()

Returns a read-only list of the indices indicating the boundaries between operator terms.

#### NOTE
This method returns a **copy** of the internal data.

#### SEE ALSO
The explanation of the internal data structure,
[here](#majoranaoperator-implementation).

```pycon
>>> from qiskit_fermions.operators import MajoranaOperator
>>> op = MajoranaOperator.one()
>>> op += MajoranaOperator.from_dict({(0, 1): 1.0})
>>> op.get_boundaries()
[0, 0, 2]
```

* **Returns:**
  A list of the operator’s terms boundaries.

#### get_coeffs()

Returns a read-only list of the operator’s coefficients.

#### NOTE
This method returns a *copy* of the internal data.

#### SEE ALSO
The explanation of the internal data structure,
[here](#majoranaoperator-implementation).

```pycon
>>> from qiskit_fermions.operators import MajoranaOperator
>>> op = MajoranaOperator.one()
>>> op += -1j * MajoranaOperator.one()
>>> op.get_coeffs()
[(1+0j), -1j]
```

* **Returns:**
  A list of the operator’s coefficients.

#### get_majorana_support()

Returns the set of Majorana indices which this operator acts upon.

Unlike [`get_support()`](#qiskit_fermions.operators.MajoranaOperator.get_support), which reports fermionic modes, this reports the Majorana
indices themselves.

```pycon
>>> from qiskit_fermions.operators import MajoranaOperator
>>> op = MajoranaOperator.from_dict(
...     {
...         (0, 4): 1,
...         (1, 3, 4, 7): 1,
...     }
... )
>>> assert op.get_majorana_support() == {0, 1, 3, 4, 7}
```

* **Returns:**
  The set of Majorana indices which this operator acts upon.

#### get_modes()

Returns a read-only list of the operator’s acted-upon mode indices.

#### NOTE
This method returns a **copy** of the internal data.

#### SEE ALSO
The explanation of the internal data structure,
[here](#majoranaoperator-implementation).

```pycon
>>> from qiskit_fermions.operators import MajoranaOperator
>>> op = MajoranaOperator.one()
>>> op += MajoranaOperator.from_dict({(0, 1): 1.0})
>>> op.get_modes()
[0, 1]
```

* **Returns:**
  A list of the operator’s modes.

#### get_support()

Returns the set of fermionic modes which this operator acts upon.

Majorana index `m` belongs to fermionic mode `m // 2`, so this reports fermionic modes
(consistently with [`min_num_modes()`](#qiskit_fermions.operators.MajoranaOperator.min_num_modes) and [`relabel_modes()`](#qiskit_fermions.operators.MajoranaOperator.relabel_modes)), not Majorana indices.
Use [`get_majorana_support()`](#qiskit_fermions.operators.MajoranaOperator.get_majorana_support) for the Majorana indices themselves.

```pycon
>>> from qiskit_fermions.operators import MajoranaOperator
>>> op = MajoranaOperator.from_dict(
...     {
...         (0, 4): 1,
...         (1, 3, 4, 7): 1,
...     }
... )
>>> assert op.get_support() == {0, 1, 2, 3}
```

* **Returns:**
  The set of fermionic modes which this operator acts upon.

#### has_groups()

Returns whether this operator tracks group indices.

This is equivalent to (but cheaper than) checking `op.groups is not None`, because it does
not copy the group indices out of the operator in order to inspect them.

#### NOTE
This returns `True` even when [`groups`](#qiskit_fermions.operators.MajoranaOperator.groups) is an empty list, which is the state of a
grouped operator that holds no terms.

```pycon
>>> from qiskit_fermions.operators import MajoranaOperator
>>> op = MajoranaOperator(
...     [1.0, 2.0, -1.0, -2.0],
...     [0, 1, 2, 3, 1, 0, 3, 2],
...     [0, 2, 4, 6, 8],
... )
>>> op.has_groups()
False
>>> op.groups = [0, 1, 0, 1]
>>> op.has_groups()
True
```

* **Returns:**
  Whether [`groups`](#qiskit_fermions.operators.MajoranaOperator.groups) is set on this operator.

#### ichop(atol=1e-08)

Removes terms whose coefficient magnitude lies below the provided threshold.

This method modifies the operator *in place* and returns `None`.

#### CAUTION
This method truncates coefficients greedily! If the acted upon operator may contain
separate coefficients for duplicate terms consider calling [`simplify()`](#qiskit_fermions.operators.MajoranaOperator.simplify) instead!

```pycon
>>> from qiskit_fermions.operators import MajoranaOperator
>>> op = MajoranaOperator.from_dict({(): 1e-4, (0,): 1e-6, (1,): 1e-10})
>>> print(format(op))
  1.000000e-4 +0.000000e0j * ()
  1.000000e-6 +0.000000e0j * (γ0)
 1.000000e-10 +0.000000e0j * (γ'0)
>>> op.ichop()
>>> print(format(op))
  1.000000e-4 +0.000000e0j * ()
  1.000000e-6 +0.000000e0j * (γ0)
>>> op.ichop(1e-5)
>>> print(format(op))
  1.000000e-4 +0.000000e0j * ()
```

* **Parameters:**
  **atol** – the absolute tolerance for the cutoff. This value defaults to `1e-8`.

#### is_even()

Returns whether this operator is even.

#### NOTE
An operator is considered even when all of its terms contain an even number of actions.

```pycon
>>> from qiskit_fermions.operators import MajoranaOperator
>>> op = MajoranaOperator.from_dict({(0, 1): 1})
>>> op.is_even()
True
>>> op = MajoranaOperator.from_dict({(0,): 1})
>>> op.is_even()
False
```

* **Returns:**
  Whether this operator is even.

#### is_hermitian(atol=1e-08)

Returns whether this operator is Hermitian.

#### NOTE
This check is implemented using [`equiv()`](#qiskit_fermions.operators.MajoranaOperator.equiv) on the [`normal_ordered()`](#qiskit_fermions.operators.MajoranaOperator.normal_ordered) difference
of `self` and its [`adjoint()`](#qiskit_fermions.operators.MajoranaOperator.adjoint) and [`zero()`](#qiskit_fermions.operators.MajoranaOperator.zero).

```pycon
>>> from qiskit_fermions.operators import MajoranaOperator
>>> op = MajoranaOperator.from_dict({
...     (0, 1, 2, 3): 1.00001j,
...     (3, 2, 1, 0): -1j,
... })
>>> op.is_hermitian()
False
>>> op.is_hermitian(1e-4)
True
```

* **Parameters:**
  **atol** – The numerical accuracy upto which coefficients are considered equal. This value
  defaults to `1e-8`.
* **Returns:**
  Whether this operator is Hermitian.

#### iter_terms()

An iterator over the operator’s terms.

#### WARNING
Mutating the iteration items does **not** affect the underlying operator data.

```pycon
>>> from qiskit_fermions.operators import MajoranaOperator
>>> op = MajoranaOperator.from_dict({(): 2.0, (0,): 1.0, (1,): -1.0j})
>>> list(sorted(op.iter_terms()))
[([], (2+0j)), ([0], (1+0j)), ([1], (-0-1j))]
```

#### iter_terms_with_groups()

An iterator over the operator’s terms with their associated group index.

#### WARNING
Mutating the iteration items does **not** affect the underlying operator data.

```pycon
>>> from qiskit_fermions.operators import MajoranaOperator
>>> op = MajoranaOperator([2.0, 1.0, -1.0j], [0, 1], [0, 0, 1, 2])
>>> op.groups = [0, 1, 1]
>>> list(op.iter_terms_with_groups())
[([], (2+0j), 0), ([0], (1+0j), 1), ([1], (-0-1j), 1)]
```

#### max_rank()

Returns the maximum rank of the terms in this operator.

#### NOTE
The length of the longest term can depend on the operator’s form which means that (for
example) operator simplification or normal-ordering can result in a different maximum
rank.

```pycon
>>> from qiskit_fermions.operators import MajoranaOperator
>>> op = MajoranaOperator.from_dict({(0, 1, 2, 3): 1})
>>> op.max_rank()
4
```

* **Returns:**
  The maximum rank of this operator.

#### min_num_modes()

Returns the smallest number of fermionic modes that can host this operator.

Majorana index `m` belongs to fermionic mode `m // 2`, so this is `max_index // 2 + 1`
and counts fermionic modes (which is what determines, for example, the number of qubits a
mapping requires), not Majorana indices.

```pycon
>>> from qiskit_fermions.operators import MajoranaOperator
>>> op = MajoranaOperator.from_dict(
...     {
...         (0, 4): 1,
...         (1, 3, 4, 7): 1,
...     }
... )
>>> op.min_num_modes()
4
>>> MajoranaOperator.zero().min_num_modes()
0
```

* **Returns:**
  The smallest number of fermionic modes, or `0` if the operator acts on no mode.

#### non_commutation_edges()

Return the pairs of terms that do **not** commute, i.e. this operator’s *clash graph*.

Each pair is reported once as `(i, j)` with `i < j`, in ascending order, indexing into this
operator’s current term order. This is the fermionic counterpart of
[`noncommutation_graph()`](https://quantum.cloud.ibm.com/docs/api/qiskit/qiskit.quantum_info.PauliList#noncommutation_graph), one level up the stack: the
relation is read off the fermionic algebra rather than off a qubit mapping, so it holds
independently of which mapper is applied afterwards.

Commutation relates two whole terms, so this is an all-to-all comparison over the terms,
independent of how many generators any one of them multiplies together.

A term whose coefficient is exactly zero commutes with every other term, so it never has an
edge. Every other term counts as written, so call [`simplify()`](#qiskit_fermions.operators.MajoranaOperator.simplify) first: it removes
near-zero terms and merges duplicates, either of which would otherwise inflate the graph. It
can also reorder the terms, so compute the edges on its result.

The list holds one pair per clash, so it grows quadratically with the number of terms. To
group a large operator, use [`group_terms_by_non_commutation()`](qiskit_fermions.operators.terms.group_terms_by_non_commutation.html.md#qiskit_fermions.operators.terms.group_terms_by_non_commutation), which never builds it.

* **Returns:**
  The clashing index pairs, sorted ascending.
* **Raises:**
  [**ValueError**](https://docs.python.org/3/builtins/exceptions.html#ValueError) – if the operator has more than $2^{32}$ terms, which its 32-bit term
      indices cannot address.

#### NOTE
Indices refer to the operator’s *current* term order, which is not preserved across every
transformation. Build the operator from its sparse arrays, or apply
[`canonical_order()`](qiskit_fermions.operators.terms.canonical_order.html.md#qiskit_fermions.operators.terms.canonical_order) first, when the result has to be reproducible.

### Examples

Build a graph from the edges with any graph library, for example `rustworkx`:

```pycon
>>> import rustworkx as rx
>>> from qiskit_fermions.operators import MajoranaOperator
>>>
>>> # built from the sparse arrays rather than a dictionary, because only the former
>>> # fixes the term order that the indices below refer to
>>> op = MajoranaOperator([1.0, 1.0, 1.0], [0, 1, 1, 2, 3, 4], [0, 2, 4, 6])
>>> edges = op.non_commutation_edges()
>>> edges
[(0, 1)]
>>> graph = rx.PyGraph()
>>> _ = graph.add_nodes_from(range(len(op)))
>>> _ = graph.add_edges_from_no_data(edges)
```

Terms 0 and 1 clash; term 2 is disjoint from both and stays isolated.

#### normal_ordered(ascending=False, reduce=True)

Returns an equivalent operator with normal ordered terms.

The normal order of an operator term is defined such that all actions are ordered by
lexicographically. Whether they ascend or descend depends on the value of the `ascending`
parameter. With the convention set forth by [`gamma()`](qiskit_fermions.operators.gamma.html.md#qiskit_fermions.operators.gamma) to place $\gamma$
($\gamma'$) on even (odd) indices, this results in the following example (for the
default, `ascending=False`):
`[\gamma(1, True), \gamma(1, False), \gamma(0, True), \gamma(0, False)] = [3, 2, 1, 0]`.

```pycon
>>> from qiskit_fermions.operators import MajoranaOperator
>>> op = MajoranaOperator.from_dict({(gamma(0, False), gamma(0, True), gamma(0, False)): 1})
>>> print(format(op.normal_ordered(reduce=False)))
 -1.000000e0 +0.000000e0j * (γ'0 γ0 γ0)
>>> print(format(op.normal_ordered(reduce=True)))
 -1.000000e0 +0.000000e0j * (γ'0)
```

* **Parameters:**
  * **ascending** – whether indices should ascend or descend.
  * **reduce** – whether to reduce each term to its minimal form by removing actions that square
    to the identity. See also the example above.
* **Returns:**
  An equivalent but normal-ordered operator.

#### num_groups()

Returns the number of groups.

If [`groups`](#qiskit_fermions.operators.MajoranaOperator.groups) is `None`, this function also returns `None`. Otherwise, it will
return the number of groups which is defined to be the largest occurring group index plus
1. Since the group indices must be contiguous (see [`groups`](#qiskit_fermions.operators.MajoranaOperator.groups)), this is also the number
of distinct indices, and the index to give the next group.

```pycon
>>> from qiskit_fermions.operators import MajoranaOperator
>>> op = MajoranaOperator(
...     [1.0, 2.0, -1.0, -2.0],
...     [0, 1, 2, 3, 1, 0, 3, 2],
...     [0, 2, 4, 6, 8],
... )
>>> op.groups = [0, 1, 0, 1]
>>> op.num_groups()
2
```

* **Returns:**
  The largest group index in [`groups`](#qiskit_fermions.operators.MajoranaOperator.groups) plus 1.

#### *classmethod* one()

Constructs the multiplicative identity operator.

Composing the operator that is constructed by this method with another one has no effect.

```pycon
>>> from qiskit_fermions.operators import MajoranaOperator
>>> op = MajoranaOperator.from_dict({(): 2.0})
>>> one = MajoranaOperator.one()
>>> op & one == op
True
```

#### relabel_modes(permutation)

Returns a new operator with relabeled fermionic modes.

The permutation acts on fermionic modes, not on Majorana indices: relabeling mode `k` to
`p` moves both of its Majorana operators together, sending $\gamma_k$ to
$\gamma_p$ and $\gamma'_k$ to $\gamma'_p$ (that is, Majorana index `2k`
to `2p` and `2k + 1` to `2p + 1`). A permutation of individual Majorana operators that
splits such a pair is not a relabeling of modes but a Bogoliubov transformation, which this
method does not perform.

```pycon
>>> from qiskit_fermions.operators import MajoranaOperator
>>> op = MajoranaOperator.from_dict({
...     (0, 1): 1,
...     (0, 1, 2, 3): 1,
... })
>>> permutation = [2, 0]
>>> relabeled = op.relabel_modes(permutation)
>>> print(format(relabeled))
  1.000000e0 +0.000000e0j * (γ2 γ'2)
  1.000000e0 +0.000000e0j * (γ2 γ'2 γ0 γ'0)
```

* **Parameters:**
  **permutation** – the index permutation list. Fermionic mode `i` is relabeled to
  `permutation[i]`, so the list must contain no duplicate entries and must be long
  enough to index every fermionic mode the operator acts upon (its length must be at
  least [`min_num_modes()`](#qiskit_fermions.operators.MajoranaOperator.min_num_modes)).
* **Returns:**
  A new operator with its modes relabeled.
* **Raises:**
  [**ValueError**](https://docs.python.org/3/builtins/exceptions.html#ValueError) – if `permutation` contains duplicate entries, or is too short to relabel
      some fermionic mode the operator acts upon.

#### simplify(atol=1e-08)

Returns an equivalent but simplified operator.

The simplification process first sums all coefficients that belong to equal terms and then
only retains those whose total coefficient exceeds the specified tolerance (just like
[`ichop()`](#qiskit_fermions.operators.MajoranaOperator.ichop)).

When an operator has been arithmetically manipulated or constructed in a way that does not
guarantee unique terms, this method should be called before applying any method that
filters numerically small coefficients to avoid loss of information. See the example below
which showcases how [`ichop()`](#qiskit_fermions.operators.MajoranaOperator.ichop) can truncate terms that sum to a total coefficient
magnitude which should not be truncated:

```pycon
>>> from qiskit_fermions.operators import MajoranaOperator
>>> coeffs = [1e-5] * int(1e5)
>>> boundaries = [0] + [0] * int(1e5)
>>> op = MajoranaOperator(coeffs, [], boundaries)
>>> canon = op.simplify(1e-4)
>>> assert canon.equiv(op.one(), 1e-6)
>>> op.ichop(1e-4)
>>> assert op.equiv(op.zero(), 1e-6)
```

* **Parameters:**
  **atol** – the absolute tolerance for the cutoff. This value defaults to `1e-8`.
* **Returns:**
  An equivalent but simplified operator.

#### split_out_groups(group_indices=None)

Splits this operator into an optional list of new operators based on [`groups`](#qiskit_fermions.operators.MajoranaOperator.groups).

If [`groups`](#qiskit_fermions.operators.MajoranaOperator.groups) is `None`, this function also returns `None`. Otherwise, if
`group_indices` is `None` (the default), it returns a list of one new operator for
every group index in [`groups`](#qiskit_fermions.operators.MajoranaOperator.groups), in index order. If `group_indices` is given, only
the requested indices are built, in the given order: this avoids the cost of constructing
operators for groups that are never used, which is especially beneficial when only a small
number of groups out of a much larger total are needed, e.g. when subsampling groups for a
randomized product formula. A duplicate index in `group_indices` is returned once per
occurrence.

```pycon
>>> from qiskit_fermions.operators import MajoranaOperator
>>> op = MajoranaOperator(
...     [1.0, 2.0, -1.0, -2.0],
...     [0, 1, 2, 3, 1, 0, 3, 2],
...     [0, 2, 4, 6, 8],
... )
>>> print(op.split_out_groups())
None
>>> op.groups = [0, 1, 0, 1]
>>> groups = op.split_out_groups()
>>> for g in groups:
...     print(list(sorted(g.iter_terms())))
[([0, 1], (1+0j)), ([1, 0], (-1+0j))]
[([2, 3], (2+0j)), ([3, 2], (-2+0j))]
>>> groups = op.split_out_groups(group_indices=[1])
>>> for g in groups:
...     print(list(sorted(g.iter_terms())))
[([2, 3], (2+0j)), ([3, 2], (-2+0j))]
```

* **Parameters:**
  **group_indices** – the group indices for which to build operators, in the desired output
  order. When omitted, every group is built, in index order.
* **Returns:**
  An optional vector of one new operator for each requested group index.

#### *classmethod* zero()

Constructs the additive identity operator.

Adding the operator that is constructed by this method to another one has no effect.

```pycon
>>> from qiskit_fermions.operators import MajoranaOperator
>>> op = MajoranaOperator.from_dict({(): 2.0})
>>> zero = MajoranaOperator.zero()
>>> op + zero == op
True
```

### Protocol Methods

#### *static* \_anti_commutator_(op_a, op_b)

#### *static* \_commutator_(op_a, op_b)

#### *static* \_double_commutator_(op_a, op_b, op_c, sign)

#### \_fermion_operator_()

Converts this operator into a [`FermionOperator`](qiskit_fermions.operators.FermionOperator.html.md#qiskit_fermions.operators.FermionOperator).

This implements the [`SupportsFermionOperator`](qiskit_fermions.protocols.SupportsFermionOperator.html.md#qiskit_fermions.protocols.SupportsFermionOperator) protocol by delegating to
[`majorana_to_fermion()`](qiskit_fermions.mappers.library.majorana_to_fermion.html.md#qiskit_fermions.mappers.library.majorana_to_fermion).
