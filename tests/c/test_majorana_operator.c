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

#include "common.h"
#include <qiskit_fermions.h>
#include <stdint.h>
#include <stdio.h>
#include <stdnoreturn.h>

static int test_new(void) {
    uint64_t num_terms = 3;
    uint64_t num_modes = 4;
    uint32_t modes[4] = {0, 1, 2, 3};
    QkComplex64 coeffs[3] = {{1.0, 0.0}, {-1.0, 0.0}, {0.0, -1.0}};
    uint32_t boundaries[4] = {0, 0, 2, 4};
    QfMajoranaOperator *op = qf_maj_op_new(num_terms, num_modes, coeffs, modes, boundaries);

    QfMajoranaOperator *expected = qf_maj_op_zero();
    QkComplex64 coeff0 = {1.0, 0.0};
    qf_maj_op_add_term(expected, 0, NULL, &coeff0);
    uint32_t modes1[2] = {0, 1};
    QkComplex64 coeff1 = {-1.0, 0.0};
    qf_maj_op_add_term(expected, 2, modes1, &coeff1);
    uint32_t modes2[2] = {2, 3};
    QkComplex64 coeff2 = {0.0, -1.0};
    qf_maj_op_add_term(expected, 2, modes2, &coeff2);

    bool is_equal = qf_maj_op_equal(op, expected);

    qf_maj_op_free(op);
    qf_maj_op_free(expected);

    if (!is_equal) {
        return EqualityError;
    }
    return Ok;
}

static int test_getters(void) {
    uint64_t num_terms = 3;
    uint64_t num_modes = 4;
    uint32_t modes[4] = {0, 1, 2, 3};
    QkComplex64 coeffs[3] = {{1.0, 0.0}, {-1.0, 0.0}, {0.0, -1.0}};
    uint32_t boundaries[4] = {0, 0, 2, 4};
    QfMajoranaOperator *op = qf_maj_op_new(num_terms, num_modes, coeffs, modes, boundaries);

    bool passed_all = true;

    QkComplex64 *coeffs_out;
    uint64_t coeffs_len;
    qf_maj_op_get_coeffs(op, &coeffs_out, &coeffs_len);
    passed_all = passed_all && (coeffs_len == num_terms);

    for (uint64_t i = 0; i < num_terms; i++) {
        passed_all = passed_all && (coeffs_out[i].re == coeffs[i].re);
        passed_all = passed_all && (coeffs_out[i].im == coeffs[i].im);
    }

    uint32_t *modes_out;
    uint64_t modes_len;
    qf_maj_op_get_modes(op, &modes_out, &modes_len);
    passed_all = passed_all && (modes_len == num_modes);

    for (uint64_t i = 0; i < num_modes; i++) {
        passed_all = passed_all && (modes_out[i] == modes[i]);
    }

    size_t *boundaries_out;
    uint64_t boundaries_len;
    qf_maj_op_get_boundaries(op, &boundaries_out, &boundaries_len);
    passed_all = passed_all && (boundaries_len == 4);

    for (uint64_t i = 0; i < 4; i++) {
        passed_all = passed_all && (boundaries_out[i] == boundaries[i]);
    }

    qf_maj_op_free(op);

    if (!passed_all) {
        return EqualityError;
    }
    return Ok;
}

static int test_min_num_modes(void) {
    // Majorana index 5 belongs to fermionic mode 2, so three modes are needed.
    uint32_t modes[3] = {2, 0, 5};
    QkComplex64 coeffs[2] = {{1.0, 0.0}, {1.0, 0.0}};
    uint32_t boundaries[3] = {0, 2, 3};
    QfMajoranaOperator *op = qf_maj_op_new(2, 3, coeffs, modes, boundaries);

    bool passed_all = (qf_maj_op_min_num_modes(op) == 3);

    // An operator without modes needs none.
    QfMajoranaOperator *empty = qf_maj_op_zero();
    passed_all = passed_all && (qf_maj_op_min_num_modes(empty) == 0);

    qf_maj_op_free(op);
    qf_maj_op_free(empty);

    if (!passed_all) {
        return EqualityError;
    }
    return Ok;
}

static int test_get_support(void) {
    // Majorana indices 3 and 2 both belong to fermionic mode 1, and the indices are supplied out of
    // order, so the test covers de-duplication, the ascending-order guarantee and the halving.
    uint32_t modes[3] = {3, 0, 2};
    QkComplex64 coeffs[2] = {{1.0, 0.0}, {1.0, 0.0}};
    uint32_t boundaries[3] = {0, 2, 3};
    QfMajoranaOperator *op = qf_maj_op_new(2, 3, coeffs, modes, boundaries);

    bool passed_all = true;

    // fermionic modes
    uint32_t num_support = qf_maj_op_num_support(op);
    passed_all = passed_all && (num_support == 2);

    uint32_t support_out[2];
    qf_maj_op_get_support(op, support_out);

    uint32_t expected[2] = {0, 1};
    for (uint32_t i = 0; i < num_support && i < 2; i++) {
        passed_all = passed_all && (support_out[i] == expected[i]);
    }

    // Majorana indices
    uint32_t num_maj_support = qf_maj_op_num_majorana_support(op);
    passed_all = passed_all && (num_maj_support == 3);

    uint32_t maj_support_out[3];
    qf_maj_op_get_majorana_support(op, maj_support_out);

    uint32_t maj_expected[3] = {0, 2, 3};
    for (uint32_t i = 0; i < num_maj_support && i < 3; i++) {
        passed_all = passed_all && (maj_support_out[i] == maj_expected[i]);
    }

    // An operator without terms has an empty support, so the buffer is never written to.
    QfMajoranaOperator *empty = qf_maj_op_zero();
    passed_all = passed_all && (qf_maj_op_num_support(empty) == 0);
    passed_all = passed_all && (qf_maj_op_num_majorana_support(empty) == 0);

    qf_maj_op_free(op);
    qf_maj_op_free(empty);

    if (!passed_all) {
        return EqualityError;
    }
    return Ok;
}

static int test_add(void) {
    QfMajoranaOperator *zero = qf_maj_op_zero();
    QfMajoranaOperator *one = qf_maj_op_one();

    QfMajoranaOperator *op = qf_maj_op_add(zero, one);

    bool is_equal = qf_maj_op_equal(op, one);

    qf_maj_op_free(op);
    qf_maj_op_free(zero);
    qf_maj_op_free(one);

    if (!is_equal) {
        return EqualityError;
    }
    return Ok;
}

// `scaled_add` is the only subtraction the C API offers, so the -1 factor is the load-bearing
// case: it must agree with a hand-built difference.
static int test_scaled_add(void) {
    uint32_t modes_a[2] = {0, 1};
    uint32_t boundaries[2] = {0, 2};
    QkComplex64 coeff = {1.0, 0.0};
    QfMajoranaOperator *op_a = qf_maj_op_new(1, 2, &coeff, modes_a, boundaries);
    uint32_t modes_b[2] = {2, 3};
    QfMajoranaOperator *op_b = qf_maj_op_new(1, 2, &coeff, modes_b, boundaries);

    bool passed_all = true;

    // A factor of -1 subtracts, so adding the result back to `op_b` recovers `op_a`.
    QkComplex64 minus_one = {-1.0, 0.0};
    QkComplex64 plus_one_early = {1.0, 0.0};
    QfMajoranaOperator *difference = qf_maj_op_scaled_add(op_a, op_b, &minus_one);
    QfMajoranaOperator *restored = qf_maj_op_scaled_add(difference, op_b, &plus_one_early);
    QfMajoranaOperator *simplified_restored = qf_maj_op_simplify(restored, 1e-10);
    QfMajoranaOperator *simplified_a = qf_maj_op_simplify(op_a, 1e-10);
    passed_all = passed_all && qf_maj_op_equiv(simplified_restored, simplified_a, 1e-10);
    qf_maj_op_free(simplified_restored);
    qf_maj_op_free(simplified_a);

    // A factor of +1 is plain addition.
    QkComplex64 plus_one = {1.0, 0.0};
    QfMajoranaOperator *summed = qf_maj_op_scaled_add(op_a, op_b, &plus_one);
    QfMajoranaOperator *added = qf_maj_op_add(op_a, op_b);
    passed_all = passed_all && qf_maj_op_equal(summed, added);

    // Scaling by zero still appends the terms; only their coefficients vanish.
    QkComplex64 zero_factor = {0.0, 0.0};
    QfMajoranaOperator *scaled_zero = qf_maj_op_scaled_add(op_a, op_b, &zero_factor);
    passed_all = passed_all && (qf_maj_op_num_terms(scaled_zero) == qf_maj_op_num_terms(added));
    QfMajoranaOperator *chopped = qf_maj_op_simplify(scaled_zero, 1e-10);
    passed_all = passed_all && (qf_maj_op_num_terms(chopped) == qf_maj_op_num_terms(op_a));

    // Appending terms drops the grouping, exactly as `add` does.
    uint32_t groups_in[1] = {0};
    qf_maj_op_set_groups(op_a, groups_in, 1);
    QfMajoranaOperator *from_grouped = qf_maj_op_scaled_add(op_a, op_b, &plus_one);
    passed_all = passed_all && !qf_maj_op_has_groups(from_grouped);
    qf_maj_op_del_groups(op_a);

    qf_maj_op_free(op_a);
    qf_maj_op_free(op_b);
    qf_maj_op_free(difference);
    qf_maj_op_free(restored);
    qf_maj_op_free(summed);
    qf_maj_op_free(added);
    qf_maj_op_free(scaled_zero);
    qf_maj_op_free(chopped);
    qf_maj_op_free(from_grouped);

    if (!passed_all) {
        return EqualityError;
    }
    return Ok;
}

// Each in-place operation must agree with its out-of-place counterpart. The group handling is
// asserted in both directions, because the three do *not* behave alike: the two additions change
// the number of terms and therefore drop the grouping, whereas scaling the coefficients keeps it.
static int test_inplace_arithmetic(void) {
    uint32_t modes_a[2] = {0, 1};
    uint32_t boundaries[2] = {0, 2};
    QkComplex64 coeff = {1.0, 0.0};
    QfMajoranaOperator *op_a = qf_maj_op_new(1, 2, &coeff, modes_a, boundaries);
    uint32_t modes_b[2] = {2, 3};
    QfMajoranaOperator *op_b = qf_maj_op_new(1, 2, &coeff, modes_b, boundaries);
    QfMajoranaOperator *scratch = qf_maj_op_new(1, 2, &coeff, modes_a, boundaries);

    bool passed_all = true;

    // add_inplace == add
    QfMajoranaOperator *expected_sum = qf_maj_op_add(op_a, op_b);
    qf_maj_op_add_inplace(scratch, op_b);
    passed_all = passed_all && qf_maj_op_equal(scratch, expected_sum);

    // scaled_add_inplace == scaled_add
    QkComplex64 factor = {-2.0, 0.5};
    QfMajoranaOperator *expected_scaled = qf_maj_op_scaled_add(op_a, op_b, &factor);
    QfMajoranaOperator *scaled = qf_maj_op_new(1, 2, &coeff, modes_a, boundaries);
    qf_maj_op_scaled_add_inplace(scaled, op_b, &factor);
    passed_all = passed_all && qf_maj_op_equal(scaled, expected_scaled);

    // mul_inplace == mul
    QkComplex64 scalar = {0.0, 3.0};
    QfMajoranaOperator *expected_scalar = qf_maj_op_mul(op_a, &scalar);
    QfMajoranaOperator *multiplied = qf_maj_op_new(1, 2, &coeff, modes_a, boundaries);
    qf_maj_op_mul_inplace(multiplied, &scalar);
    passed_all = passed_all && qf_maj_op_equal(multiplied, expected_scalar);

    // The two appending operations drop the grouping, ...
    QfMajoranaOperator *grouped_add = qf_maj_op_new(1, 2, &coeff, modes_a, boundaries);
    uint32_t groups_in[1] = {0};
    qf_maj_op_set_groups(grouped_add, groups_in, 1);
    qf_maj_op_add_inplace(grouped_add, op_b);
    passed_all = passed_all && !qf_maj_op_has_groups(grouped_add);

    QfMajoranaOperator *grouped_scaled = qf_maj_op_new(1, 2, &coeff, modes_a, boundaries);
    qf_maj_op_set_groups(grouped_scaled, groups_in, 1);
    qf_maj_op_scaled_add_inplace(grouped_scaled, op_b, &factor);
    passed_all = passed_all && !qf_maj_op_has_groups(grouped_scaled);

    // ... while scaling the coefficients keeps it.
    QfMajoranaOperator *grouped_mul = qf_maj_op_new(1, 2, &coeff, modes_a, boundaries);
    qf_maj_op_set_groups(grouped_mul, groups_in, 1);
    qf_maj_op_mul_inplace(grouped_mul, &scalar);
    passed_all = passed_all && qf_maj_op_has_groups(grouped_mul);

    qf_maj_op_free(op_a);
    qf_maj_op_free(op_b);
    qf_maj_op_free(scratch);
    qf_maj_op_free(expected_sum);
    qf_maj_op_free(expected_scaled);
    qf_maj_op_free(scaled);
    qf_maj_op_free(expected_scalar);
    qf_maj_op_free(multiplied);
    qf_maj_op_free(grouped_add);
    qf_maj_op_free(grouped_scaled);
    qf_maj_op_free(grouped_mul);

    if (!passed_all) {
        return EqualityError;
    }
    return Ok;
}

static int test_add_term(void) {
    QfMajoranaOperator *one = qf_maj_op_one();

    QfMajoranaOperator *op = qf_maj_op_zero();
    QkComplex64 coeff = {1.0, 0.0};

    qf_maj_op_add_term(op, 0, NULL, &coeff);

    bool is_equal = qf_maj_op_equal(op, one);

    qf_maj_op_free(op);
    qf_maj_op_free(one);

    if (!is_equal) {
        return EqualityError;
    }
    return Ok;
}

static int test_equiv_pos(void) {
    QfMajoranaOperator *op = qf_maj_op_zero();
    QkComplex64 coeff = {1e-7, 0.0};

    qf_maj_op_add_term(op, 0, NULL, &coeff);

    QfMajoranaOperator *zero = qf_maj_op_zero();

    bool is_equiv = qf_maj_op_equiv(op, zero, 1e-6);

    qf_maj_op_free(op);
    qf_maj_op_free(zero);

    if (!is_equiv) {
        return EqualityError;
    }
    return Ok;
}

static int test_equiv_neg(void) {
    QfMajoranaOperator *op = qf_maj_op_zero();
    QkComplex64 coeff = {1e-7, 0.0};

    qf_maj_op_add_term(op, 0, NULL, &coeff);

    QfMajoranaOperator *zero = qf_maj_op_zero();

    bool is_not_equiv = !qf_maj_op_equiv(op, zero, 1e-8);

    qf_maj_op_free(op);
    qf_maj_op_free(zero);

    if (!is_not_equiv) {
        return EqualityError;
    }
    return Ok;
}

static int test_mul(void) {
    QfMajoranaOperator *one = qf_maj_op_one();

    QkComplex64 coeff = {2.0, 0.0};

    QfMajoranaOperator *op = qf_maj_op_mul(one, &coeff);

    QfMajoranaOperator *expected = qf_maj_op_zero();
    qf_maj_op_add_term(expected, 0, NULL, &coeff);

    bool is_equal = qf_maj_op_equal(op, expected);

    qf_maj_op_free(op);
    qf_maj_op_free(one);
    qf_maj_op_free(expected);

    if (!is_equal) {
        return EqualityError;
    }
    return Ok;
}

static int test_compose(void) {
    QfMajoranaOperator *op1 = qf_maj_op_zero();
    QkComplex64 coeff1a = {2.0, 0.0};
    qf_maj_op_add_term(op1, 0, NULL, &coeff1a);
    QkComplex64 coeff1b = {3.0, 0.0};
    uint32_t modes1b[2] = {0, 1};
    qf_maj_op_add_term(op1, 2, modes1b, &coeff1b);

    QfMajoranaOperator *op2 = qf_maj_op_zero();
    QkComplex64 coeff2a = {1.5, 0.0};
    qf_maj_op_add_term(op2, 0, NULL, &coeff2a);
    QkComplex64 coeff2b = {4.0, 0.0};
    uint32_t modes2b[2] = {1, 0};
    qf_maj_op_add_term(op2, 2, modes2b, &coeff2b);

    QfMajoranaOperator *result = qf_maj_op_compose(op1, op2);

    QfMajoranaOperator *expected = qf_maj_op_zero();
    QkComplex64 coeff_exp1 = {3.0, 0.0};
    qf_maj_op_add_term(expected, 0, NULL, &coeff_exp1);
    QkComplex64 coeff_exp2 = {8.0, 0.0};
    uint32_t modes_exp2[2] = {1, 0};
    qf_maj_op_add_term(expected, 2, modes_exp2, &coeff_exp2);
    QkComplex64 coeff_exp3 = {4.5, 0.0};
    uint32_t modes_exp3[2] = {0, 1};
    qf_maj_op_add_term(expected, 2, modes_exp3, &coeff_exp3);
    QkComplex64 coeff_exp4 = {12.0, 0.0};
    uint32_t modes_exp4[4] = {1, 0, 0, 1};
    qf_maj_op_add_term(expected, 4, modes_exp4, &coeff_exp4);

    bool is_equal = qf_maj_op_equal(result, expected);

    qf_maj_op_free(op1);
    qf_maj_op_free(op2);
    qf_maj_op_free(result);
    qf_maj_op_free(expected);

    if (!is_equal) {
        return EqualityError;
    }
    return Ok;
}

static int test_ichop(void) {
    QfMajoranaOperator *op = qf_maj_op_zero();
    QkComplex64 coeff = {1e-8, 0.0};
    qf_maj_op_add_term(op, 0, NULL, &coeff);

    qf_maj_op_ichop(op, 1e-6);

    QfMajoranaOperator *expected = qf_maj_op_zero();

    bool is_equal = qf_maj_op_equal(op, expected);

    qf_maj_op_free(op);
    qf_maj_op_free(expected);

    if (!is_equal) {
        return EqualityError;
    }
    return Ok;
}

static int test_simplify(void) {
    uint64_t num_terms = 5;
    uint64_t num_modes = 4;
    uint32_t modes[4] = {0, 0, 1, 1};
    QkComplex64 coeffs[5] = {{1e-10, 0.0}, {2.0, 0.0}, {3.0, 0.0}, {4.0, 0.0}, {-4.0, 0.0}};
    uint32_t boundaries[6] = {0, 0, 1, 2, 3, 4};
    QfMajoranaOperator *op = qf_maj_op_new(num_terms, num_modes, coeffs, modes, boundaries);

    QfMajoranaOperator *canon = qf_maj_op_simplify(op, 1e-8);

    QfMajoranaOperator *expected = qf_maj_op_zero();
    uint32_t modes_exp[1] = {0};
    QkComplex64 coeff = {5.0, 0.0};
    qf_maj_op_add_term(expected, 1, modes_exp, &coeff);

    bool is_equal = qf_maj_op_equiv(canon, expected, 1e-10);

    qf_maj_op_free(op);
    qf_maj_op_free(canon);
    qf_maj_op_free(expected);

    if (!is_equal) {
        return EqualityError;
    }
    return Ok;
}

static int test_simplify_vs_ichop(void) {
    uint64_t num_terms = 100000;
    uint64_t num_modes = 0;
    // Both arrays are heap-allocated: `boundaries` holds `num_terms + 1` entries, which at this
    // size is ~400 KB and overflows the default 1 MB stack on some platforms (notably MSVC) if
    // declared as a local array. The term count itself is load-bearing and cannot simply be
    // reduced: the test needs 100000 coefficients of 1e-5 so that they sum to exactly 1.0 while
    // each one stays below the 1e-4 chop tolerance, which is what distinguishes `simplify` from
    // `ichop` here.
    QkComplex64 *coeffs = (QkComplex64 *)malloc(num_terms * sizeof(QkComplex64));
    uint32_t *boundaries = (uint32_t *)malloc((num_terms + 1) * sizeof(uint32_t));
    for (uint64_t i = 0; i < num_terms; i++) {
        coeffs[i].re = 1e-5;
        coeffs[i].im = 0.0;
        boundaries[i] = 0;
    }
    boundaries[num_terms] = 0;
    QfMajoranaOperator *op = qf_maj_op_new(num_terms, num_modes, coeffs, NULL, boundaries);

    QfMajoranaOperator *canon = qf_maj_op_simplify(op, 1e-4);

    QfMajoranaOperator *one = qf_maj_op_one();
    bool canon_is_equal = qf_maj_op_equiv(canon, one, 1e-6);

    qf_maj_op_ichop(op, 1e-4);

    QfMajoranaOperator *zero = qf_maj_op_zero();
    bool ichop_is_equal = qf_maj_op_equiv(op, zero, 1e-6);

    free(coeffs);
    free(boundaries);
    qf_maj_op_free(op);
    qf_maj_op_free(canon);
    qf_maj_op_free(one);
    qf_maj_op_free(zero);

    bool is_equal = canon_is_equal && ichop_is_equal;

    if (!is_equal) {
        return EqualityError;
    }
    return Ok;
}

static int test_adjoint(void) {
    QfMajoranaOperator *op = qf_maj_op_zero();
    QkComplex64 coeff = {0.0, 1.0};
    qf_maj_op_add_term(op, 0, NULL, &coeff);

    QfMajoranaOperator *adjoint = qf_maj_op_adjoint(op);

    QfMajoranaOperator *expected = qf_maj_op_zero();
    QkComplex64 coeff_adj = {0.0, -1.0};
    qf_maj_op_add_term(expected, 0, NULL, &coeff_adj);

    bool is_equal = qf_maj_op_equal(adjoint, expected);

    qf_maj_op_free(op);
    qf_maj_op_free(adjoint);
    qf_maj_op_free(expected);

    if (!is_equal) {
        return EqualityError;
    }
    return Ok;
}

static int test_normal_ordered(void) {
    QfMajoranaOperator *op = qf_maj_op_zero();
    uint32_t modes[4] = {0, 2, 1, 3};
    QkComplex64 coeff = {1.0, 0.0};
    qf_maj_op_add_term(op, 4, modes, &coeff);

    QfMajoranaOperator *normal_ordered = qf_maj_op_normal_ordered(op, false, false);

    QkComplex64 coeff_minus = {-1.0, 0.0};
    QfMajoranaOperator *expected = qf_maj_op_zero();
    uint32_t modes_exp[4] = {3, 2, 1, 0};
    qf_maj_op_add_term(expected, 4, modes_exp, &coeff_minus);

    bool is_equal = qf_maj_op_equal(normal_ordered, expected);

    qf_maj_op_free(op);
    qf_maj_op_free(normal_ordered);
    qf_maj_op_free(expected);

    if (!is_equal) {
        return EqualityError;
    }
    return Ok;
}

static int test_is_hermitian(void) {
    QfMajoranaOperator *op = qf_maj_op_zero();
    uint32_t modes1[4] = {0, 1, 2, 3};
    QkComplex64 coeff1 = {0.0, 1.00001};
    qf_maj_op_add_term(op, 4, modes1, &coeff1);
    uint32_t modes2[4] = {3, 2, 1, 0};
    QkComplex64 coeff2 = {0.0, -1};
    qf_maj_op_add_term(op, 4, modes2, &coeff2);

    bool is_hermitian = qf_maj_op_is_hermitian(op, 1e-4);

    bool is_not_hermitian = qf_maj_op_is_hermitian(op, 1e-8);

    bool correct = is_hermitian && !is_not_hermitian;

    qf_maj_op_free(op);

    if (!correct) {
        return EqualityError;
    }
    return Ok;
}

static int test_max_rank(void) {
    QfMajoranaOperator *op = qf_maj_op_zero();
    uint32_t modes[4] = {0, 1, 2, 3};
    QkComplex64 coeff = {1.0, 0.0};
    qf_maj_op_add_term(op, 4, modes, &coeff);

    uint32_t max_rank = qf_maj_op_max_rank(op);

    bool correct = max_rank == 4;

    qf_maj_op_free(op);

    if (!correct) {
        return EqualityError;
    }
    return Ok;
}

static int test_is_even(void) {
    QfMajoranaOperator *op1 = qf_maj_op_zero();
    uint32_t modes1[2] = {0, 1};
    QkComplex64 coeff = {1.0, 0.0};
    qf_maj_op_add_term(op1, 2, modes1, &coeff);

    bool conserves = qf_maj_op_is_even(op1);

    QfMajoranaOperator *op2 = qf_maj_op_zero();
    uint32_t modes2[1] = {0};
    qf_maj_op_add_term(op2, 1, modes2, &coeff);

    bool not_conserves = qf_maj_op_is_even(op2);

    bool correct = conserves && !not_conserves;

    qf_maj_op_free(op1);
    qf_maj_op_free(op2);

    if (!correct) {
        return EqualityError;
    }
    return Ok;
}

static int test_len(void) {
    QfMajoranaOperator *op = qf_maj_op_zero();
    uint32_t modes[4] = {0, 1, 2, 3};
    QkComplex64 coeff = {1.0, 0.0};
    qf_maj_op_add_term(op, 4, modes, &coeff);

    size_t len = qf_maj_op_num_terms(op);

    bool correct = len == 1;

    qf_maj_op_free(op);

    if (!correct) {
        return EqualityError;
    }
    return Ok;
}

static int test_relabel_modes(void) {
    QfMajoranaOperator *op = qf_maj_op_zero();
    QkComplex64 coeff = {1.0, 0.0};
    uint32_t modes1[2] = {0, 1};
    qf_maj_op_add_term(op, 2, modes1, &coeff);
    uint32_t modes2[4] = {0, 0, 2, 3};
    qf_maj_op_add_term(op, 4, modes2, &coeff);

    // one entry per fermionic mode: mode 0 -> 2 and mode 1 -> 0
    uint32_t permutation[2] = {2, 0};

    QfExitCode exit = qf_maj_op_relabel_modes(op, 2, permutation);

    if (exit != QfExitCode_Success) {
        qf_maj_op_free(op);
        return RuntimeError;
    }

    uint64_t num_terms = 2;
    uint64_t num_modes = 6;
    uint32_t modes_exp[6] = {4, 5, 4, 4, 0, 1};
    QkComplex64 coeffs_exp[2] = {{1.0, 0.0}, {1.0, 0.0}};
    uint32_t boundaries_exp[3] = {0, 2, 6};
    QfMajoranaOperator *expected =
        qf_maj_op_new(num_terms, num_modes, coeffs_exp, modes_exp, boundaries_exp);

    bool is_equal = qf_maj_op_equal(op, expected);

    qf_maj_op_free(op);
    qf_maj_op_free(expected);

    if (!is_equal) {
        return EqualityError;
    }
    return Ok;
}

static int test_relabel_modes_duplicate_err(void) {
    QfMajoranaOperator *op = qf_maj_op_zero();
    QkComplex64 coeff = {1.0, 0.0};
    uint32_t modes1[2] = {0, 1};
    qf_maj_op_add_term(op, 2, modes1, &coeff);
    uint32_t modes2[4] = {0, 0, 2, 3};
    qf_maj_op_add_term(op, 4, modes2, &coeff);

    uint32_t permutation[2] = {1, 1};

    QfExitCode exit = qf_maj_op_relabel_modes(op, 2, permutation);

    qf_maj_op_free(op);

    return exit == QfExitCode_DuplicateIndexError ? Ok : EqualityError;
}

static int test_relabel_modes_too_small_err(void) {
    QfMajoranaOperator *op = qf_maj_op_zero();
    QkComplex64 coeff = {1.0, 0.0};
    uint32_t modes1[2] = {0, 1};
    qf_maj_op_add_term(op, 2, modes1, &coeff);
    uint32_t modes2[4] = {0, 0, 2, 3};
    qf_maj_op_add_term(op, 4, modes2, &coeff);

    // the operator acts on fermionic modes 0 and 1, so one entry is too few
    uint32_t permutation[1] = {1};

    QfExitCode exit = qf_maj_op_relabel_modes(op, 1, permutation);

    qf_maj_op_free(op);

    return exit == QfExitCode_IndexError ? Ok : EqualityError;
}

static int test_groups(void) {
    uint64_t num_terms = 4;
    uint64_t num_modes = 8;
    uint32_t modes[8] = {0, 1, 2, 3, 1, 0, 3, 2};
    QkComplex64 coeffs[4] = {{1.0, 0.0}, {1.0, 0.0}, {1.0, 0.0}, {1.0, 0.0}};
    uint32_t boundaries[5] = {0, 2, 4, 6, 8};
    QfMajoranaOperator *op = qf_maj_op_new(num_terms, num_modes, coeffs, modes, boundaries);

    bool has_no_groups = !qf_maj_op_has_groups(op);

    uint32_t groups_in[4] = {0, 1, 0, 1};

    qf_maj_op_set_groups(op, groups_in, num_terms);

    bool has_some_groups = qf_maj_op_has_groups(op);

    uint32_t num_groups = qf_maj_op_num_groups(op);

    bool correct_num_groups = num_groups == 2;

    QfMajoranaOperator *group_ops[2];

    qf_maj_op_split_out_groups(op, NULL, 0, group_ops);

    uint32_t boundaries_group[3] = {0, 2, 4};
    QkComplex64 coeffs_group[2] = {{1.0, 0.0}, {1.0, 0.0}};
    uint32_t modes_g0[4] = {0, 1, 1, 0};
    QfMajoranaOperator *group0 = qf_maj_op_new(2, 4, coeffs_group, modes_g0, boundaries_group);
    uint32_t modes_g1[4] = {2, 3, 3, 2};
    QfMajoranaOperator *group1 = qf_maj_op_new(2, 4, coeffs_group, modes_g1, boundaries_group);

    bool correct_group0 = qf_maj_op_equiv(group_ops[0], group0, 1e-10);
    bool correct_group1 = qf_maj_op_equiv(group_ops[1], group1, 1e-10);

    uint32_t group_indices[2] = {1, 1};
    QfMajoranaOperator *group_ops_indexed[2];
    qf_maj_op_split_out_groups(op, group_indices, 2, group_ops_indexed);

    bool correct_indexed0 = qf_maj_op_equiv(group_ops_indexed[0], group1, 1e-10);
    bool correct_indexed1 = qf_maj_op_equiv(group_ops_indexed[1], group1, 1e-10);

    qf_maj_op_free(group_ops_indexed[0]);
    qf_maj_op_free(group_ops_indexed[1]);

    uint32_t *groups_out;
    uint64_t groups_len;

    qf_maj_op_get_groups(op, &groups_out, &groups_len);

    bool correct_groups_len = groups_len == num_terms;
    bool correct_groups_out0 = groups_out[0] == 0;
    bool correct_groups_out1 = groups_out[1] == 1;
    bool correct_groups_out2 = groups_out[2] == 0;
    bool correct_groups_out3 = groups_out[3] == 1;

    qf_maj_op_del_groups(op);

    bool deleted_groups = !qf_maj_op_has_groups(op);

    bool passed_all = has_no_groups && has_some_groups && correct_num_groups && correct_group0 &&
                      correct_group1 && correct_indexed0 && correct_indexed1 &&
                      correct_groups_len && correct_groups_out0 && correct_groups_out1 &&
                      correct_groups_out2 && correct_groups_out3 && deleted_groups;

    qf_maj_op_free(op);
    qf_maj_op_free(group0);
    qf_maj_op_free(group1);
    qf_maj_op_free(group_ops[0]);
    qf_maj_op_free(group_ops[1]);

    if (!passed_all) {
        return EqualityError;
    }
    return Ok;
}

int test_majorana_operator(void) {
    int num_failed = 0;
    num_failed += RUN_TEST(test_new);
    num_failed += RUN_TEST(test_getters);
    num_failed += RUN_TEST(test_get_support);
    num_failed += RUN_TEST(test_min_num_modes);
    num_failed += RUN_TEST(test_add);
    num_failed += RUN_TEST(test_scaled_add);
    num_failed += RUN_TEST(test_inplace_arithmetic);
    num_failed += RUN_TEST(test_add_term);
    num_failed += RUN_TEST(test_equiv_pos);
    num_failed += RUN_TEST(test_equiv_neg);
    num_failed += RUN_TEST(test_mul);
    num_failed += RUN_TEST(test_compose);
    num_failed += RUN_TEST(test_ichop);
    num_failed += RUN_TEST(test_simplify);
    num_failed += RUN_TEST(test_simplify_vs_ichop);
    num_failed += RUN_TEST(test_adjoint);
    num_failed += RUN_TEST(test_normal_ordered);
    num_failed += RUN_TEST(test_is_hermitian);
    num_failed += RUN_TEST(test_max_rank);
    num_failed += RUN_TEST(test_is_even);
    num_failed += RUN_TEST(test_len);
    num_failed += RUN_TEST(test_relabel_modes);
    num_failed += RUN_TEST(test_relabel_modes_duplicate_err);
    num_failed += RUN_TEST(test_relabel_modes_too_small_err);
    num_failed += RUN_TEST(test_groups);

    fflush(stderr);
    fprintf(stderr, "=== Number of failed subtests: %i\n", num_failed);

    return num_failed;
}
