# SPDX-License-Identifier: LGPL-3.0-or-later
# Derived from the supplied FV3 dynamical core tp_core_mod xppm, yppm, and
# pert_ppm routines. The original source is distributed under the GNU LGPL,
# version 3 or (at your option) any later version.
"""JAX reconstruction of FV3 PPM face values on a normalized full tile."""

import jax
import jax.numpy as jnp


def _pert_ppm(a0, left, right, iv, T):
    zero = T(0)
    if iv == 0:
        a4 = -T(3) * (right + left)
        da1 = right - left
        inside = jnp.abs(da1) < -a4
        denominator = jnp.where(inside, a4, T(1))
        fmin = a0 + T(0.25) / denominator * da1**2 + a4 * (T(1) / T(12))
        change = (a0 > zero) & inside & (fmin < zero)
        both = (right > zero) & (left > zero)
        new_right = jnp.where(both, zero, jnp.where(da1 > zero, -T(2) * left, right))
        new_left = jnp.where(both, zero, jnp.where(da1 > zero, left, -T(2) * right))
        return (jnp.where(a0 <= zero, zero, jnp.where(change, new_left, left)),
                jnp.where(a0 <= zero, zero, jnp.where(change, new_right, right)))

    da1 = left - right
    da2 = da1**2
    a6da = T(3) * (left + right) * da1
    opposite = left * right < zero
    return (jnp.where(opposite, jnp.where(a6da > da2, -T(2) * right, left), zero),
            jnp.where(opposite, jnp.where(a6da < -da2, -T(2) * left, right), zero))


def _reconstruct(q, c, spacing, n, order, nested, grid_type, lim_fac, T):
    # Cell k occupies q[k+2]; face k occupies c[k-1]. The second array
    # dimension consists of independent rows, as in the source routines.
    zero, one, two, three = T(0), T(1), T(2), T(3)
    half = T(0.5)
    r3 = one / three
    r12 = one / T(12)
    p1, p2 = T(7) / T(12), -one / T(12)
    c1, c2, c3 = -two / T(14), T(11) / T(14), T(5) / T(14)
    s11, s14, s15 = T(11) / T(14), T(4) / T(7), T(3) / T(14)
    near_zero = T(1e-25)
    cubed = (not nested) and grid_type < 3
    first = 3 if cubed else 0
    last = n - 2 if cubed else n + 1
    last_al = n - 1 if cubed else n + 2

    al = jnp.zeros_like(q)
    bl = jnp.zeros_like(q)
    br = jnp.zeros_like(q)
    dm = jnp.zeros_like(q)
    dq = jnp.zeros_like(q)
    smt5 = jnp.zeros(q.shape, dtype=jnp.bool_)
    smt6 = jnp.zeros(q.shape, dtype=jnp.bool_)

    def get(a, k):
        return a[k + 2]

    def put(a, k, value):
        return a.at[k + 2].set(value)

    def cell(k):
        return get(q, k)

    def space(k):
        return get(spacing, k)

    def boundary_face(k0, k1, k2, k3):
        first_part = ((two * space(k1) + space(k0)) * cell(k1)
                      - space(k1) * cell(k0)) / (space(k0) + space(k1))
        second_part = ((two * space(k2) + space(k3)) * cell(k2)
                       - space(k2) * cell(k3)) / (space(k2) + space(k3))
        return half * (first_part + second_part)

    if order < 7:
        for k in range(first, last_al + 1):
            al = put(al, k, p1 * (cell(k - 1) + cell(k))
                     + p2 * (cell(k - 2) + cell(k + 1)))
        if cubed:
            al = put(al, 0, c1 * cell(-2) + c2 * cell(-1) + c3 * cell(0))
            al = put(al, 1, boundary_face(-1, 0, 1, 2))
            al = put(al, 2, c3 * cell(1) + c2 * cell(2) + c1 * cell(3))
            al = put(al, n, c1 * cell(n - 2) + c2 * cell(n - 1) + c3 * cell(n))
            al = put(al, n + 1, boundary_face(n - 1, n, n + 1, n + 2))
            al = put(al, n + 2, c3 * cell(n + 1) + c2 * cell(n + 2) + c1 * cell(n + 3))
        if order < 0:
            for k in range(0, n + 3):
                al = put(al, k, jnp.maximum(zero, get(al, k)))

        if abs(order) == 2:
            faces = []
            for k in range(1, n + 2):
                courant = c[k - 1]
                upstream_left = cell(k - 1)
                upstream_right = cell(k)
                positive = upstream_left + (one - courant) * (
                    get(al, k) - upstream_left - courant *
                    (get(al, k - 1) + get(al, k) - (upstream_left + upstream_left)))
                negative = upstream_right + (one + courant) * (
                    get(al, k) - upstream_right + courant *
                    (get(al, k) + get(al, k + 1) - (upstream_right + upstream_right)))
                faces.append(jnp.where(courant > zero, positive, negative))
            return jnp.stack(faces, axis=0)

        for k in range(0, n + 2):
            left = get(al, k) - cell(k)
            right = get(al, k + 1) - cell(k)
            bl = put(bl, k, left)
            br = put(br, k, right)
            b0 = left + right
            if abs(order) == 1:
                flag = jnp.abs(lim_fac * b0) < jnp.abs(left - right)
            elif abs(order) in (3, 4):
                flag = jnp.abs(b0) < jnp.abs(left - right)
                smt6 = put(smt6, k, three * jnp.abs(b0) < jnp.abs(left - right))
            elif order in (5, -5):
                flag = left * right < zero
            else:
                flag = three * jnp.abs(b0) < jnp.abs(left - right)
            smt5 = put(smt5, k, flag)
            if order == -5:
                da1 = right - left
                a4 = -three * b0
                inside = jnp.abs(da1) < -a4
                denominator = jnp.where(inside, a4, one)
                fmin = cell(k) + T(0.25) / denominator * da1**2 + a4 * r12
                change = inside & (fmin < zero)
                new_right = jnp.where(~flag, zero,
                                      jnp.where(da1 > zero, -two * left, right))
                new_left = jnp.where(~flag, zero,
                                     jnp.where(da1 > zero, left, -two * right))
                bl = put(bl, k, jnp.where(change, new_left, left))
                br = put(br, k, jnp.where(change, new_right, right))
        if order not in (5, -5) and abs(order) not in (1, 3, 4) and cubed:
            for k in (0, 1, n, n + 1):
                smt5 = put(smt5, k, get(bl, k) * get(br, k) < zero)
    else:
        for k in range(-1, n + 3):
            slope = T(0.25) * (cell(k + 1) - cell(k - 1))
            magnitude = jnp.minimum(
                jnp.abs(slope),
                jnp.minimum(jnp.maximum(jnp.maximum(cell(k - 1), cell(k)), cell(k + 1)) - cell(k),
                            cell(k) - jnp.minimum(jnp.minimum(cell(k - 1), cell(k)), cell(k + 1))))
            dm = put(dm, k, jnp.copysign(magnitude, slope))
        for k in range(first, last + 2):
            al = put(al, k, half * (cell(k - 1) + cell(k))
                     + r3 * (get(dm, k - 1) - get(dm, k)))
        if order == 10:
            for k in range(first - 2, last + 2):
                dq = put(dq, k, two * (cell(k + 1) - cell(k)))

        for k in range(first, last + 1):
            left = get(al, k) - cell(k)
            right = get(al, k + 1) - cell(k)
            if order in (8, 11):
                xt = (two if order == 8 else T(1.5)) * get(dm, k)
                left = -jnp.copysign(jnp.minimum(jnp.abs(xt), jnp.abs(left)), xt)
                right = jnp.copysign(jnp.minimum(jnp.abs(xt), jnp.abs(right)), xt)
            elif order == 10:
                still = (jnp.abs(get(dm, k - 1)) + jnp.abs(get(dm, k))
                         + jnp.abs(get(dm, k + 1))) < near_zero
                adjust = jnp.abs(three * (left + right)) > jnp.abs(left - right)
                pmp2 = get(dq, k - 1)
                lac2 = pmp2 - T(0.75) * get(dq, k - 2)
                changed_right = jnp.minimum(jnp.maximum(jnp.maximum(zero, pmp2), lac2),
                                             jnp.maximum(right, jnp.minimum(jnp.minimum(zero, pmp2), lac2)))
                pmp1 = -get(dq, k)
                lac1 = pmp1 + T(0.75) * get(dq, k + 1)
                changed_left = jnp.minimum(jnp.maximum(jnp.maximum(zero, pmp1), lac1),
                                            jnp.maximum(left, jnp.minimum(jnp.minimum(zero, pmp1), lac1)))
                left = jnp.where(still, zero, jnp.where(adjust, changed_left, left))
                right = jnp.where(still, zero, jnp.where(adjust, changed_right, right))
            elif order in (7, 12):
                a4 = -three * (left + right)
                da1 = right - left
                inside = jnp.abs(da1) < -a4
                denominator = jnp.where(inside, a4, one)
                fmin = cell(k) + T(0.25) / denominator * da1**2 + a4 * r12
                change = inside & (fmin < zero)
                both = right * left > zero
                changed_right = jnp.where(both, zero, jnp.where(da1 > zero, -two * left, right))
                changed_left = jnp.where(both, zero, jnp.where(da1 > zero, left, -two * right))
                left = jnp.where(change, changed_left, left)
                right = jnp.where(change, changed_right, right)
            elif order in (9, 13):
                left, right = _pert_ppm(cell(k), left, right, 0, T)
            bl = put(bl, k, left)
            br = put(br, k, right)

        if cubed:
            bl = put(bl, 0, s14 * get(dm, -1) + s11 * (cell(-1) - cell(0)))
            edge = boundary_face(-1, 0, 1, 2)
            edge = jnp.maximum(edge, jnp.minimum(jnp.minimum(cell(-1), cell(0)),
                                                    jnp.minimum(cell(1), cell(2))))
            edge = jnp.minimum(edge, jnp.maximum(jnp.maximum(cell(-1), cell(0)),
                                                    jnp.maximum(cell(1), cell(2))))
            br = put(br, 0, edge - cell(0))
            bl = put(bl, 1, edge - cell(1))
            edge = s15 * cell(1) + s11 * cell(2) - s14 * get(dm, 2)
            br = put(br, 1, edge - cell(1))
            bl = put(bl, 2, edge - cell(2))
            br = put(br, 2, get(al, 3) - cell(2))
            for k in (0, 1, 2):
                left, right = _pert_ppm(cell(k), get(bl, k), get(br, k), 1, T)
                bl = put(bl, k, left)
                br = put(br, k, right)

            bl = put(bl, n - 1, get(al, n - 1) - cell(n - 1))
            edge = s15 * cell(n) + s11 * cell(n - 1) + s14 * get(dm, n - 1)
            br = put(br, n - 1, edge - cell(n - 1))
            bl = put(bl, n, edge - cell(n))
            edge = boundary_face(n - 1, n, n + 1, n + 2)
            edge = jnp.maximum(edge, jnp.minimum(jnp.minimum(cell(n - 1), cell(n)),
                                                    jnp.minimum(cell(n + 1), cell(n + 2))))
            edge = jnp.minimum(edge, jnp.maximum(jnp.maximum(cell(n - 1), cell(n)),
                                                    jnp.maximum(cell(n + 1), cell(n + 2))))
            br = put(br, n, edge - cell(n))
            bl = put(bl, n + 1, edge - cell(n + 1))
            br = put(br, n + 1, s11 * (cell(n + 2) - cell(n + 1)) - s14 * get(dm, n + 2))
            for k in (n - 1, n, n + 1):
                left, right = _pert_ppm(cell(k), get(bl, k), get(br, k), 1, T)
                bl = put(bl, k, left)
                br = put(br, k, right)

    faces = []
    for k in range(1, n + 2):
        courant = c[k - 1]
        left_cell = k - 1
        right_cell = k
        left_b0 = get(bl, left_cell) + get(br, left_cell)
        right_b0 = get(bl, right_cell) + get(br, right_cell)
        positive_base = cell(left_cell)
        negative_base = cell(right_cell)
        positive_increment = (one - courant) * (get(br, left_cell) - courant * left_b0)
        negative_increment = (one + courant) * (get(bl, right_cell) + courant * right_b0)
        if order == 7:
            use = (get(bl, left_cell) * get(br, left_cell) < zero) | (
                get(bl, right_cell) * get(br, right_cell) < zero)
        elif order < 7:
            if abs(order) == 3:
                use_positive = get(smt5, left_cell) | get(smt6, right_cell)
                use_negative = get(smt6, left_cell) | get(smt5, right_cell)
                use = jnp.where(courant > zero, use_positive, use_negative)
            elif abs(order) == 4:
                use = ((get(smt5, left_cell) & get(smt5, right_cell))
                       | get(smt6, left_cell) | get(smt6, right_cell))
            else:
                use = get(smt5, left_cell) | get(smt5, right_cell)
        else:
            use = None
        if use is not None:
            positive_increment = jnp.where(use, positive_increment, zero)
            negative_increment = jnp.where(use, negative_increment, zero)
        positive = positive_base + positive_increment
        negative = negative_base + negative_increment
        faces.append(jnp.where(courant > zero, positive, negative))
    return jnp.stack(faces, axis=0)


def checked_compute(q, c, spacing, *, axis, order, nested, grid_type, lim_fac):
    """Reconstruct faces on a normalized full tile, returning a JAX CPU array.

    Along axis, q and spacing represent cells -2 through n+3 and c represents
    faces 1 through n+1. The remaining dimension contains independent rows.
    """
    if axis not in (0, 1):
        raise ValueError('axis must be 0 or 1')
    if order not in tuple(range(1, 14)) + tuple(range(-6, 0)):
        raise ValueError('unsupported order')
    if grid_type not in (0, 3):
        raise ValueError('grid_type must be 0 or 3')

    cpu = jax.devices('cpu')[0]
    q = jax.device_put(jnp.asarray(q), cpu)
    c = jax.device_put(jnp.asarray(c), cpu)
    spacing = jax.device_put(jnp.asarray(spacing), cpu)
    if q.ndim != 2 or c.ndim != 2 or spacing.ndim != 2:
        raise ValueError('inputs must be two dimensional')
    if q.dtype not in (jnp.dtype('float32'), jnp.dtype('float64')):
        raise TypeError('inputs must use float32 or float64')
    if c.dtype != q.dtype or spacing.dtype != q.dtype:
        raise TypeError('input dtypes must agree')
    if q.shape != spacing.shape:
        raise ValueError('q and spacing must have identical shapes')
    if axis == 1:
        q, c, spacing = q.T, c.T, spacing.T
    n = c.shape[0] - 1
    if n < 6 or q.shape[0] != n + 6 or q.shape[1] != c.shape[1]:
        raise ValueError('expected q/spacing extent n+6 and c extent n+1')
    if not bool(jnp.all(jnp.abs(c) <= 1)):
        raise ValueError('Courant numbers must have magnitude at most one')
    if not bool(jnp.all(spacing > 0)):
        raise ValueError('spacing must be positive')

    # These are JAX scalars in the input precision. In particular, the source
    # literal 1.E-25 is rounded directly, rather than formed by exponentiation.
    def T(value):
        return jax.device_put(jnp.asarray(value, dtype=q.dtype), cpu)

    result = _reconstruct(q, c, spacing, n, order, bool(nested),
                          grid_type, T(lim_fac), T)
    return result if axis == 0 else result.T
