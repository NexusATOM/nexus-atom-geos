# Derived from the supplied FV3 tp_core_mod xppm, yppm, and pert_ppm.
# The FV3 source is distributed under the GNU Lesser General Public License,
# version 3 or later. This translation retains that license provenance.
"""JAX PPM reconstruction for a normalized FV3 tile."""

import jax
import jax.numpy as jnp
import numpy as np


def _reconstruct(q, c, spacing, order, nested, grid_type, lim_fac):
    # Cell coordinates are -2:n+3; face coordinates are 1:n+1.
    n = c.shape[0] - 1
    dtype = q.dtype

    def r(value):
        return jnp.asarray(value, dtype=dtype)

    def ratio(numerator, denominator):
        return r(numerator) / r(denominator)

    def s(first, last):
        return slice(first + 2, last + 3)

    def cell(array, coordinate):
        return array[coordinate + 2]

    def put(array, first, last, values):
        return array.at[s(first, last)].set(values)

    zero, one, two, three = r(0), r(1), r(2), r(3)
    half, quarter, three_quarters = r(0.5), r(0.25), r(0.75)
    r3, r12 = ratio(1, 3), ratio(1, 12)
    p1, p2 = ratio(7, 12), -ratio(1, 12)
    c1, c2, c3 = -ratio(2, 14), ratio(11, 14), ratio(5, 14)
    s11, s14, s15 = ratio(11, 14), ratio(4, 7), ratio(3, 14)
    ppm_fac, near_zero = r(1.5), r(1e-25)
    boundary = not nested and grid_type < 3
    is1 = 3 if boundary else 0
    ie3 = n - 1 if boundary else n + 2
    ie1 = n - 2 if boundary else n + 1
    mord = abs(order)
    al = jnp.zeros_like(q)
    bl = jnp.zeros_like(q)
    br = jnp.zeros_like(q)
    dm = jnp.zeros_like(q)

    def boundary_interface(left):
        if left:
            a, b = cell(spacing, 0), cell(spacing, -1)
            d, e = cell(spacing, 1), cell(spacing, 2)
            v1 = ((two * a + b) * cell(q, 0) - a * cell(q, -1)) / (b + a)
            v2 = ((two * d + e) * cell(q, 1) - d * cell(q, 2)) / (d + e)
        else:
            a, b = cell(spacing, n), cell(spacing, n - 1)
            d, e = cell(spacing, n + 1), cell(spacing, n + 2)
            v1 = ((two * a + b) * cell(q, n) - a * cell(q, n - 1)) / (b + a)
            v2 = ((two * d + e) * cell(q, n + 1) - d * cell(q, n + 2)) / (d + e)
        return half * (v1 + v2)

    def pert_positive(a0, left, right):
        a4 = -three * (right + left)
        da1 = right - left
        fmin = a0 + (quarter / a4) * (da1 ** 2) + a4 * r12
        change = (a0 > zero) & (jnp.abs(da1) < -a4) & (fmin < zero)
        flat = change & (right > zero) & (left > zero)
        new_right = jnp.where(flat, zero,
                              jnp.where(change & (da1 > zero), -two * left, right))
        new_left = jnp.where(flat, zero,
                             jnp.where(change & (da1 <= zero), -two * right, left))
        return (jnp.where(a0 > zero, new_left, zero),
                jnp.where(a0 > zero, new_right, zero))

    def pert_standard(left, right):
        extrema = left * right < zero
        da1 = left - right
        da2 = da1 ** 2
        a6da = three * (left + right) * da1
        new_right = jnp.where(a6da < -da2, -two * left, right)
        new_left = jnp.where(a6da > da2, -two * right, left)
        return jnp.where(extrema, new_left, zero), jnp.where(extrema, new_right, zero)

    if order < 7:
        al = put(al, is1, ie3,
                 p1 * (q[s(is1 - 1, ie3 - 1)] + q[s(is1, ie3)])
                 + p2 * (q[s(is1 - 2, ie3 - 2)] + q[s(is1 + 1, ie3 + 1)]))
        if boundary:
            al = put(al, 0, 0,
                     c1 * cell(q, -2) + c2 * cell(q, -1) + c3 * cell(q, 0))
            al = put(al, 1, 1, boundary_interface(True))
            al = put(al, 2, 2,
                     c3 * cell(q, 1) + c2 * cell(q, 2) + c1 * cell(q, 3))
            al = put(al, n, n,
                     c1 * cell(q, n - 2) + c2 * cell(q, n - 1) + c3 * cell(q, n))
            al = put(al, n + 1, n + 1, boundary_interface(False))
            al = put(al, n + 2, n + 2,
                     c3 * cell(q, n + 1) + c2 * cell(q, n + 2)
                     + c1 * cell(q, n + 3))
        if order < 0:
            al = put(al, 0, n + 2, jnp.maximum(zero, al[s(0, n + 2)]))

        if mord == 2:
            left_q, right_q = q[s(0, n)], q[s(1, n + 1)]
            face_al = al[s(1, n + 1)]
            positive = left_q + (one - c) * (
                face_al - left_q - c * (
                    al[s(0, n)] + face_al - (left_q + left_q)))
            negative = right_q + (one + c) * (
                face_al - right_q + c * (
                    face_al + al[s(2, n + 2)] - (right_q + right_q)))
            return jnp.where(c > zero, positive, negative)

        bl = put(bl, 0, n + 1, al[s(0, n + 1)] - q[s(0, n + 1)])
        br = put(br, 0, n + 1, al[s(1, n + 2)] - q[s(0, n + 1)])
        b0 = bl + br
        left, right = bl[s(0, n + 1)], br[s(0, n + 1)]
        curvature = b0[s(0, n + 1)]

        if mord == 1:
            smt5 = jnp.abs(lim_fac * curvature) < jnp.abs(left - right)
        elif mord == 3 or mord == 4:
            smt5 = jnp.abs(curvature) < jnp.abs(left - right)
            smt6 = three * jnp.abs(curvature) < jnp.abs(left - right)
        elif order == 5 or order == -5:
            smt5 = left * right < zero
            if order == -5:
                da1 = right - left
                a4 = -three * curvature
                fmin = q[s(0, n + 1)] + (quarter / a4) * (da1 ** 2) + a4 * r12
                change = (jnp.abs(da1) < -a4) & (fmin < zero)
                flat = change & ~smt5
                new_right = jnp.where(flat, zero,
                                      jnp.where(change & (da1 > zero),
                                                -two * left, right))
                new_left = jnp.where(flat, zero,
                                     jnp.where(change & smt5 & (da1 <= zero),
                                               -two * right, left))
                new_b0 = jnp.where(flat, zero,
                                   jnp.where(change & (da1 > zero), -left,
                                             jnp.where(change & smt5, -right,
                                                       curvature)))
                bl = put(bl, 0, n + 1, new_left)
                br = put(br, 0, n + 1, new_right)
                b0 = put(b0, 0, n + 1, new_b0)
        else:
            smt5 = three * jnp.abs(curvature) < jnp.abs(left - right)
            if boundary:
                for k in (0, 1, n, n + 1):
                    smt5 = smt5.at[k].set(cell(bl, k) * cell(br, k) < zero)

        positive_delta = (one - c) * (br[s(0, n)] - c * b0[s(0, n)])
        negative_delta = (one + c) * (bl[s(1, n + 1)] + c * b0[s(1, n + 1)])
        donor = jnp.where(c > zero, q[s(0, n)], q[s(1, n + 1)])
        delta = jnp.where(c > zero, positive_delta, negative_delta)
        if mord == 3:
            use = jnp.where(c > zero,
                            smt5[:n + 1] | smt6[1:n + 2],
                            smt6[:n + 1] | smt5[1:n + 2])
        elif mord == 4:
            use = (smt5[:n + 1] & smt5[1:n + 2]) | (
                smt6[:n + 1] | smt6[1:n + 2])
        else:
            use = smt5[:n + 1] | smt5[1:n + 2]
        return jnp.where(use, donor + delta, donor)

    # Orders 7 through 13.
    xt = quarter * (q[s(0, n + 3)] - q[s(-2, n + 1)])
    qmid = q[s(-1, n + 2)]
    qbefore, qafter = q[s(-2, n + 1)], q[s(0, n + 3)]
    upper = jnp.maximum(jnp.maximum(qbefore, qmid), qafter) - qmid
    lower = qmid - jnp.minimum(jnp.minimum(qbefore, qmid), qafter)
    dm = put(dm, -1, n + 2,
             jnp.copysign(jnp.minimum(jnp.minimum(jnp.abs(xt), upper), lower), xt))
    al = put(al, is1, ie1 + 1,
             half * (q[s(is1 - 1, ie1)] + q[s(is1, ie1 + 1)])
             + r3 * (dm[s(is1 - 1, ie1)] - dm[s(is1, ie1 + 1)]))

    qinner = q[s(is1, ie1)]
    if order == 8 or order == 11:
        factor = two if order == 8 else ppm_fac
        slope = factor * dm[s(is1, ie1)]
        left = -jnp.copysign(
            jnp.minimum(jnp.abs(slope), jnp.abs(al[s(is1, ie1)] - qinner)), slope)
        right = jnp.copysign(
            jnp.minimum(jnp.abs(slope),
                        jnp.abs(al[s(is1 + 1, ie1 + 1)] - qinner)), slope)
    elif order == 10:
        dq = jnp.zeros_like(q)
        dq_first, dq_last = is1 - 2, ie1 + 1
        dq = put(dq, dq_first, dq_last,
                 two * (q[s(dq_first + 1, dq_last + 1)]
                        - q[s(dq_first, dq_last)]))
        left = al[s(is1, ie1)] - qinner
        right = al[s(is1 + 1, ie1 + 1)] - qinner
        quiet = (jnp.abs(dm[s(is1 - 1, ie1 - 1)])
                 + jnp.abs(dm[s(is1, ie1)])
                 + jnp.abs(dm[s(is1 + 1, ie1 + 1)])) < near_zero
        bend = jnp.abs(three * (left + right)) > jnp.abs(left - right)
        pmp_2 = dq[s(is1 - 1, ie1 - 1)]
        lac_2 = pmp_2 - three_quarters * dq[s(is1 - 2, ie1 - 2)]
        right_limit = jnp.minimum(
            jnp.maximum(jnp.maximum(zero, pmp_2), lac_2),
            jnp.maximum(right, jnp.minimum(jnp.minimum(zero, pmp_2), lac_2)))
        pmp_1 = -dq[s(is1, ie1)]
        lac_1 = pmp_1 + three_quarters * dq[s(is1 + 1, ie1 + 1)]
        left_limit = jnp.minimum(
            jnp.maximum(jnp.maximum(zero, pmp_1), lac_1),
            jnp.maximum(left, jnp.minimum(jnp.minimum(zero, pmp_1), lac_1)))
        left = jnp.where(quiet, zero, jnp.where(bend, left_limit, left))
        right = jnp.where(quiet, zero, jnp.where(bend, right_limit, right))
    else:
        left = al[s(is1, ie1)] - qinner
        right = al[s(is1 + 1, ie1 + 1)] - qinner
        if order == 7 or order == 12:
            da1 = right - left
            a4 = -three * (left + right)
            ext5 = right * left > zero
            ext6 = jnp.abs(da1) < -a4
            fmin = qinner + (quarter / a4) * (da1 ** 2) + a4 * r12
            change = ext6 & (fmin < zero)
            flat = change & ext5
            old_left, old_right = left, right
            right = jnp.where(flat, zero,
                              jnp.where(change & ~ext5 & (da1 > zero),
                                        -two * old_left, old_right))
            left = jnp.where(flat, zero,
                             jnp.where(change & ~ext5 & (da1 <= zero),
                                       -two * old_right, old_left))
    if order == 9 or order == 13:
        left, right = pert_positive(qinner, left, right)
    bl = put(bl, is1, ie1, left)
    br = put(br, is1, ie1, right)

    if boundary:
        # The low physical edge supplies cells 0, 1, and 2.
        bl = put(bl, 0, 0,
                 s14 * cell(dm, -1) + s11 * (cell(q, -1) - cell(q, 0)))
        edge = boundary_interface(True)
        edge = jnp.maximum(edge,
                           jnp.minimum(jnp.minimum(cell(q, -1), cell(q, 0)),
                                       jnp.minimum(cell(q, 1), cell(q, 2))))
        edge = jnp.minimum(edge,
                           jnp.maximum(jnp.maximum(cell(q, -1), cell(q, 0)),
                                       jnp.maximum(cell(q, 1), cell(q, 2))))
        br = put(br, 0, 0, edge - cell(q, 0))
        bl = put(bl, 1, 1, edge - cell(q, 1))
        edge = s15 * cell(q, 1) + s11 * cell(q, 2) - s14 * cell(dm, 2)
        br = put(br, 1, 1, edge - cell(q, 1))
        bl = put(bl, 2, 2, edge - cell(q, 2))
        br = put(br, 2, 2, cell(al, 3) - cell(q, 2))
        left, right = pert_standard(bl[s(0, 2)], br[s(0, 2)])
        bl, br = put(bl, 0, 2, left), put(br, 0, 2, right)

        # The high physical edge supplies cells n-1, n, and n+1.
        bl = put(bl, n - 1, n - 1, cell(al, n - 1) - cell(q, n - 1))
        edge = (s15 * cell(q, n) + s11 * cell(q, n - 1)
                + s14 * cell(dm, n - 1))
        br = put(br, n - 1, n - 1, edge - cell(q, n - 1))
        bl = put(bl, n, n, edge - cell(q, n))
        edge = boundary_interface(False)
        edge = jnp.maximum(edge,
                           jnp.minimum(jnp.minimum(cell(q, n - 1), cell(q, n)),
                                       jnp.minimum(cell(q, n + 1), cell(q, n + 2))))
        edge = jnp.minimum(edge,
                           jnp.maximum(jnp.maximum(cell(q, n - 1), cell(q, n)),
                                       jnp.maximum(cell(q, n + 1), cell(q, n + 2))))
        br = put(br, n, n, edge - cell(q, n))
        bl = put(bl, n + 1, n + 1, edge - cell(q, n + 1))
        br = put(br, n + 1, n + 1,
                 s11 * (cell(q, n + 2) - cell(q, n + 1))
                 - s14 * cell(dm, n + 2))
        left, right = pert_standard(bl[s(n - 1, n + 1)],
                                    br[s(n - 1, n + 1)])
        bl = put(bl, n - 1, n + 1, left)
        br = put(br, n - 1, n + 1, right)

    positive_delta = (one - c) * (
        br[s(0, n)] - c * (bl[s(0, n)] + br[s(0, n)]))
    negative_delta = (one + c) * (
        bl[s(1, n + 1)] + c * (bl[s(1, n + 1)] + br[s(1, n + 1)]))
    donor = jnp.where(c > zero, q[s(0, n)], q[s(1, n + 1)])
    delta = jnp.where(c > zero, positive_delta, negative_delta)
    if order == 7:
        smt5 = bl[s(0, n + 1)] * br[s(0, n + 1)] < zero
        use = smt5[:n + 1] | smt5[1:n + 2]
        return jnp.where(use, donor + delta, donor)
    return donor + delta


def checked_compute(q, c, spacing, *, axis, order, nested, grid_type, lim_fac):
    """Return JAX CPU face values for a full normalized tile."""
    if axis not in (0, 1):
        raise ValueError('axis must be 0 or 1')
    if isinstance(order, (bool, np.bool_)) or not isinstance(order, (int, np.integer)):
        raise ValueError('order must be an integer')
    if order not in tuple(range(1, 14)) + tuple(range(-6, 0)):
        raise ValueError('unsupported order')
    if not isinstance(nested, (bool, np.bool_)):
        raise ValueError('nested must be boolean')
    if grid_type not in (0, 3):
        raise ValueError('grid_type must be 0 or 3')

    q_host, c_host, spacing_host = np.asarray(q), np.asarray(c), np.asarray(spacing)
    if q_host.ndim != 2 or c_host.ndim != 2 or spacing_host.ndim != 2:
        raise ValueError('q, c, and spacing must be two-dimensional')
    if q_host.shape != spacing_host.shape:
        raise ValueError('q and spacing must have the same shape')
    valid_dtypes = (np.dtype('float32'), np.dtype('float64'))
    if any(array.dtype not in valid_dtypes
           for array in (q_host, c_host, spacing_host)):
        raise TypeError('inputs must have float32 or float64 dtype')
    if q_host.dtype != c_host.dtype or spacing_host.dtype != c_host.dtype:
        raise TypeError('q, c, and spacing must have the same dtype')
    other_axis = 1 - axis
    n = q_host.shape[axis] - 6
    if n < 6 or c_host.shape[axis] != n + 1:
        raise ValueError('reconstruction axis must contain n+6 cells and n+1 faces, n>=6')
    if q_host.shape[other_axis] != c_host.shape[other_axis]:
        raise ValueError('the other dimension must agree')
    if not np.all(np.isfinite(q_host)) or not np.all(np.isfinite(c_host)):
        raise ValueError('q and c must be finite')
    if not np.all(np.isfinite(spacing_host)) or not np.all(spacing_host > 0):
        raise ValueError('spacing must be finite and positive')
    if not np.all(np.abs(c_host) <= 1):
        raise ValueError('Courant numbers must satisfy |c| <= 1')
    if not np.isfinite(lim_fac):
        raise ValueError('lim_fac must be finite')

    cpu = jax.devices('cpu')[0]
    with jax.default_device(cpu):
        jq, jc, jd = jnp.asarray(q_host), jnp.asarray(c_host), jnp.asarray(spacing_host)
        if axis == 1:
            jq, jc, jd = jq.T, jc.T, jd.T
        result = _reconstruct(jq, jc, jd, int(order), bool(nested),
                              int(grid_type), jnp.asarray(lim_fac, dtype=jq.dtype))
        return result.T if axis == 1 else result
