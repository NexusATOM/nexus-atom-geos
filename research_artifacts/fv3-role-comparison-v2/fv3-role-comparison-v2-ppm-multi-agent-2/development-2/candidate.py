# SPDX-License-Identifier: LGPL-3.0-or-later
# Translation of FV3 tp_core_mod xppm, yppm, and pert_ppm.
# The FV3 dynamical core is distributed under the GNU Lesser General Public
# License, version 3 or later.
"""JAX PPM reconstruction for a full normalized FV3 tile.

Along the selected axis, q and spacing contain Fortran cells -2 through n+3;
c contains faces 1 through n+1. The other axis is the independent tile axis.
"""

import numpy as np
import jax
import jax.numpy as jnp


def _standard_constraint(bl, br):
    """The iv=1 branch of pert_ppm."""
    opposite = bl * br < 0
    da1 = bl - br
    da2 = da1 * da1
    a6da = (3 * (bl + br)) * da1
    new_br = jnp.where(a6da < -da2, -2 * bl, br)
    new_bl = jnp.where(a6da > da2, -2 * br, bl)
    return jnp.where(opposite, new_bl, 0), jnp.where(opposite, new_br, 0)


def _positive_constraint(q0, bl, br, r12, quarter, one):
    """The iv=0 branch of pert_ppm."""
    a4 = -3 * (br + bl)
    da1 = br - bl
    inside = jnp.abs(da1) < -a4
    divisor = jnp.where(inside, a4, one)
    fmin = q0 + (quarter / divisor) * (da1 * da1) + a4 * r12
    change = (q0 > 0) & inside & (fmin < 0)
    both = (br > 0) & (bl > 0)
    new_br = jnp.where(both, 0, jnp.where(da1 > 0, -2 * bl, br))
    new_bl = jnp.where(both, 0, jnp.where(da1 > 0, bl, -2 * br))
    return (jnp.where(q0 <= 0, 0, jnp.where(change, new_bl, bl)),
            jnp.where(q0 <= 0, 0, jnp.where(change, new_br, br)))


def _metric_interface(q, spacing, left, half):
    """Metric-weighted interface using four consecutive cell indices."""
    h0, h1, h2, h3 = (spacing[left + k] for k in range(4))
    v0, v1, v2, v3 = (q[left + k] for k in range(4))
    first = ((2 * h1 + h0) * v1 - h1 * v0) / (h0 + h1)
    second = ((2 * h2 + h3) * v2 - h2 * v3) / (h2 + h3)
    return half * (first + second)


def _reconstruct(q, c, spacing, order, nested, grid_type, lim_fac):
    """Reconstruct with the active direction on array axis zero."""
    n = c.shape[0] - 1
    f = lambda x: jnp.asarray(x, dtype=q.dtype)
    zero, one, three = f(0), f(1), f(3)
    half, quarter = f(0.5), f(0.25)
    r3, r12 = f(1 / 3), f(1 / 12)
    cubed = not nested and grid_type < 3
    q0 = q[2:n + 4]  # Cells 0 through n+1.
    positive = c > 0
    left_q, right_q = q0[:-1], q0[1:]

    if order < 7:
        # al[k] is the face between Fortran cells k-1 and k.
        al = (f(7 / 12) * (q[1:n + 4] + q[2:n + 5]) +
              f(-1 / 12) * (q[0:n + 3] + q[3:n + 6]))
        if cubed:
            c1, c2, c3 = f(-2 / 14), f(11 / 14), f(5 / 14)
            al = al.at[0].set(c1 * q[0] + c2 * q[1] + c3 * q[2])
            al = al.at[1].set(_metric_interface(q, spacing, 1, half))
            al = al.at[2].set(c3 * q[3] + c2 * q[4] + c1 * q[5])
            al = al.at[n].set(c1 * q[n] + c2 * q[n + 1] + c3 * q[n + 2])
            al = al.at[n + 1].set(_metric_interface(q, spacing, n + 1, half))
            al = al.at[n + 2].set(c3 * q[n + 3] + c2 * q[n + 4] + c1 * q[n + 5])
        if order < 0:
            al = jnp.maximum(zero, al)

        if abs(order) == 2:
            face = al[1:n + 2]
            from_left = left_q + (one - c) * (
                face - left_q - c * (al[0:n + 1] + face - (left_q + left_q)))
            from_right = right_q + (one + c) * (
                face - right_q + c * (face + al[2:n + 3] - (right_q + right_q)))
            return jnp.where(positive, from_left, from_right)

        bl = al[:-1] - q0
        br = al[1:] - q0
        b0 = bl + br
        slope = bl - br
        magnitude = jnp.abs(b0)
        if abs(order) == 1:
            smt5 = jnp.abs(f(lim_fac) * b0) < jnp.abs(slope)
        elif abs(order) in (3, 4):
            smt5 = magnitude < jnp.abs(slope)
            smt6 = three * magnitude < jnp.abs(slope)
        elif order == 5:
            smt5 = bl * br < 0
        elif order == -5:
            smt5 = bl * br < 0
            da1 = br - bl
            a4 = -three * b0
            inside = jnp.abs(da1) < -a4
            divisor = jnp.where(inside, a4, one)
            fmin = q0 + (quarter / divisor) * (da1 * da1) + a4 * r12
            change = inside & (fmin < 0)
            new_br = jnp.where(smt5, jnp.where(da1 > 0, -2 * bl, br), zero)
            new_bl = jnp.where(smt5, jnp.where(da1 > 0, bl, -2 * br), zero)
            new_b0 = jnp.where(smt5, jnp.where(da1 > 0, -bl, -br), zero)
            bl = jnp.where(change, new_bl, bl)
            br = jnp.where(change, new_br, br)
            b0 = jnp.where(change, new_b0, b0)
        else:
            smt5 = three * magnitude < jnp.abs(slope)
            if cubed:
                edge = bl * br < 0
                smt5 = smt5.at[0:2].set(edge[0:2])
                smt5 = smt5.at[n:n + 2].set(edge[n:n + 2])

        correction_left = (one - c) * (br[:-1] - c * b0[:-1])
        correction_right = (one + c) * (bl[1:] + c * b0[1:])
        correction = jnp.where(positive, correction_left, correction_right)
        base = jnp.where(positive, left_q, right_q)
        if abs(order) == 3:
            enabled = jnp.where(positive, smt5[:-1] | smt6[1:],
                                smt6[:-1] | smt5[1:])
        elif abs(order) == 4:
            enabled = (smt5[:-1] & smt5[1:]) | smt6[:-1] | smt6[1:]
        else:
            enabled = smt5[:-1] | smt5[1:]
        return jnp.where(enabled, base + correction, base)

    # dm[k] corresponds to Fortran cell k-1.
    xt = quarter * (q[2:n + 6] - q[0:n + 4])
    center = q[1:n + 5]
    lower = jnp.minimum(jnp.minimum(q[0:n + 4], center), q[2:n + 6])
    upper = jnp.maximum(jnp.maximum(q[0:n + 4], center), q[2:n + 6])
    dm = jnp.copysign(jnp.minimum(jnp.minimum(jnp.abs(xt), upper - center),
                                  center - lower), xt)
    al = (half * (q[1:n + 4] + q[2:n + 5]) +
          r3 * (dm[0:n + 3] - dm[1:n + 4]))
    bl = al[:-1] - q0
    br = al[1:] - q0
    if cubed:
        active = ((jnp.arange(n + 2) >= 3) &
                  (jnp.arange(n + 2) <= n - 2))[:, None]
    else:
        active = jnp.ones((n + 2, 1), dtype=bool)

    if order in (8, 11):
        limit = (f(2) if order == 8 else f(1.5)) * dm[1:n + 3]
        bl_new = -jnp.copysign(jnp.minimum(jnp.abs(limit), jnp.abs(bl)), limit)
        br_new = jnp.copysign(jnp.minimum(jnp.abs(limit), jnp.abs(br)), limit)
        bl = jnp.where(active, bl_new, bl)
        br = jnp.where(active, br_new, br)
    elif order == 10:
        # dq[k] corresponds to Fortran cell k-2.
        dq = f(2) * (q[1:n + 6] - q[0:n + 5])
        flat = (jnp.abs(dm[0:n + 2]) + jnp.abs(dm[1:n + 3]) +
                jnp.abs(dm[2:n + 4])) < f(1e-25)
        steep = jnp.abs(three * (bl + br)) > jnp.abs(bl - br)
        pmp2 = dq[1:n + 3]
        lac2 = pmp2 - f(0.75) * dq[0:n + 2]
        br_limited = jnp.minimum(
            jnp.maximum(zero, jnp.maximum(pmp2, lac2)),
            jnp.maximum(br, jnp.minimum(zero, jnp.minimum(pmp2, lac2))))
        pmp1 = -dq[2:n + 4]
        lac1 = pmp1 + f(0.75) * dq[3:n + 5]
        bl_limited = jnp.minimum(
            jnp.maximum(zero, jnp.maximum(pmp1, lac1)),
            jnp.maximum(bl, jnp.minimum(zero, jnp.minimum(pmp1, lac1))))
        bl = jnp.where(active & flat, zero,
                       jnp.where(active & steep, bl_limited, bl))
        br = jnp.where(active & flat, zero,
                       jnp.where(active & steep, br_limited, br))
    elif order in (7, 12):
        a4 = -three * (bl + br)
        da1 = br - bl
        inside = jnp.abs(da1) < -a4
        divisor = jnp.where(inside, a4, one)
        fmin = q0 + (quarter / divisor) * (da1 * da1) + a4 * r12
        change = active & inside & (fmin < 0)
        ext5 = br * bl > 0
        new_br = jnp.where(ext5, zero, jnp.where(da1 > 0, -2 * bl, br))
        new_bl = jnp.where(ext5, zero, jnp.where(da1 > 0, bl, -2 * br))
        bl = jnp.where(change, new_bl, bl)
        br = jnp.where(change, new_br, br)
    elif order in (9, 13):
        new_bl, new_br = _positive_constraint(q0, bl, br, r12, quarter, one)
        bl = jnp.where(active, new_bl, bl)
        br = jnp.where(active, new_br, br)

    if cubed:
        s11, s14, s15 = f(11 / 14), f(4 / 7), f(3 / 14)
        bl = bl.at[0].set(s14 * dm[0] + s11 * (q[1] - q[2]))
        edge = _metric_interface(q, spacing, 1, half)
        edge = jnp.maximum(edge, jnp.min(q[1:5], axis=0))
        edge = jnp.minimum(edge, jnp.max(q[1:5], axis=0))
        br = br.at[0].set(edge - q[2])
        bl = bl.at[1].set(edge - q[3])
        edge = s15 * q[3] + s11 * q[4] - s14 * dm[3]
        br = br.at[1].set(edge - q[3])
        bl = bl.at[2].set(edge - q[4])
        br = br.at[2].set(al[3] - q[4])
        edge_bl, edge_br = _standard_constraint(bl[0:3], br[0:3])
        bl = bl.at[0:3].set(edge_bl)
        br = br.at[0:3].set(edge_br)

        bl = bl.at[n - 1].set(al[n - 1] - q[n + 1])
        edge = s15 * q[n + 2] + s11 * q[n + 1] + s14 * dm[n]
        br = br.at[n - 1].set(edge - q[n + 1])
        bl = bl.at[n].set(edge - q[n + 2])
        edge = _metric_interface(q, spacing, n + 1, half)
        edge = jnp.maximum(edge, jnp.min(q[n + 1:n + 5], axis=0))
        edge = jnp.minimum(edge, jnp.max(q[n + 1:n + 5], axis=0))
        br = br.at[n].set(edge - q[n + 2])
        bl = bl.at[n + 1].set(edge - q[n + 3])
        br = br.at[n + 1].set(s11 * (q[n + 4] - q[n + 3]) - s14 * dm[n + 3])
        edge_bl, edge_br = _standard_constraint(bl[n - 1:n + 2],
                                                  br[n - 1:n + 2])
        bl = bl.at[n - 1:n + 2].set(edge_bl)
        br = br.at[n - 1:n + 2].set(edge_br)

    correction_left = (one - c) * (br[:-1] - c * (bl[:-1] + br[:-1]))
    correction_right = (one + c) * (bl[1:] + c * (bl[1:] + br[1:]))
    correction = jnp.where(positive, correction_left, correction_right)
    base = jnp.where(positive, left_q, right_q)
    if order == 7:
        enabled = (bl[:-1] * br[:-1] < 0) | (bl[1:] * br[1:] < 0)
        return jnp.where(enabled, base + correction, base)
    return base + correction


def checked_compute(q, c, spacing, *, axis, order, nested, grid_type, lim_fac):
    """Return JAX CPU face values with the shape and dtype of c."""
    if isinstance(axis, (bool, np.bool_)) or not isinstance(axis, (int, np.integer)) or axis not in (0, 1):
        raise ValueError('axis must be 0 or 1')
    if isinstance(order, (bool, np.bool_)) or not isinstance(order, (int, np.integer)) or order not in tuple(range(1, 14)) + tuple(range(-6, 0)):
        raise ValueError('unsupported order')
    if not isinstance(nested, (bool, np.bool_)):
        raise TypeError('nested must be Boolean')
    if isinstance(grid_type, (bool, np.bool_)) or not isinstance(grid_type, (int, np.integer)) or grid_type not in (0, 3):
        raise ValueError('grid_type must be 0 or 3')
    if isinstance(lim_fac, (bool, np.bool_)) or not isinstance(lim_fac, (int, float, np.integer, np.floating)) or not np.isfinite(lim_fac) or lim_fac != 1.5:
        raise ValueError('lim_fac must be 1.5')

    q_np, c_np, h_np = np.asarray(q), np.asarray(c), np.asarray(spacing)
    if q_np.ndim != 2 or c_np.ndim != 2 or h_np.shape != q_np.shape:
        raise ValueError('q and c must be two-dimensional; spacing must match q')
    if (c_np.shape[axis] < 7 or
            q_np.shape[axis] != c_np.shape[axis] + 5 or
            q_np.shape[1 - axis] != c_np.shape[1 - axis]):
        raise ValueError('expected n>=6, q/spacing length n+6, and c length n+1')
    if (q_np.dtype not in (np.dtype('float32'), np.dtype('float64')) or
            c_np.dtype != q_np.dtype or h_np.dtype != q_np.dtype):
        raise TypeError('q, c, and spacing must share float32 or float64 dtype')
    if (not np.all(np.isfinite(q_np)) or
            not np.all(np.isfinite(c_np)) or
            not np.all(np.isfinite(h_np))):
        raise ValueError('inputs must be finite')
    if np.any(np.abs(c_np) > 1) or np.any(h_np <= 0):
        raise ValueError('expected |c|<=1 and positive spacing')

    cpu = jax.devices('cpu')[0]
    q_j = jnp.moveaxis(jax.device_put(q_np, cpu), axis, 0)
    c_j = jnp.moveaxis(jax.device_put(c_np, cpu), axis, 0)
    h_j = jnp.moveaxis(jax.device_put(h_np, cpu), axis, 0)
    result = _reconstruct(q_j, c_j, h_j, int(order), bool(nested),
                          int(grid_type), lim_fac)
    return jax.device_put(jnp.moveaxis(result, 0, axis), cpu)
