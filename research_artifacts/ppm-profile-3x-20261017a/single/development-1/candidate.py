# SPDX-License-Identifier: LGPL-3.0-or-later
# Translation of FV3 tp_core_mod xppm, yppm, and pert_ppm.
# FV3 is distributed under the GNU Lesser General Public License,
# version 3 or, at your option, any later version.
"""JAX PPM face reconstruction on a normalized FV3 tile.

Along the reconstruction axis, q and spacing represent Fortran indices
-2:n+3, while c and the result represent faces 1:n+1.
"""

from functools import partial

import jax
import jax.numpy as jnp
import numpy as np


def _constant(value, dtype):
    # Unsuffixed Fortran REAL parameters are rounded to default REAL first.
    return jnp.asarray(value, dtype=jnp.float32).astype(dtype)


def _pert_ppm(q, bl, br, iv, dtype):
    if iv == 0:
        a4 = -3.0 * (br + bl)
        da1 = br - bl
        inside = jnp.abs(da1) < -a4
        divisor = jnp.where(inside, a4, jnp.ones_like(a4))
        fmin = q + 0.25 / divisor * (da1 * da1) + a4 * _constant(1.0 / 12.0, dtype)
        fix = (q > 0.0) & inside & (fmin < 0.0)
        zero = (q <= 0.0) | (fix & (br > 0.0) & (bl > 0.0))
        new_br = jnp.where(fix & ~zero & (da1 > 0.0), -2.0 * bl, br)
        new_bl = jnp.where(fix & ~zero & (da1 <= 0.0), -2.0 * br, bl)
        return jnp.where(zero, 0.0, new_bl), jnp.where(zero, 0.0, new_br)
    opposite = bl * br < 0.0
    da1 = bl - br
    da2 = da1 * da1
    a6da = 3.0 * (bl + br) * da1
    new_br = jnp.where(a6da < -da2, -2.0 * bl, br)
    new_bl = jnp.where(a6da > da2, -2.0 * br, bl)
    return jnp.where(opposite, new_bl, 0.0), jnp.where(opposite, new_br, 0.0)


def _edge_mean(q, spacing, n, left):
    if left:
        a = ((2.0 * spacing[2] + spacing[1]) * q[2] - spacing[2] * q[1]) / (spacing[1] + spacing[2])
        b = ((2.0 * spacing[3] + spacing[4]) * q[3] - spacing[3] * q[4]) / (spacing[3] + spacing[4])
    else:
        a = ((2.0 * spacing[n + 2] + spacing[n + 1]) * q[n + 2] - spacing[n + 2] * q[n + 1]) / (spacing[n + 1] + spacing[n + 2])
        b = ((2.0 * spacing[n + 3] + spacing[n + 4]) * q[n + 3] - spacing[n + 3] * q[n + 4]) / (spacing[n + 3] + spacing[n + 4])
    return 0.5 * (a + b)


def _reconstruct(q, c, spacing, order, nested, grid_type, lim_fac):
    n = c.shape[0] - 1
    dtype = q.dtype
    cubed = (not nested) and grid_type < 3
    p1 = _constant(7.0 / 12.0, dtype)
    p2 = _constant(-1.0 / 12.0, dtype)
    c1 = _constant(-2.0 / 14.0, dtype)
    c2 = _constant(11.0 / 14.0, dtype)
    c3 = _constant(5.0 / 14.0, dtype)
    s11 = _constant(11.0 / 14.0, dtype)
    s14 = _constant(4.0 / 7.0, dtype)
    s15 = _constant(3.0 / 14.0, dtype)
    r3 = _constant(1.0 / 3.0, dtype)
    r12 = _constant(1.0 / 12.0, dtype)
    near_zero = _constant(1.0e-25, dtype)
    qcell = q[2:n + 4]  # cells 0:n+1
    idx = jnp.arange(n + 2)
    interior = ((idx >= 3) & (idx <= n - 2))[:, None] if cubed else jnp.ones((n + 2, 1), dtype=bool)

    if order < 7:
        al = jnp.zeros_like(q)
        regular = p1 * (q[1:n + 4] + q[2:n + 5]) + p2 * (q[0:n + 3] + q[3:n + 6])
        al = al.at[2:n + 5].set(regular)
        if cubed:
            al = al.at[2].set(c1 * q[0] + c2 * q[1] + c3 * q[2])
            al = al.at[3].set(_edge_mean(q, spacing, n, True))
            al = al.at[4].set(c3 * q[3] + c2 * q[4] + c1 * q[5])
            al = al.at[n + 2].set(c1 * q[n] + c2 * q[n + 1] + c3 * q[n + 2])
            al = al.at[n + 3].set(_edge_mean(q, spacing, n, False))
            al = al.at[n + 4].set(c3 * q[n + 3] + c2 * q[n + 4] + c1 * q[n + 5])
        if order < 0:
            al = al.at[2:n + 5].set(jnp.maximum(0.0, al[2:n + 5]))
        bl = al[2:n + 4] - qcell
        br = al[3:n + 5] - qcell
        b0 = bl + br
        magnitude = abs(order)
        if magnitude == 2:
            left = q[2:n + 3]
            right = q[3:n + 4]
            positive = left + (1.0 - c) * (al[3:n + 4] - left - c * (al[2:n + 3] + al[3:n + 4] - (left + left)))
            negative = right + (1.0 + c) * (al[3:n + 4] - right + c * (al[3:n + 4] + al[4:n + 5] - (right + right)))
            return jnp.where(c > 0.0, positive, negative)
        if magnitude == 1:
            use = jnp.abs(lim_fac * b0) < jnp.abs(bl - br)
        elif magnitude == 3 or magnitude == 4:
            smt5 = jnp.abs(b0) < jnp.abs(bl - br)
            smt6 = 3.0 * jnp.abs(b0) < jnp.abs(bl - br)
            if magnitude == 3:
                use_positive = smt5[:-1] | smt6[1:]
                use_negative = smt6[:-1] | smt5[1:]
            else:
                use = (smt5[:-1] & smt5[1:]) | smt6[:-1] | smt6[1:]
        else:
            if order == -5:
                # Fortran sets smt5 before the repair and retains that mask.
                original_smt5 = bl * br < 0.0
                da1 = br - bl
                a4 = -3.0 * b0
                inside = jnp.abs(da1) < -a4
                divisor = jnp.where(inside, a4, jnp.ones_like(a4))
                low = qcell + 0.25 / divisor * (da1 * da1) + a4 * r12 < 0.0
                fix = inside & low
                zero = fix & ~original_smt5
                old_bl, old_br = bl, br
                bl = jnp.where(zero, 0.0, jnp.where(fix & (da1 <= 0.0), -2.0 * old_br, old_bl))
                br = jnp.where(zero, 0.0, jnp.where(fix & (da1 > 0.0), -2.0 * old_bl, old_br))
                b0 = bl + br
            if order == 5:
                use = bl * br < 0.0
            elif order == -5:
                use = original_smt5
            else:
                use = 3.0 * jnp.abs(b0) < jnp.abs(bl - br)
                if cubed:
                    edge = (idx <= 1) | (idx >= n)
                    use = jnp.where(edge[:, None], bl * br < 0.0, use)
        left_value = q[2:n + 3]
        right_value = q[3:n + 4]
        positive_increment = (1.0 - c) * (br[:-1] - c * b0[:-1])
        negative_increment = (1.0 + c) * (bl[1:] + c * b0[1:])
        increment = jnp.where(c > 0.0, positive_increment, negative_increment)
        base = jnp.where(c > 0.0, left_value, right_value)
        if magnitude == 3:
            active = jnp.where(c > 0.0, use_positive, use_negative)
        elif magnitude == 4:
            active = use
        else:
            active = use[:-1] | use[1:]
        return jnp.where(active, base + increment, base)

    dm = jnp.zeros_like(q)
    xt = 0.25 * (q[2:n + 6] - q[0:n + 4])
    center = q[1:n + 5]
    upper = jnp.maximum(jnp.maximum(q[0:n + 4], center), q[2:n + 6]) - center
    lower = center - jnp.minimum(jnp.minimum(q[0:n + 4], center), q[2:n + 6])
    limited = jnp.minimum(jnp.minimum(jnp.abs(xt), upper), lower)
    dm = dm.at[1:n + 5].set(jnp.copysign(limited, xt))
    al = jnp.zeros_like(q)
    al = al.at[2:n + 5].set(0.5 * (q[1:n + 4] + q[2:n + 5]) + r3 * (dm[1:n + 4] - dm[2:n + 5]))
    bl = al[2:n + 4] - qcell
    br = al[3:n + 5] - qcell
    if order == 8 or order == 11:
        factor = 2.0 if order == 8 else _constant(1.5, dtype)
        slope = factor * dm[2:n + 4]
        new_bl = -jnp.copysign(jnp.minimum(jnp.abs(slope), jnp.abs(bl)), slope)
        new_br = jnp.copysign(jnp.minimum(jnp.abs(slope), jnp.abs(br)), slope)
        bl = jnp.where(interior, new_bl, bl)
        br = jnp.where(interior, new_br, br)
    elif order == 10:
        dq = 2.0 * (q[1:n + 6] - q[0:n + 5])
        flat = jnp.abs(dm[1:n + 3]) + jnp.abs(dm[2:n + 4]) + jnp.abs(dm[3:n + 5]) < near_zero
        curved = jnp.abs(3.0 * (bl + br)) > jnp.abs(bl - br)
        pmp2 = dq[1:n + 3]
        lac2 = pmp2 - 0.75 * dq[0:n + 2]
        new_br = jnp.minimum(jnp.maximum(jnp.maximum(0.0, pmp2), lac2), jnp.maximum(br, jnp.minimum(jnp.minimum(0.0, pmp2), lac2)))
        pmp1 = -dq[2:n + 4]
        lac1 = pmp1 + 0.75 * dq[3:n + 5]
        new_bl = jnp.minimum(jnp.maximum(jnp.maximum(0.0, pmp1), lac1), jnp.maximum(bl, jnp.minimum(jnp.minimum(0.0, pmp1), lac1)))
        bl = jnp.where(interior & flat, 0.0, jnp.where(interior & curved, new_bl, bl))
        br = jnp.where(interior & flat, 0.0, jnp.where(interior & curved, new_br, br))
    elif order == 7 or order == 12:
        a4 = -3.0 * (bl + br)
        da1 = br - bl
        inside = jnp.abs(da1) < -a4
        divisor = jnp.where(inside, a4, jnp.ones_like(a4))
        low = qcell + 0.25 / divisor * (da1 * da1) + a4 * r12 < 0.0
        fix = interior & inside & low
        zero = fix & (bl * br > 0.0)
        old_bl, old_br = bl, br
        bl = jnp.where(zero, 0.0, jnp.where(fix & (da1 <= 0.0), -2.0 * old_br, old_bl))
        br = jnp.where(zero, 0.0, jnp.where(fix & (da1 > 0.0), -2.0 * old_bl, old_br))
    elif order == 9 or order == 13:
        new_bl, new_br = _pert_ppm(qcell, bl, br, 0, dtype)
        bl = jnp.where(interior, new_bl, bl)
        br = jnp.where(interior, new_br, br)

    if cubed:
        edge_left = _edge_mean(q, spacing, n, True)
        edge_left = jnp.maximum(edge_left, jnp.minimum(jnp.minimum(q[1], q[2]), jnp.minimum(q[3], q[4])))
        edge_left = jnp.minimum(edge_left, jnp.maximum(jnp.maximum(q[1], q[2]), jnp.maximum(q[3], q[4])))
        bl0 = s14 * dm[1] + s11 * (q[1] - q[2])
        br0 = edge_left - q[2]
        bl1 = edge_left - q[3]
        second_left = s15 * q[3] + s11 * q[4] - s14 * dm[4]
        br1 = second_left - q[3]
        bl2 = second_left - q[4]
        br2 = al[5] - q[4]
        left_bl = jnp.stack((bl0, bl1, bl2), axis=0)
        left_br = jnp.stack((br0, br1, br2), axis=0)
        left_bl, left_br = _pert_ppm(q[2:5], left_bl, left_br, 1, dtype)
        bl = bl.at[0:3].set(left_bl)
        br = br.at[0:3].set(left_br)

        edge_right = _edge_mean(q, spacing, n, False)
        edge_right = jnp.maximum(edge_right, jnp.minimum(jnp.minimum(q[n + 1], q[n + 2]), jnp.minimum(q[n + 3], q[n + 4])))
        edge_right = jnp.minimum(edge_right, jnp.maximum(jnp.maximum(q[n + 1], q[n + 2]), jnp.maximum(q[n + 3], q[n + 4])))
        first_right = s15 * q[n + 2] + s11 * q[n + 1] + s14 * dm[n + 1]
        right_bl = jnp.stack((al[n + 1] - q[n + 1], first_right - q[n + 2], edge_right - q[n + 3]), axis=0)
        right_br = jnp.stack((first_right - q[n + 1], edge_right - q[n + 2], s11 * (q[n + 4] - q[n + 3]) - s14 * dm[n + 3]), axis=0)
        right_bl, right_br = _pert_ppm(q[n + 1:n + 4], right_bl, right_br, 1, dtype)
        bl = bl.at[n - 1:n + 2].set(right_bl)
        br = br.at[n - 1:n + 2].set(right_br)

    left_value = q[2:n + 3]
    right_value = q[3:n + 4]
    left_increment = (1.0 - c) * (br[:-1] - c * (bl[:-1] + br[:-1]))
    right_increment = (1.0 + c) * (bl[1:] + c * (bl[1:] + br[1:]))
    if order == 7:
        smooth = bl * br < 0.0
        use = smooth[:-1] | smooth[1:]
        left_flux = jnp.where(use, left_value + left_increment, left_value)
        right_flux = jnp.where(use, right_value + right_increment, right_value)
    else:
        left_flux = left_value + left_increment
        right_flux = right_value + right_increment
    return jnp.where(c > 0.0, left_flux, right_flux)


@partial(jax.jit, static_argnames=('axis', 'order', 'nested', 'grid_type', 'lim_fac'), backend='cpu')
def compute(q, c, spacing, *, axis, order, nested, grid_type, lim_fac):
    """Resident-input JAX reconstruction for inputs satisfying the tile contract."""
    if axis == 0:
        return _reconstruct(q, c, spacing, order, nested, grid_type, lim_fac)
    return _reconstruct(jnp.swapaxes(q, 0, 1), jnp.swapaxes(c, 0, 1),
                        jnp.swapaxes(spacing, 0, 1), order, nested, grid_type,
                        lim_fac).swapaxes(0, 1)


def checked_compute(q, c, spacing, *, axis, order, nested, grid_type, lim_fac):
    """Validate NumPy tile inputs and return JAX CPU face values."""
    if axis not in (0, 1):
        raise ValueError('axis must be 0 or 1')
    if not isinstance(order, (int, np.integer)) or order not in tuple(range(1, 14)) + tuple(range(-6, 0)):
        raise ValueError('unsupported order')
    if not isinstance(nested, (bool, np.bool_)) or grid_type not in (0, 3):
        raise ValueError('invalid nested or grid_type')
    if lim_fac != 1.5:
        raise ValueError('lim_fac must be 1.5')
    if not all(isinstance(x, np.ndarray) for x in (q, c, spacing)):
        raise TypeError('q, c and spacing must be NumPy arrays')
    if q.ndim != 2 or c.ndim != 2 or spacing.shape != q.shape:
        raise ValueError('expected matching two-dimensional q and spacing')
    if any(x.dtype not in (np.dtype('float32'), np.dtype('float64')) for x in (q, c, spacing)) or not (q.dtype == c.dtype == spacing.dtype):
        raise TypeError('q, c and spacing must have the same float32 or float64 dtype')
    other = 1 - axis
    if q.shape[axis] != c.shape[axis] + 5 or q.shape[other] != c.shape[other] or c.shape[axis] - 1 < 6 or c.shape[other] < 1:
        raise ValueError('expected n+6 reconstruction cells, n+1 faces, n >= 6, and m >= 1')
    if not (np.all(np.isfinite(q)) and np.all(np.isfinite(c)) and np.all(np.isfinite(spacing))):
        raise ValueError('inputs must be finite')
    if np.any(np.abs(c) > 1.0) or np.any(spacing <= 0.0):
        raise ValueError('expected |c| <= 1 and positive spacing')
    cpu = jax.devices('cpu')[0]
    return compute(jax.device_put(q, cpu), jax.device_put(c, cpu),
                   jax.device_put(spacing, cpu), axis=int(axis), order=int(order),
                   nested=bool(nested), grid_type=int(grid_type), lim_fac=1.5)
