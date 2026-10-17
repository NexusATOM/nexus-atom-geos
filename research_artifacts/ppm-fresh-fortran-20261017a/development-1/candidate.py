# SPDX-License-Identifier: LGPL-3.0-or-later
# Translation of xppm/yppm from the supplied GEOS FV3 tp_core.F90 source.
# The FV3 dynamical core source carries the GNU Lesser General Public License.
"""JAX reconstruction of normalized FV3 xppm and yppm tiles.

Along the reconstruction axis, q and spacing represent Fortran cells
-2 through n+3; c represents faces 1 through n+1. The other axis contains
independent lines. Constants declared as default REAL in the source are
rounded to float32 before conversion to the input dtype. Float64 comparison
therefore requires a reference build with a matching default REAL policy.
"""

from functools import partial

import jax
import jax.numpy as jnp
import numpy as np


def _real(value, dtype):
    return jnp.asarray(value, dtype=jnp.float32).astype(dtype)


def _sign(magnitude, sign_source):
    return jnp.where(sign_source < 0, -magnitude, magnitude)


def _standard_constraint(a0, bl, br):
    da1 = bl - br
    da2 = da1 * da1
    a6da = _real(3.0, a0.dtype) * (bl + br) * da1
    opposite = bl * br < 0
    new_br = jnp.where(opposite & (a6da < -da2), -2 * bl, br)
    new_bl = jnp.where(opposite & (a6da > da2), -2 * br, bl)
    return jnp.where(opposite, new_bl, 0), jnp.where(opposite, new_br, 0)


def _positive_constraint(a0, bl, br):
    a4 = -_real(3.0, a0.dtype) * (br + bl)
    da1 = br - bl
    internal = jnp.abs(da1) < -a4
    safe_a4 = jnp.where(internal, a4, jnp.ones_like(a4))
    fmin = a0 + _real(0.25, a0.dtype) / safe_a4 * da1**2 + a4 * _real(1.0 / 12.0, a0.dtype)
    change = (a0 > 0) & internal & (fmin < 0)
    both = (br > 0) & (bl > 0)
    new_br = jnp.where(change & both, 0, jnp.where(change & (da1 > 0), -2 * bl, br))
    new_bl = jnp.where(change & both, 0, jnp.where(change & (da1 <= 0), -2 * br, bl))
    return jnp.where(a0 <= 0, 0, new_bl), jnp.where(a0 <= 0, 0, new_br)


def _edge_average(q, spacing, a, b, c, d):
    two = _real(2.0, q.dtype)
    half = _real(0.5, q.dtype)
    left = ((two * spacing[b] + spacing[a]) * q[b] - spacing[b] * q[a]) / (spacing[a] + spacing[b])
    right = ((two * spacing[c] + spacing[d]) * q[c] - spacing[c] * q[d]) / (spacing[c] + spacing[d])
    return half * (left + right)


def _reconstruct(q, c, spacing, order, nested, grid_type, lim_fac):
    # q[k+2] represents Fortran cell k. The first dimension is reconstructed.
    n = q.shape[0] - 6
    dtype = q.dtype
    qcell = q[2:n + 4]  # Cells 0 through n+1.
    cubed = (not nested) and grid_type < 3
    r3 = _real(1.0 / 3.0, dtype)
    r12 = _real(1.0 / 12.0, dtype)
    s11 = _real(11.0 / 14.0, dtype)
    s14 = _real(4.0 / 7.0, dtype)
    s15 = _real(3.0 / 14.0, dtype)

    if order < 7:
        p1 = _real(7.0 / 12.0, dtype)
        p2 = _real(-1.0 / 12.0, dtype)
        al = p1 * (q[1:n + 4] + q[2:n + 5]) + p2 * (q[0:n + 3] + q[3:n + 6])
        if cubed:
            c1 = _real(-2.0 / 14.0, dtype)
            c2 = _real(11.0 / 14.0, dtype)
            c3 = _real(5.0 / 14.0, dtype)
            al = al.at[0].set(c1 * q[0] + c2 * q[1] + c3 * q[2])
            al = al.at[1].set(_edge_average(q, spacing, 1, 2, 3, 4))
            al = al.at[2].set(c3 * q[3] + c2 * q[4] + c1 * q[5])
            al = al.at[n].set(c1 * q[n] + c2 * q[n + 1] + c3 * q[n + 2])
            al = al.at[n + 1].set(_edge_average(q, spacing, n + 1, n + 2, n + 3, n + 4))
            al = al.at[n + 2].set(c3 * q[n + 3] + c2 * q[n + 4] + c1 * q[n + 5])
        if order < 0:
            al = jnp.maximum(al, 0)

        bl = al[:-1] - qcell
        br = al[1:] - qcell
        b0 = bl + br
        magnitude = abs(order)
        if magnitude == 2:
            positive = qcell[:-1] + (1 - c) * (al[1:n + 2] - qcell[:-1] - c * (al[0:n + 1] + al[1:n + 2] - 2 * qcell[:-1]))
            negative = qcell[1:] + (1 + c) * (al[1:n + 2] - qcell[1:] + c * (al[1:n + 2] + al[2:n + 3] - 2 * qcell[1:]))
            return jnp.where(c > 0, positive, negative)

        if magnitude == 1:
            smooth = jnp.abs(_real(lim_fac, dtype) * b0) < jnp.abs(bl - br)
            use = smooth[:-1] | smooth[1:]
        elif magnitude == 3:
            smooth5 = jnp.abs(b0) < jnp.abs(bl - br)
            smooth6 = 3 * jnp.abs(b0) < jnp.abs(bl - br)
            use = jnp.where(c > 0, smooth5[:-1] | smooth6[1:], smooth6[:-1] | smooth5[1:])
        elif magnitude == 4:
            smooth5 = jnp.abs(b0) < jnp.abs(bl - br)
            smooth6 = 3 * jnp.abs(b0) < jnp.abs(bl - br)
            use = (smooth5[:-1] & smooth5[1:]) | smooth6[:-1] | smooth6[1:]
        else:
            if order == 5 or order == -5:
                smooth = bl * br < 0
                if order == -5:
                    da1 = br - bl
                    a4 = -3 * b0
                    internal = jnp.abs(da1) < -a4
                    safe_a4 = jnp.where(internal, a4, jnp.ones_like(a4))
                    fmin = qcell + _real(0.25, dtype) / safe_a4 * da1**2 + a4 * r12
                    change = internal & (fmin < 0)
                    flatten = change & ~smooth
                    new_br = jnp.where(flatten, 0, jnp.where(change & (da1 > 0), -2 * bl, br))
                    new_bl = jnp.where(flatten, 0, jnp.where(change & smooth & (da1 <= 0), -2 * br, bl))
                    new_b0 = jnp.where(flatten, 0, jnp.where(change & (da1 > 0), -bl, jnp.where(change, -br, b0)))
                    bl, br, b0 = new_bl, new_br, new_b0
            else:
                smooth = 3 * jnp.abs(b0) < jnp.abs(bl - br)
                if cubed:
                    edge_smooth = bl * br < 0
                    smooth = smooth.at[0:2].set(edge_smooth[0:2])
                    smooth = smooth.at[n:n + 2].set(edge_smooth[n:n + 2])
            use = smooth[:-1] | smooth[1:]

        positive_delta = (1 - c) * (br[:-1] - c * b0[:-1])
        negative_delta = (1 + c) * (bl[1:] + c * b0[1:])
        base = jnp.where(c > 0, qcell[:-1], qcell[1:])
        delta = jnp.where(c > 0, positive_delta, negative_delta)
        return jnp.where(use, base + delta, base)

    xt = _real(0.25, dtype) * (q[2:] - q[:-2])
    center = q[1:-1]
    dm_limit = jnp.minimum(jnp.abs(xt), jnp.maximum(jnp.maximum(q[:-2], center), q[2:]) - center)
    dm_limit = jnp.minimum(dm_limit, center - jnp.minimum(jnp.minimum(q[:-2], center), q[2:]))
    dm = _sign(dm_limit, xt)  # Cells -1 through n+2.
    al = _real(0.5, dtype) * (q[1:n + 4] + q[2:n + 5]) + r3 * (dm[:-1] - dm[1:])
    bl = al[:-1] - qcell
    br = al[1:] - qcell

    if order == 8 or order == 11:
        factor = _real(2.0 if order == 8 else 1.5, dtype)
        limit = factor * dm[1:-1]
        bl = -_sign(jnp.minimum(jnp.abs(limit), jnp.abs(bl)), limit)
        br = _sign(jnp.minimum(jnp.abs(limit), jnp.abs(br)), limit)
    elif order == 10:
        dq = 2 * (q[1:] - q[:-1])
        quiet = (jnp.abs(dm[0:n + 2]) + jnp.abs(dm[1:n + 3]) + jnp.abs(dm[2:n + 4])) < _real(1.0e-25, dtype)
        steep = jnp.abs(3 * (bl + br)) > jnp.abs(bl - br)
        pmp2 = dq[1:n + 3]
        lac2 = pmp2 - _real(0.75, dtype) * dq[0:n + 2]
        pmp1 = -dq[2:n + 4]
        lac1 = pmp1 + _real(0.75, dtype) * dq[3:n + 5]
        limited_br = jnp.minimum(jnp.maximum(jnp.maximum(0, pmp2), lac2), jnp.maximum(br, jnp.minimum(jnp.minimum(0, pmp2), lac2)))
        limited_bl = jnp.minimum(jnp.maximum(jnp.maximum(0, pmp1), lac1), jnp.maximum(bl, jnp.minimum(jnp.minimum(0, pmp1), lac1)))
        bl = jnp.where(quiet, 0, jnp.where(steep, limited_bl, bl))
        br = jnp.where(quiet, 0, jnp.where(steep, limited_br, br))
    elif order == 7 or order == 12:
        a4 = -3 * (bl + br)
        da1 = br - bl
        internal = jnp.abs(da1) < -a4
        safe_a4 = jnp.where(internal, a4, jnp.ones_like(a4))
        fmin = qcell + _real(0.25, dtype) / safe_a4 * da1**2 + a4 * r12
        change = internal & (fmin < 0)
        flatten = change & (br * bl > 0)
        old_bl, old_br = bl, br
        br = jnp.where(flatten, 0, jnp.where(change & (da1 > 0), -2 * old_bl, old_br))
        bl = jnp.where(flatten, 0, jnp.where(change & (da1 <= 0), -2 * old_br, old_bl))
    elif order == 9 or order == 13:
        bl, br = _positive_constraint(qcell, bl, br)

    if cubed:
        left_average = _edge_average(q, spacing, 1, 2, 3, 4)
        left_min = jnp.minimum(jnp.minimum(q[1], q[2]), jnp.minimum(q[3], q[4]))
        left_max = jnp.maximum(jnp.maximum(q[1], q[2]), jnp.maximum(q[3], q[4]))
        left_average = jnp.minimum(jnp.maximum(left_average, left_min), left_max)
        left_inner = s15 * q[3] + s11 * q[4] - s14 * dm[3]
        left_bl = jnp.stack((s14 * dm[0] + s11 * (q[1] - q[2]), left_average - q[3], left_inner - q[4]))
        left_br = jnp.stack((left_average - q[2], left_inner - q[3], al[3] - q[4]))
        left_bl, left_br = _standard_constraint(qcell[0:3], left_bl, left_br)
        bl = bl.at[0:3].set(left_bl)
        br = br.at[0:3].set(left_br)

        right_inner = s15 * q[n + 2] + s11 * q[n + 1] + s14 * dm[n]
        right_average = _edge_average(q, spacing, n + 1, n + 2, n + 3, n + 4)
        right_min = jnp.minimum(jnp.minimum(q[n], q[n + 1]), jnp.minimum(q[n + 2], q[n + 3]))
        right_max = jnp.maximum(jnp.maximum(q[n], q[n + 1]), jnp.maximum(q[n + 2], q[n + 3]))
        right_average = jnp.minimum(jnp.maximum(right_average, right_min), right_max)
        right_bl = jnp.stack((al[n - 1] - q[n + 1], right_inner - q[n + 2], right_average - q[n + 3]))
        right_br = jnp.stack((right_inner - q[n + 1], right_average - q[n + 2], s11 * (q[n + 4] - q[n + 3]) - s14 * dm[n + 3]))
        right_bl, right_br = _standard_constraint(qcell[n - 1:n + 2], right_bl, right_br)
        bl = bl.at[n - 1:n + 2].set(right_bl)
        br = br.at[n - 1:n + 2].set(right_br)

    b0 = bl + br
    positive_delta = (1 - c) * (br[:-1] - c * b0[:-1])
    negative_delta = (1 + c) * (bl[1:] + c * b0[1:])
    base = jnp.where(c > 0, qcell[:-1], qcell[1:])
    delta = jnp.where(c > 0, positive_delta, negative_delta)
    if order == 7:
        smooth = bl * br < 0
        return jnp.where(smooth[:-1] | smooth[1:], base + delta, base)
    return base + delta


@partial(jax.jit, static_argnames=('axis', 'order', 'nested', 'grid_type', 'lim_fac'))
def compute(q, c, spacing, *, axis, order, nested, grid_type, lim_fac):
    """Resident-input JAX path for arrays satisfying the normalized tile contract."""
    if axis == 0:
        return _reconstruct(q, c, spacing, order, nested, grid_type, lim_fac)
    qt = jnp.swapaxes(q, 0, 1)
    ct = jnp.swapaxes(c, 0, 1)
    st = jnp.swapaxes(spacing, 0, 1)
    return jnp.swapaxes(_reconstruct(qt, ct, st, order, nested, grid_type, lim_fac), 0, 1)


def checked_compute(q, c, spacing, *, axis, order, nested, grid_type, lim_fac):
    """Validate a NumPy tile and return reconstructed faces on a JAX CPU device."""
    q = np.asarray(q)
    c = np.asarray(c)
    spacing = np.asarray(spacing)
    if axis not in (0, 1):
        raise ValueError('axis must be 0 or 1')
    if order not in tuple(range(1, 14)) + tuple(range(-6, 0)):
        raise ValueError('unsupported order')
    if grid_type not in (0, 3):
        raise ValueError('grid_type must be 0 or 3')
    if not isinstance(nested, (bool, np.bool_)):
        raise TypeError('nested must be boolean')
    if lim_fac != 1.5:
        raise ValueError('lim_fac must be 1.5')
    if q.ndim != 2 or c.ndim != 2 or spacing.ndim != 2:
        raise ValueError('all inputs must be two-dimensional')
    if q.dtype not in (np.dtype('float32'), np.dtype('float64')) or c.dtype != q.dtype or spacing.dtype != q.dtype:
        raise TypeError('inputs must share float32 or float64 dtype')
    if spacing.shape != q.shape or q.shape[axis] < 12 or c.shape[axis] != q.shape[axis] - 5 or c.shape[1 - axis] != q.shape[1 - axis]:
        raise ValueError('incompatible normalized tile shapes')
    if not np.all(np.isfinite(c)) or np.any(np.abs(c) > 1):
        raise ValueError('Courant values must be finite and within [-1, 1]')
    if not np.all(np.isfinite(spacing)) or np.any(spacing <= 0):
        raise ValueError('spacing must be finite and positive')
    cpu = jax.devices('cpu')[0]
    return compute(jax.device_put(q, cpu), jax.device_put(c, cpu), jax.device_put(spacing, cpu), axis=axis, order=order, nested=bool(nested), grid_type=grid_type, lim_fac=lim_fac)
