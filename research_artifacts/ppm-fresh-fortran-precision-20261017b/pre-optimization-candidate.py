# SPDX-License-Identifier: LGPL-3.0-or-later
# Derived from FV3 tp_core_mod xppm, yppm, and pert_ppm in the supplied
# GEOS FV3 tp_core.F90 source. The original LGPL notice applies.
import numpy as np
import jax
import jax.numpy as jnp
from functools import partial


def _fsign(a, b):
    # Fortran SIGN is positive when its second argument is zero.
    return jnp.where(b >= 0, jnp.abs(a), -jnp.abs(a))


def _pert(a0, bl, br, iv, t):
    if iv == 0:
        a4 = -t(3) * (br + bl)
        da = br - bl
        curved = jnp.abs(da) < -a4
        safe_a4 = jnp.where(curved, a4, t(1))
        fmin = a0 + t(0.25) / safe_a4 * da**2 + a4 * t(1.0 / 12.0)
        change = (a0 > 0) & curved & (fmin < 0)
        flatten = (a0 <= 0) | (change & (br > 0) & (bl > 0))
        new_br = jnp.where(change & ~flatten & (da > 0), -t(2) * bl, br)
        new_bl = jnp.where(change & ~flatten & (da <= 0), -t(2) * br, bl)
        return jnp.where(flatten, t(0), new_bl), jnp.where(flatten, t(0), new_br)
    opposite = bl * br < 0
    da = bl - br
    square = da**2
    a6da = t(3) * (bl + br) * da
    new_br = jnp.where(a6da < -square, -t(2) * bl, br)
    new_bl = jnp.where(a6da > square, -t(2) * br, bl)
    return jnp.where(opposite, new_bl, t(0)), jnp.where(opposite, new_br, t(0))


def _edge(q0, qm, qp, qpp, d0, dm, dp, dpp, t):
    left = ((t(2) * d0 + dm) * q0 - d0 * qm) / (dm + d0)
    right = ((t(2) * dp + dpp) * qp - dp * qpp) / (dp + dpp)
    return t(0.5) * (left + right)


def _reconstruct(q, spacing, order, nested, grid_type, t):
    n = q.shape[0] - 6
    boundary = (not nested) and grid_type < 3
    qv = lambda i: q[i + 2]
    dv = lambda i: spacing[i + 2]
    c1, c2, c3 = t(-2.0 / 14.0), t(11.0 / 14.0), t(5.0 / 14.0)
    s11, s14, s15 = t(11.0 / 14.0), t(4.0 / 7.0), t(3.0 / 14.0)

    if order < 7:
        al = t(7.0 / 12.0) * (q[1:n + 4] + q[2:n + 5]) + t(-1.0 / 12.0) * (q[0:n + 3] + q[3:n + 6])
        if boundary:
            al = al.at[0].set(c1 * qv(-2) + c2 * qv(-1) + c3 * qv(0))
            al = al.at[1].set(_edge(qv(0), qv(-1), qv(1), qv(2), dv(0), dv(-1), dv(1), dv(2), t))
            al = al.at[2].set(c3 * qv(1) + c2 * qv(2) + c1 * qv(3))
            al = al.at[n].set(c1 * qv(n - 2) + c2 * qv(n - 1) + c3 * qv(n))
            al = al.at[n + 1].set(_edge(qv(n), qv(n - 1), qv(n + 1), qv(n + 2), dv(n), dv(n - 1), dv(n + 1), dv(n + 2), t))
            al = al.at[n + 2].set(c3 * qv(n + 1) + c2 * qv(n + 2) + c1 * qv(n + 3))
        if order < 0:
            al = jnp.maximum(al, t(0))
        return al, None, None

    center = q[1:n + 5]
    left = q[0:n + 4]
    right = q[2:n + 6]
    xt = t(0.25) * (right - left)
    bound = jnp.minimum(jnp.maximum(jnp.maximum(left, center), right) - center,
                         center - jnp.minimum(jnp.minimum(left, center), right))
    dm = _fsign(jnp.minimum(jnp.abs(xt), bound), xt)
    al = t(0.5) * (q[1:n + 4] + q[2:n + 5]) + t(1.0 / 3.0) * (dm[0:n + 3] - dm[1:n + 4])
    qc = q[2:n + 4]
    bl = al[:-1] - qc
    br = al[1:] - qc
    dmc = dm[1:n + 3]

    if order == 8 or order == 11:
        factor = t(2) if order == 8 else t(1.5)
        slope = factor * dmc
        bl = -_fsign(jnp.minimum(jnp.abs(slope), jnp.abs(bl)), slope)
        br = _fsign(jnp.minimum(jnp.abs(slope), jnp.abs(br)), slope)
    elif order == 10:
        dq = t(2) * (q[1:] - q[:-1])
        near = jnp.abs(dm[0:n + 2]) + jnp.abs(dm[1:n + 3]) + jnp.abs(dm[2:n + 4]) < t(1.0e-25)
        steep = jnp.abs(t(3) * (bl + br)) > jnp.abs(bl - br)
        pmp2 = dq[1:n + 3]
        lac2 = pmp2 - t(0.75) * dq[0:n + 2]
        pmp1 = -dq[2:n + 4]
        lac1 = pmp1 + t(0.75) * dq[3:n + 5]
        br_cap = jnp.minimum(jnp.maximum(jnp.maximum(t(0), pmp2), lac2),
                             jnp.maximum(br, jnp.minimum(jnp.minimum(t(0), pmp2), lac2)))
        bl_cap = jnp.minimum(jnp.maximum(jnp.maximum(t(0), pmp1), lac1),
                             jnp.maximum(bl, jnp.minimum(jnp.minimum(t(0), pmp1), lac1)))
        br = jnp.where(near, t(0), jnp.where(steep, br_cap, br))
        bl = jnp.where(near, t(0), jnp.where(steep, bl_cap, bl))
    elif order == 7 or order == 12:
        a4 = -t(3) * (bl + br)
        da = br - bl
        ext5 = br * bl > 0
        ext6 = jnp.abs(da) < -a4
        safe_a4 = jnp.where(ext6, a4, t(1))
        fmin = qc + t(0.25) / safe_a4 * da**2 + a4 * t(1.0 / 12.0)
        change = ext6 & (fmin < 0)
        flatten = change & ext5
        original_br = br
        br = jnp.where(flatten, t(0), jnp.where(change & (da > 0), -t(2) * bl, br))
        bl = jnp.where(flatten, t(0), jnp.where(change & ~ext5 & (da <= 0), -t(2) * original_br, bl))
    elif order == 9 or order == 13:
        bl, br = _pert(qc, bl, br, 0, t)

    if boundary:
        edge0 = _edge(qv(0), qv(-1), qv(1), qv(2), dv(0), dv(-1), dv(1), dv(2), t)
        edge0 = jnp.maximum(edge0, jnp.minimum(jnp.minimum(qv(-1), qv(0)), jnp.minimum(qv(1), qv(2))))
        edge0 = jnp.minimum(edge0, jnp.maximum(jnp.maximum(qv(-1), qv(0)), jnp.maximum(qv(1), qv(2))))
        inner0 = s15 * qv(1) + s11 * qv(2) - s14 * dm[3]
        bl = bl.at[0].set(s14 * dm[0] + s11 * (qv(-1) - qv(0)))
        br = br.at[0].set(edge0 - qv(0))
        bl = bl.at[1].set(edge0 - qv(1))
        br = br.at[1].set(inner0 - qv(1))
        bl = bl.at[2].set(inner0 - qv(2))
        br = br.at[2].set(al[3] - qv(2))
        left_bl, left_br = _pert(q[2:5], bl[0:3], br[0:3], 1, t)
        bl = bl.at[0:3].set(left_bl)
        br = br.at[0:3].set(left_br)

        innern = s15 * qv(n) + s11 * qv(n - 1) + s14 * dm[n]
        edgen = _edge(qv(n), qv(n - 1), qv(n + 1), qv(n + 2), dv(n), dv(n - 1), dv(n + 1), dv(n + 2), t)
        edgen = jnp.maximum(edgen, jnp.minimum(jnp.minimum(qv(n - 1), qv(n)), jnp.minimum(qv(n + 1), qv(n + 2))))
        edgen = jnp.minimum(edgen, jnp.maximum(jnp.maximum(qv(n - 1), qv(n)), jnp.maximum(qv(n + 1), qv(n + 2))))
        bl = bl.at[n - 1].set(al[n - 1] - qv(n - 1))
        br = br.at[n - 1].set(innern - qv(n - 1))
        bl = bl.at[n].set(innern - qv(n))
        br = br.at[n].set(edgen - qv(n))
        bl = bl.at[n + 1].set(edgen - qv(n + 1))
        br = br.at[n + 1].set(s11 * (qv(n + 2) - qv(n + 1)) - s14 * dm[n + 3])
        right_bl, right_br = _pert(q[n + 1:n + 4], bl[n - 1:n + 2], br[n - 1:n + 2], 1, t)
        bl = bl.at[n - 1:n + 2].set(right_bl)
        br = br.at[n - 1:n + 2].set(right_br)
    return al, bl, br


@partial(jax.jit, static_argnames=('axis', 'order', 'nested', 'grid_type', 'lim_fac'))
def compute(q, c, spacing, *, axis, order, nested, grid_type, lim_fac):
    q = jnp.moveaxis(q, axis, 0)
    c = jnp.moveaxis(c, axis, 0)
    spacing = jnp.moveaxis(spacing, axis, 0)
    t = lambda value: jnp.asarray(value, dtype=q.dtype)
    al, bl, br = _reconstruct(q, spacing, order, nested, grid_type, t)
    n = c.shape[0] - 1
    qc = q[2:n + 4]
    qleft, qright = qc[:-1], qc[1:]
    positive = c > t(0)

    if abs(order) == 2:
        face = al[1:n + 2]
        left = qleft + (t(1) - c) * (face - qleft - c * (al[0:n + 1] + face - (qleft + qleft)))
        right = qright + (t(1) + c) * (face - qright + c * (face + al[2:n + 3] - (qright + qright)))
        flux = jnp.where(positive, left, right)
    elif order < 7:
        bl = al[:-1] - qc
        br = al[1:] - qc
        b0 = bl + br
        if abs(order) == 1:
            mask5 = jnp.abs(t(lim_fac) * b0) < jnp.abs(bl - br)
            use = mask5[:-1] | mask5[1:]
        elif abs(order) == 3 or abs(order) == 4:
            x0 = jnp.abs(b0)
            xt = jnp.abs(bl - br)
            mask5 = x0 < xt
            mask6 = t(3) * x0 < xt
            if abs(order) == 3:
                use = jnp.where(positive, mask5[:-1] | mask6[1:], mask6[:-1] | mask5[1:])
            else:
                use = (mask5[:-1] & mask5[1:]) | mask6[:-1] | mask6[1:]
        else:
            mask5 = bl * br < t(0) if order == 5 or order == -5 else t(3) * jnp.abs(b0) < jnp.abs(bl - br)
            if order == -5:
                da = br - bl
                a4 = -t(3) * b0
                curved = jnp.abs(da) < -a4
                safe_a4 = jnp.where(curved, a4, t(1))
                change = curved & (qc + t(0.25) / safe_a4 * da**2 + a4 * t(1.0 / 12.0) < t(0))
                flatten = change & ~mask5
                new_br = jnp.where(change & mask5 & (da > 0), -t(2) * bl, br)
                new_bl = jnp.where(change & mask5 & (da <= 0), -t(2) * br, bl)
                new_b0 = jnp.where(change & mask5 & (da > 0), -bl, jnp.where(change & mask5, -br, b0))
                bl = jnp.where(flatten, t(0), new_bl)
                br = jnp.where(flatten, t(0), new_br)
                b0 = jnp.where(flatten, t(0), new_b0)
            if (not nested) and grid_type < 3 and order not in (5, -5):
                edge_mask = bl * br < t(0)
                mask5 = mask5.at[0:2].set(edge_mask[0:2])
                mask5 = mask5.at[n:n + 2].set(edge_mask[n:n + 2])
            use = mask5[:-1] | mask5[1:]
        increment = jnp.where(positive,
                              (t(1) - c) * (br[:-1] - c * b0[:-1]),
                              (t(1) + c) * (bl[1:] + c * b0[1:]))
        base = jnp.where(positive, qleft, qright)
        flux = jnp.where(use, base + increment, base)
    elif order == 7:
        b0 = bl + br
        mask = bl * br < t(0)
        increment = jnp.where(positive,
                              (t(1) - c) * (br[:-1] - c * b0[:-1]),
                              (t(1) + c) * (bl[1:] + c * b0[1:]))
        base = jnp.where(positive, qleft, qright)
        flux = jnp.where(mask[:-1] | mask[1:], base + increment, base)
    else:
        left = qleft + (t(1) - c) * (br[:-1] - c * (bl[:-1] + br[:-1]))
        right = qright + (t(1) + c) * (bl[1:] + c * (bl[1:] + br[1:]))
        flux = jnp.where(positive, left, right)
    return jnp.moveaxis(flux, 0, axis)


def checked_compute(q, c, spacing, *, axis, order, nested, grid_type, lim_fac):
    qh, ch, dh = np.asarray(q), np.asarray(c), np.asarray(spacing)
    if axis not in (0, 1):
        raise ValueError('axis must be 0 or 1')
    if order not in tuple(range(1, 14)) + tuple(range(-6, 0)):
        raise ValueError('unsupported order')
    if grid_type not in (0, 3):
        raise ValueError('grid_type must be 0 or 3')
    if lim_fac != 1.5:
        raise ValueError('lim_fac must be 1.5')
    if qh.ndim != 2 or ch.ndim != 2 or dh.shape != qh.shape:
        raise ValueError('q, c and spacing must be two-dimensional with matching q and spacing shapes')
    if qh.shape[axis] != ch.shape[axis] + 5 or qh.shape[1 - axis] != ch.shape[1 - axis] or ch.shape[axis] < 7:
        raise ValueError('expected a full tile with n+6 reconstruction entries and n+1 faces, n >= 6')
    if qh.dtype not in (np.dtype('float32'), np.dtype('float64')) or ch.dtype != qh.dtype or dh.dtype != qh.dtype:
        raise TypeError('q, c and spacing must have the same float32 or float64 dtype')
    if not np.all(np.isfinite(qh)) or not np.all(np.isfinite(ch)) or not np.all(np.isfinite(dh)):
        raise ValueError('inputs must be finite')
    if np.any(np.abs(ch) > 1) or np.any(dh <= 0):
        raise ValueError('expected |c| <= 1 and positive spacing')
    cpu = jax.devices('cpu')[0]
    return compute(jax.device_put(qh, cpu), jax.device_put(ch, cpu), jax.device_put(dh, cpu),
                   axis=axis, order=order, nested=nested, grid_type=grid_type, lim_fac=lim_fac)
