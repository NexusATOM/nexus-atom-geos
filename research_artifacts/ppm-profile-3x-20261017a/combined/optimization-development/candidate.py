# SPDX-License-Identifier: LGPL-3.0-or-later
# Derived from the FV3 dynamical core tp_core_mod xppm, yppm, and pert_ppm.
# Original FV3 copyright and LGPL provenance remain with the source project.
"""JAX translation of the FV3 one-dimensional PPM flux reconstructions."""

from functools import partial

import jax
import jax.numpy as jnp
import numpy as np


def _signed_magnitude(magnitude, sign_source):
    # Fortran SIGN treats zero as a positive sign source.
    return jnp.where(sign_source >= 0, jnp.abs(magnitude), -jnp.abs(magnitude))


def _q(q, index):
    return q[index + 2]


def _dm(dm, index):
    return dm[index + 1]


def _weighted_edge(a, b, qa, qb):
    return ((2.0 * a + b) * qa - a * qb) / (a + b)


def _standard_constraint(bl, br):
    da1 = bl - br
    da2 = da1 * da1
    a6da = 3.0 * (bl + br) * da1
    opposite = bl * br < 0.0
    new_br = jnp.where(opposite & (a6da < -da2), -2.0 * bl, br)
    new_bl = jnp.where(opposite & (a6da > da2), -2.0 * br, bl)
    return jnp.where(opposite, new_bl, 0.0), jnp.where(opposite, new_br, 0.0)


def _positive_constraint(q0, bl, br):
    # pert_ppm with iv=0. The denominator is only used in a masked expression.
    a4 = -3.0 * (br + bl)
    da1 = br - bl
    interior = jnp.abs(da1) < -a4
    denominator = jnp.where(interior, a4, 1.0)
    fmin = q0 + 0.25 / denominator * da1 * da1 + a4 * (1.0 / 12.0)
    change = (q0 > 0.0) & interior & (fmin < 0.0)
    flatten = change & (br > 0.0) & (bl > 0.0)
    new_br = jnp.where(flatten, 0.0, jnp.where(change & (da1 > 0.0), -2.0 * bl, br))
    new_bl = jnp.where(flatten, 0.0, jnp.where(change & (da1 <= 0.0), -2.0 * br, bl))
    return jnp.where(q0 <= 0.0, 0.0, new_bl), jnp.where(q0 <= 0.0, 0.0, new_br)


def _edge_midpoint(q, spacing, n, upper):
    if upper:
        left = _weighted_edge(_q(spacing, n), _q(spacing, n - 1),
                              _q(q, n), _q(q, n - 1))
        right = _weighted_edge(_q(spacing, n + 1), _q(spacing, n + 2),
                               _q(q, n + 1), _q(q, n + 2))
    else:
        left = _weighted_edge(_q(spacing, 0), _q(spacing, -1),
                              _q(q, 0), _q(q, -1))
        right = _weighted_edge(_q(spacing, 1), _q(spacing, 2),
                               _q(q, 1), _q(q, 2))
    return 0.5 * (left + right)


def _linear_interfaces(q, spacing, n, cubed):
    # al(i), i=0..n+2; q's leading coordinate is Fortran index -2.
    al = ((7.0 / 12.0) * (q[1:n + 4] + q[2:n + 5])
          - (1.0 / 12.0) * (q[0:n + 3] + q[3:n + 6]))
    if cubed:
        c1, c2, c3 = -2.0 / 14.0, 11.0 / 14.0, 5.0 / 14.0
        al = al.at[0].set(c1 * _q(q, -2) + c2 * _q(q, -1) + c3 * _q(q, 0))
        al = al.at[1].set(_edge_midpoint(q, spacing, n, False))
        al = al.at[2].set(c3 * _q(q, 1) + c2 * _q(q, 2) + c1 * _q(q, 3))
        al = al.at[n].set(c1 * _q(q, n - 2) + c2 * _q(q, n - 1) + c3 * _q(q, n))
        al = al.at[n + 1].set(_edge_midpoint(q, spacing, n, True))
        al = al.at[n + 2].set(c3 * _q(q, n + 1) + c2 * _q(q, n + 2)
                              + c1 * _q(q, n + 3))
    return al


def _monotone_edges(q, spacing, dm, al, bl, br, n):
    s11, s14, s15 = 11.0 / 14.0, 4.0 / 7.0, 3.0 / 14.0
    bl = bl.at[0].set(s14 * _dm(dm, -1) + s11 * (_q(q, -1) - _q(q, 0)))
    midpoint = _edge_midpoint(q, spacing, n, False)
    lower_values = q[1:5]
    midpoint = jnp.maximum(midpoint, jnp.min(lower_values, axis=0))
    midpoint = jnp.minimum(midpoint, jnp.max(lower_values, axis=0))
    br = br.at[0].set(midpoint - _q(q, 0))
    bl = bl.at[1].set(midpoint - _q(q, 1))
    transition = s15 * _q(q, 1) + s11 * _q(q, 2) - s14 * _dm(dm, 2)
    br = br.at[1].set(transition - _q(q, 1))
    bl = bl.at[2].set(transition - _q(q, 2))
    br = br.at[2].set(al[3] - _q(q, 2))
    edge_bl, edge_br = _standard_constraint(bl[0:3], br[0:3])
    bl = bl.at[0:3].set(edge_bl)
    br = br.at[0:3].set(edge_br)

    bl = bl.at[n - 1].set(al[n - 1] - _q(q, n - 1))
    transition = (s15 * _q(q, n) + s11 * _q(q, n - 1)
                  + s14 * _dm(dm, n - 1))
    br = br.at[n - 1].set(transition - _q(q, n - 1))
    bl = bl.at[n].set(transition - _q(q, n))
    midpoint = _edge_midpoint(q, spacing, n, True)
    upper_values = q[n + 1:n + 5]
    midpoint = jnp.maximum(midpoint, jnp.min(upper_values, axis=0))
    midpoint = jnp.minimum(midpoint, jnp.max(upper_values, axis=0))
    br = br.at[n].set(midpoint - _q(q, n))
    bl = bl.at[n + 1].set(midpoint - _q(q, n + 1))
    br = br.at[n + 1].set(s11 * (_q(q, n + 2) - _q(q, n + 1))
                              - s14 * _dm(dm, n + 2))
    edge_bl, edge_br = _standard_constraint(bl[n - 1:n + 2], br[n - 1:n + 2])
    bl = bl.at[n - 1:n + 2].set(edge_bl)
    br = br.at[n - 1:n + 2].set(edge_br)
    return bl, br


def _monotone_reconstruction(q, spacing, n, order, cubed):
    qm = q[0:n + 4]
    qc = q[1:n + 5]
    qp = q[2:n + 6]
    xt = 0.25 * (qp - qm)
    limited = jnp.minimum(jnp.abs(xt),
                          jnp.maximum(jnp.maximum(qm, qc), qp) - qc)
    limited = jnp.minimum(limited,
                          qc - jnp.minimum(jnp.minimum(qm, qc), qp))
    dm = _signed_magnitude(limited, xt)
    al = (0.5 * (q[1:n + 4] + q[2:n + 5])
          + (1.0 / 3.0) * (dm[0:n + 3] - dm[1:n + 4]))
    qcell = q[2:n + 4]
    bl = al[:-1] - qcell
    br = al[1:] - qcell

    if order == 8 or order == 11:
        factor = 2.0 if order == 8 else 1.5
        slope = factor * dm[1:n + 3]
        bl = -_signed_magnitude(jnp.minimum(jnp.abs(slope), jnp.abs(bl)), slope)
        br = _signed_magnitude(jnp.minimum(jnp.abs(slope), jnp.abs(br)), slope)
    elif order == 10:
        dq = 2.0 * (q[1:n + 6] - q[0:n + 5])
        near = (jnp.abs(dm[0:n + 2]) + jnp.abs(dm[1:n + 3])
                + jnp.abs(dm[2:n + 4])) < 1.0e-25
        curved = jnp.abs(3.0 * (bl + br)) > jnp.abs(bl - br)
        pmp2 = dq[1:n + 3]
        lac2 = pmp2 - 0.75 * dq[0:n + 2]
        new_br = jnp.minimum(jnp.maximum(jnp.maximum(0.0, pmp2), lac2),
                             jnp.maximum(br, jnp.minimum(jnp.minimum(0.0, pmp2), lac2)))
        pmp1 = -dq[2:n + 4]
        lac1 = pmp1 + 0.75 * dq[3:n + 5]
        new_bl = jnp.minimum(jnp.maximum(jnp.maximum(0.0, pmp1), lac1),
                             jnp.maximum(bl, jnp.minimum(jnp.minimum(0.0, pmp1), lac1)))
        bl = jnp.where(near, 0.0, jnp.where(curved, new_bl, bl))
        br = jnp.where(near, 0.0, jnp.where(curved, new_br, br))
    elif order == 7 or order == 12:
        da1 = br - bl
        a4 = -3.0 * (bl + br)
        interior = jnp.abs(da1) < -a4
        denominator = jnp.where(interior, a4, 1.0)
        fmin = qcell + 0.25 / denominator * da1 * da1 + a4 * (1.0 / 12.0)
        change = interior & (fmin < 0.0)
        flatten = change & (br * bl > 0.0)
        new_br = jnp.where(flatten, 0.0,
                           jnp.where(change & (da1 > 0.0), -2.0 * bl, br))
        new_bl = jnp.where(flatten, 0.0,
                           jnp.where(change & (da1 <= 0.0), -2.0 * br, bl))
        bl, br = new_bl, new_br
    elif order == 9 or order == 13:
        bl, br = _positive_constraint(qcell, bl, br)

    if cubed:
        bl, br = _monotone_edges(q, spacing, dm, al, bl, br, n)
    return bl, br


def _linear_flux(q, c, spacing, n, order, cubed, lim_fac):
    al = _linear_interfaces(q, spacing, n, cubed)
    if order < 0:
        al = jnp.maximum(0.0, al)
    magnitude = abs(order)
    qcell = q[2:n + 4]
    qleft, qright = qcell[:-1], qcell[1:]

    if magnitude == 2:
        left = qleft + (1.0 - c) * (
            al[1:n + 2] - qleft
            - c * (al[0:n + 1] + al[1:n + 2] - (qleft + qleft)))
        right = qright + (1.0 + c) * (
            al[1:n + 2] - qright
            + c * (al[1:n + 2] + al[2:n + 3] - (qright + qright)))
        return jnp.where(c > 0.0, left, right)

    bl = al[:-1] - qcell
    br = al[1:] - qcell
    b0 = bl + br
    if magnitude == 1:
        smooth = jnp.abs(lim_fac * b0) < jnp.abs(bl - br)
    elif magnitude == 3 or magnitude == 4:
        smooth5 = jnp.abs(b0) < jnp.abs(bl - br)
        smooth6 = 3.0 * jnp.abs(b0) < jnp.abs(bl - br)
    elif order == 5 or order == -5:
        smooth = bl * br < 0.0
        if order == -5:
            da1 = br - bl
            a4 = -3.0 * b0
            interior = jnp.abs(da1) < -a4
            denominator = jnp.where(interior, a4, 1.0)
            fmin = qcell + 0.25 / denominator * da1 * da1 + a4 * (1.0 / 12.0)
            change = interior & (fmin < 0.0)
            flatten = change & ~smooth
            new_br = jnp.where(flatten, 0.0,
                               jnp.where(change & smooth & (da1 > 0.0), -2.0 * bl, br))
            new_bl = jnp.where(flatten, 0.0,
                               jnp.where(change & smooth & (da1 <= 0.0), -2.0 * br, bl))
            bl, br = new_bl, new_br
            b0 = bl + br
    else:
        smooth = 3.0 * jnp.abs(b0) < jnp.abs(bl - br)
        if cubed:
            smooth = smooth.at[0:2].set((bl * br < 0.0)[0:2])
            smooth = smooth.at[n:n + 2].set((bl * br < 0.0)[n:n + 2])

    positive = c > 0.0
    base = jnp.where(positive, qleft, qright)
    correction_left = (1.0 - c) * (br[:-1] - c * b0[:-1])
    correction_right = (1.0 + c) * (bl[1:] + c * b0[1:])
    correction = jnp.where(positive, correction_left, correction_right)
    if magnitude == 3:
        apply = jnp.where(positive,
                          smooth5[:-1] | smooth6[1:],
                          smooth6[:-1] | smooth5[1:])
    elif magnitude == 4:
        apply = ((smooth5[:-1] & smooth5[1:])
                 | smooth6[:-1] | smooth6[1:])
    else:
        apply = smooth[:-1] | smooth[1:]
    return jnp.where(apply, base + correction, base)


def _monotone_flux(q, c, spacing, n, order, cubed):
    bl, br = _monotone_reconstruction(q, spacing, n, order, cubed)
    qleft, qright = q[2:n + 3], q[3:n + 4]
    positive = c > 0.0
    left = qleft + (1.0 - c) * (br[:-1] - c * (bl[:-1] + br[:-1]))
    right = qright + (1.0 + c) * (bl[1:] + c * (bl[1:] + br[1:]))
    if order == 7:
        smooth = bl * br < 0.0
        apply = smooth[:-1] | smooth[1:]
        base = jnp.where(positive, qleft, qright)
        return jnp.where(apply, jnp.where(positive, left, right), base)
    return jnp.where(positive, left, right)


def _axis_slice(a, start, stop, axis):
    # The order-9 path retains the caller's layout. Each slice is a view of
    # neighboring cells in the reconstruction direction.
    if axis == 0:
        return a[start:stop, :]
    return a[:, start:stop]


def _order9_dm(qm, qc, qp):
    xt = 0.25 * (qp - qm)
    limited = jnp.minimum(jnp.abs(xt),
                          jnp.maximum(jnp.maximum(qm, qc), qp) - qc)
    limited = jnp.minimum(limited,
                          qc - jnp.minimum(jnp.minimum(qm, qc), qp))
    return _signed_magnitude(limited, xt)


def _order9_resident(q, c, axis):
    """Direct local-stencil form for nested or periodic order 9.

    Cells 0..n+1 are reconstructed once; the flux then selects adjacent
    reconstructions. Keeping the original axis avoids explicit moveaxis
    operations and exposes the shared stencil to the compiler.
    """
    n = c.shape[axis] - 1
    qm2 = _axis_slice(q, 0, n + 2, axis)
    qm1 = _axis_slice(q, 1, n + 3, axis)
    qc = _axis_slice(q, 2, n + 4, axis)
    qp1 = _axis_slice(q, 3, n + 5, axis)
    qp2 = _axis_slice(q, 4, n + 6, axis)

    dm_prev = _order9_dm(qm2, qm1, qc)
    dm_cell = _order9_dm(qm1, qc, qp1)
    dm_next = _order9_dm(qc, qp1, qp2)
    al_left = 0.5 * (qm1 + qc) + (1.0 / 3.0) * (dm_prev - dm_cell)
    al_right = 0.5 * (qc + qp1) + (1.0 / 3.0) * (dm_cell - dm_next)
    bl = al_left - qc
    br = al_right - qc
    bl, br = _positive_constraint(qc, bl, br)

    qleft = _axis_slice(qc, 0, n + 1, axis)
    qright = _axis_slice(qc, 1, n + 2, axis)
    bl_left = _axis_slice(bl, 0, n + 1, axis)
    br_left = _axis_slice(br, 0, n + 1, axis)
    bl_right = _axis_slice(bl, 1, n + 2, axis)
    br_right = _axis_slice(br, 1, n + 2, axis)
    left = qleft + (1.0 - c) * (br_left - c * (bl_left + br_left))
    right = qright + (1.0 + c) * (bl_right + c * (bl_right + br_right))
    return jnp.where(c > 0.0, left, right)


@partial(jax.jit, static_argnames=("axis", "order", "nested", "grid_type", "lim_fac"))
def compute(q, c, spacing, *, axis, order, nested, grid_type, lim_fac):
    """Resident-input JAX path. Inputs are already JAX arrays."""
    cubed = (not nested) and grid_type < 3
    if order == 9 and not cubed:
        return _order9_resident(q, c, axis)

    q_lines = jnp.moveaxis(q, axis, 0)
    c_lines = jnp.moveaxis(c, axis, 0)
    spacing_lines = jnp.moveaxis(spacing, axis, 0)
    n = c_lines.shape[0] - 1
    if order < 7:
        flux = _linear_flux(q_lines, c_lines, spacing_lines, n,
                            order, cubed, lim_fac)
    else:
        flux = _monotone_flux(q_lines, c_lines, spacing_lines, n,
                              order, cubed)
    return jnp.moveaxis(flux, 0, axis)


def checked_compute(q, c, spacing, *, axis, order, nested, grid_type, lim_fac):
    """Validate NumPy inputs and return a JAX CPU array shaped like c."""
    if type(axis) is not int or axis not in (0, 1):
        raise ValueError("axis must be 0 or 1")
    if type(order) is not int or order not in (*range(-6, 0), *range(1, 14)):
        raise ValueError("order must be -6..-1 or 1..13")
    if type(nested) is not bool:
        raise ValueError("nested must be bool")
    if type(grid_type) is not int or grid_type not in (0, 3):
        raise ValueError("grid_type must be 0 or 3")
    if lim_fac != 1.5:
        raise ValueError("lim_fac must be 1.5")
    arrays = tuple(np.asarray(value) for value in (q, c, spacing))
    q_host, c_host, spacing_host = arrays
    if any(a.ndim != 2 for a in arrays):
        raise ValueError("q, c, and spacing must be two-dimensional")
    if any(a.dtype not in (np.dtype("float32"), np.dtype("float64")) for a in arrays):
        raise TypeError("q, c, and spacing must be float32 or float64")
    if q_host.dtype != c_host.dtype or q_host.dtype != spacing_host.dtype:
        raise TypeError("q, c, and spacing must have the same dtype")
    if q_host.shape != spacing_host.shape:
        raise ValueError("q and spacing must have the same shape")
    other_axis = 1 - axis
    if q_host.shape[other_axis] != c_host.shape[other_axis]:
        raise ValueError("the independent dimension must match")
    if c_host.shape[axis] < 7 or q_host.shape[axis] != c_host.shape[axis] + 5:
        raise ValueError("the reconstruction axis requires n >= 6 and n+6 cells")
    if not np.all(np.isfinite(c_host) & (np.abs(c_host) <= 1.0)):
        raise ValueError("Courant numbers must be finite with absolute value <= 1")
    if not np.all(np.isfinite(spacing_host) & (spacing_host > 0.0)):
        raise ValueError("spacing must be finite and positive")
    cpu = jax.devices("cpu")[0]
    q_device, c_device, spacing_device = (jax.device_put(a, cpu) for a in arrays)
    return compute(q_device, c_device, spacing_device,
                   axis=axis, order=order, nested=nested,
                   grid_type=grid_type, lim_fac=lim_fac)
