# Translation of FV3 tp_core_mod transport routines (fv_tp_2d, xppm,
# yppm, and the required PPM limiter branches).
#
# Copyright and license provenance: the supplied FV3 source is part of the
# FV3 dynamical core and is distributed under the GNU Lesser General Public
# License, version 3 or later. See the original FV3 source for the complete
# license notice.

import jax.numpy as jnp


def _ppm(q, c, order, axis, lim_fac):
    """Periodic, nested-grid PPM transport along one array axis.

    The transport axis has three halo cells on each side. The other axis may
    contain either physical cells or physical cells with halos.
    """
    a = jnp.moveaxis(q, axis, 0)
    cell = a[2:-2]                 # cells adjacent to requested faces
    left = a[1:-2]
    right = a[2:-1]

    if order < 7:
        al = (7.0 / 12.0) * (left + right) \
             + (-1.0 / 12.0) * (a[:-3] + a[3:])
        bl = al[:-1] - cell
        br = al[1:] - cell
        if order == 1:
            b0 = bl + br
            smooth = jnp.abs(lim_fac * b0) < jnp.abs(bl - br)
        elif order == 5:
            b0 = bl + br
            smooth = bl * br < 0.0
        else:
            raise ValueError('Supported orders are 1, 5, 8, and 10')
    elif order == 8 or order == 10:
        xt = 0.25 * (a[2:] - a[:-2])
        local_max = jnp.maximum(jnp.maximum(a[:-2], a[1:-1]), a[2:])
        local_min = jnp.minimum(jnp.minimum(a[:-2], a[1:-1]), a[2:])
        dm = jnp.copysign(
            jnp.minimum(jnp.minimum(jnp.abs(xt), local_max - a[1:-1]),
                        a[1:-1] - local_min), xt
        )
        al = 0.5 * (left + right) + (1.0 / 3.0) * (dm[:-1] - dm[1:])
        bl = al[:-1] - cell
        br = al[1:] - cell

        if order == 8:
            slope = 2.0 * dm[1:-1]
            bl = -jnp.copysign(jnp.minimum(jnp.abs(slope), jnp.abs(bl)), slope)
            br = jnp.copysign(jnp.minimum(jnp.abs(slope), jnp.abs(br)), slope)
        else:
            dq = 2.0 * (a[1:] - a[:-1])
            flat = (jnp.abs(dm[:-2]) + jnp.abs(dm[1:-1])
                    + jnp.abs(dm[2:])) < 1.0e-25
            curved = jnp.abs(3.0 * (bl + br)) > jnp.abs(bl - br)

            pmp2 = dq[1:-2]
            lac2 = pmp2 - 0.75 * dq[:-3]
            br_limit = jnp.minimum(
                jnp.maximum(jnp.maximum(0.0, pmp2), lac2),
                jnp.maximum(br, jnp.minimum(jnp.minimum(0.0, pmp2), lac2)),
            )
            pmp1 = -dq[2:-1]
            lac1 = pmp1 + 0.75 * dq[3:]
            bl_limit = jnp.minimum(
                jnp.maximum(jnp.maximum(0.0, pmp1), lac1),
                jnp.maximum(bl, jnp.minimum(jnp.minimum(0.0, pmp1), lac1)),
            )
            bl = jnp.where(flat, 0.0, jnp.where(curved, bl_limit, bl))
            br = jnp.where(flat, 0.0, jnp.where(curved, br_limit, br))
    else:
        raise ValueError('Supported orders are 1, 5, 8, and 10')

    positive = c > 0.0
    upstream_left = cell[:-1]
    upstream_right = cell[1:]
    left_flux = upstream_left + (1.0 - c) * (
        br[:-1] - c * (bl[:-1] + br[:-1])
    )
    right_flux = upstream_right + (1.0 + c) * (
        bl[1:] + c * (bl[1:] + br[1:])
    )
    if order < 7:
        active = smooth[:-1] | smooth[1:]
        base = jnp.where(positive, upstream_left, upstream_right)
        correction = jnp.where(positive, left_flux - upstream_left,
                               right_flux - upstream_right)
        flux = jnp.where(active, base + correction, base)
    else:
        flux = jnp.where(positive, left_flux, right_flux)
    return jnp.moveaxis(flux, 0, axis)


def checked_compute(q, *, order, cx, cy, mass_mode, mass_scale):
    """Return concatenated FV3 x and y fluxes for the specified periodic grid."""
    q = jnp.asarray(q)
    if q.ndim != 2 or q.shape[0] < 12 or q.shape[1] < 12:
        raise ValueError('q must have shape (n+6, m+6) with n,m >= 6')
    if order not in (1, 5, 8, 10):
        raise ValueError('Supported orders are 1, 5, 8, and 10')

    cx = jnp.asarray(cx, dtype=q.dtype)
    cy = jnp.asarray(cy, dtype=q.dtype)
    mass_scale = jnp.asarray(mass_scale, dtype=q.dtype)
    lim_fac = jnp.asarray(1.5, dtype=q.dtype)
    inner_order = 8 if order == 10 else order

    # First directional transport: y flux, then x flux from the y update.
    fy_inner = _ppm(q, cy, inner_order, 1, lim_fac)
    y_transport = cy * fy_inner
    q_i = q[:, 3:-3] + y_transport[:, :-1] - y_transport[:, 1:]
    fx_outer = _ppm(q_i, cx, order, 0, lim_fac)

    # Second directional transport: x flux, then y flux from the x update.
    fx_inner = _ppm(q, cx, inner_order, 0, lim_fac)
    x_transport = cx * fx_inner
    q_j = q[3:-3, :] + x_transport[:-1, :] - x_transport[1:, :]
    fy_outer = _ppm(q_j, cy, order, 1, lim_fac)

    x_multiplier = cx * mass_scale if mass_mode else cx
    y_multiplier = cy * mass_scale if mass_mode else cy
    fx = (0.5 * (fx_outer + fx_inner[:, 3:-3])) * x_multiplier
    fy = (0.5 * (fy_outer + fy_inner[3:-3, :])) * y_multiplier
    return jnp.concatenate((jnp.ravel(fx, order='C'),
                            jnp.ravel(fy, order='C')))
