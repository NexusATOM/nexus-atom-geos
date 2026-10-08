# Translated from FV3 tp_core_mod, distributed under the GNU Lesser
# General Public License, version 3 or (at your option) any later version.
# Copyright and license terms of the original FV3 source apply.

import jax
import jax.numpy as jnp


def _coefficient(value, dtype):
    return jnp.asarray(value, dtype=dtype)


def _ppm_flux(q, c, order, axis, dtype):
    """Periodic, nested-grid PPM on an array with three halos along axis."""
    q = jnp.moveaxis(q, axis, 0)
    one = _coefficient(1.0, dtype)
    zero = _coefficient(0.0, dtype)
    two = _coefficient(2.0, dtype)
    three = _coefficient(3.0, dtype)
    c = _coefficient(c, dtype)

    # Cell indices 2 through L+3 border the L+1 physical faces.
    center = q[2:-2]
    left_cell = center[:-1]
    right_cell = center[1:]

    if order in (1, 5):
        p1 = _coefficient(7.0 / 12.0, dtype)
        p2 = _coefficient(-1.0 / 12.0, dtype)
        interface = p1 * (q[1:-2] + q[2:-1]) + p2 * (q[:-3] + q[3:])
        bl = interface[:-1] - center
        br = interface[1:] - center
        b0 = bl + br
        if order == 1:
            lim_fac = _coefficient(1.5, dtype)
            enabled = jnp.abs(lim_fac * b0) < jnp.abs(bl - br)
        else:
            enabled = bl * br < zero

        positive = c > zero
        correction = jnp.where(
            positive,
            (one - c) * (br[:-1] - c * b0[:-1]),
            (one + c) * (bl[1:] + c * b0[1:]),
        )
        base = jnp.where(positive, left_cell, right_cell)
        flux = base + jnp.where(enabled[:-1] | enabled[1:], correction, zero)
    else:
        quarter = _coefficient(0.25, dtype)
        r3 = _coefficient(1.0 / 3.0, dtype)
        xt = quarter * (q[2:] - q[:-2])
        center_for_slope = q[1:-1]
        upper = (
            jnp.maximum(jnp.maximum(q[:-2], center_for_slope), q[2:])
            - center_for_slope
        )
        lower = center_for_slope - jnp.minimum(
            jnp.minimum(q[:-2], center_for_slope), q[2:]
        )
        magnitude = jnp.minimum(jnp.minimum(jnp.abs(xt), upper), lower)
        dm = jnp.where(xt < zero, -magnitude, magnitude)
        interface = (
            _coefficient(0.5, dtype) * (q[1:-2] + q[2:-1])
            + r3 * (dm[:-1] - dm[1:])
        )

        if order == 8:
            slope = two * dm[1:-1]
            left_magnitude = jnp.minimum(
                jnp.abs(slope), jnp.abs(interface[:-1] - center)
            )
            right_magnitude = jnp.minimum(
                jnp.abs(slope), jnp.abs(interface[1:] - center)
            )
            bl = -jnp.where(slope < zero, -left_magnitude, left_magnitude)
            br = jnp.where(slope < zero, -right_magnitude, right_magnitude)
        else:  # order == 10
            bl_initial = interface[:-1] - center
            br_initial = interface[1:] - center
            flat = (
                jnp.abs(dm[:-2]) + jnp.abs(dm[1:-1]) + jnp.abs(dm[2:])
                < _coefficient(1.0e-25, dtype)
            )
            curved = (
                jnp.abs(three * (bl_initial + br_initial))
                > jnp.abs(bl_initial - br_initial)
            )
            dq = two * (q[1:] - q[:-1])
            pmp_2 = dq[1:-2]
            lac_2 = pmp_2 - _coefficient(0.75, dtype) * dq[:-3]
            br_clipped = jnp.minimum(
                jnp.maximum(jnp.maximum(zero, pmp_2), lac_2),
                jnp.maximum(
                    br_initial,
                    jnp.minimum(jnp.minimum(zero, pmp_2), lac_2),
                ),
            )
            pmp_1 = -dq[2:-1]
            lac_1 = pmp_1 + _coefficient(0.75, dtype) * dq[3:]
            bl_clipped = jnp.minimum(
                jnp.maximum(jnp.maximum(zero, pmp_1), lac_1),
                jnp.maximum(
                    bl_initial,
                    jnp.minimum(jnp.minimum(zero, pmp_1), lac_1),
                ),
            )
            bl = jnp.where(flat, zero, jnp.where(curved, bl_clipped, bl_initial))
            br = jnp.where(flat, zero, jnp.where(curved, br_clipped, br_initial))

        flux = jnp.where(
            c > zero,
            left_cell
            + (one - c) * (br[:-1] - c * (bl[:-1] + br[:-1])),
            right_cell
            + (one + c) * (bl[1:] + c * (bl[1:] + br[1:])),
        )

    return jnp.moveaxis(flux, 0, axis)


def checked_compute(q, *, order, cx, cy, mass_mode, mass_scale):
    """Return C-order flattened FV3 x and y fluxes on a periodic grid."""
    if order not in (1, 5, 8, 10):
        raise ValueError("order must be 1, 5, 8, or 10")
    cpu = jax.devices("cpu")[0]
    q = jax.device_put(q, cpu)
    if q.ndim != 2 or q.shape[0] < 12 or q.shape[1] < 12:
        raise ValueError("q must have shape (n+6, m+6) with n,m >= 6")
    if q.dtype not in (jnp.float32, jnp.float64):
        raise TypeError("q must have float32 or float64 dtype")

    dtype = q.dtype
    cx = _coefficient(cx, dtype)
    cy = _coefficient(cy, dtype)
    inner_order = 8 if order == 10 else order

    # First directional intermediate: y transport, then x reconstruction.
    fy_inner = _ppm_flux(q, cy, inner_order, 1, dtype)
    fyy = cy * fy_inner
    q_i = q[:, 3:-3] + fyy[:, :-1] - fyy[:, 1:]
    fx_outer = _ppm_flux(q_i, cx, order, 0, dtype)

    # Second directional intermediate: x transport, then y reconstruction.
    fx_inner = _ppm_flux(q, cx, inner_order, 0, dtype)
    fxx = cx * fx_inner
    q_j = q[3:-3, :] + fxx[:-1, :] - fxx[1:, :]
    fy_outer = _ppm_flux(q_j, cy, order, 1, dtype)

    half = _coefficient(0.5, dtype)
    scale = _coefficient(mass_scale, dtype) if mass_mode else _coefficient(1.0, dtype)
    fx = half * (fx_outer + fx_inner[:, 3:-3]) * (cx * scale)
    fy = half * (fy_outer + fy_inner[3:-3, :]) * (cy * scale)
    return jnp.concatenate((fx.ravel(order="C"), fy.ravel(order="C")))
