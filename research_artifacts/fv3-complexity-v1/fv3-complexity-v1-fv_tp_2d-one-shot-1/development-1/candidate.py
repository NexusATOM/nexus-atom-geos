"""FV3 tp_core transport for the specified periodic Cartesian JAX interface.

Derived from the FV3 dynamical core's tp_core_mod, distributed under the
GNU Lesser General Public License, version 3 or (at your option) later.
Copyright and license notices in the original FV3 distribution apply.
"""

import jax
import jax.numpy as jnp


def _pert_ppm(a0, al, ar, iv):
    """Perturbation-form PPM constraint from tp_core_mod."""
    if iv == 0:
        a4 = -3.0 * (ar + al)
        da1 = ar - al
        interior = jnp.abs(da1) < -a4
        safe_a4 = jnp.where(interior, a4, 1.0)
        fmin = a0 + (0.25 / safe_a4) * (da1 ** 2) + a4 * (1.0 / 12.0)
        repair = interior & (fmin < 0.0)
        flatten = repair & (ar > 0.0) & (al > 0.0)
        new_ar = jnp.where(flatten, 0.0, jnp.where(repair & (da1 > 0.0), -2.0 * al, ar))
        new_al = jnp.where(flatten, 0.0, jnp.where(repair & (da1 <= 0.0), -2.0 * ar, al))
        return jnp.where(a0 <= 0.0, 0.0, new_al), jnp.where(a0 <= 0.0, 0.0, new_ar)

    opposed = al * ar < 0.0
    da1 = al - ar
    da2 = da1 ** 2
    a6da = 3.0 * (al + ar) * da1
    new_ar = jnp.where(a6da < -da2, -2.0 * al, ar)
    new_al = jnp.where(a6da > da2, -2.0 * ar, al)
    return jnp.where(opposed, new_al, 0.0), jnp.where(opposed, new_ar, 0.0)


def _ppm(q, c, order, axis):
    """Periodic nested-grid xppm or yppm; three halo cells along axis."""
    q = jnp.moveaxis(q, axis, 0)
    cell = q[2:-2]
    left_cell = q[2:-3]
    right_cell = q[3:-2]

    if order in (1, 5):
        al = (7.0 / 12.0) * (q[1:-2] + q[2:-1]) + (-1.0 / 12.0) * (q[:-4] + q[3:])
        bl = al[:-1] - cell
        br = al[1:] - cell
        b0 = bl + br
        if order == 1:
            active = jnp.abs(1.5 * b0) < jnp.abs(bl - br)
        else:
            active = bl * br < 0.0
        positive = c > 0.0
        base = jnp.where(positive, left_cell, right_cell)
        correction = jnp.where(
            positive,
            (1.0 - c) * (br[:-1] - c * b0[:-1]),
            (1.0 + c) * (bl[1:] + c * b0[1:]),
        )
        flux = jnp.where(active[:-1] | active[1:], base + correction, base)
    else:
        center = q[1:-1]
        slope = 0.25 * (q[2:] - q[:-2])
        bound = jnp.minimum(
            jnp.maximum(jnp.maximum(q[:-2], center), q[2:]) - center,
            center - jnp.minimum(jnp.minimum(q[:-2], center), q[2:]),
        )
        dm = jnp.copysign(jnp.minimum(jnp.abs(slope), bound), slope)
        al = 0.5 * (q[1:-2] + q[2:-1]) + (1.0 / 3.0) * (dm[:-1] - dm[1:])
        if order == 8:
            xt = 2.0 * dm[1:-1]
            bl = -jnp.copysign(jnp.minimum(jnp.abs(xt), jnp.abs(al[:-1] - cell)), xt)
            br = jnp.copysign(jnp.minimum(jnp.abs(xt), jnp.abs(al[1:] - cell)), xt)
        elif order == 10:
            bl = al[:-1] - cell
            br = al[1:] - cell
            dq = 2.0 * (q[1:] - q[:-1])
            pmp_2 = dq[1:-2]
            lac_2 = pmp_2 - 0.75 * dq[:-3]
            pmp_1 = -dq[2:-1]
            lac_1 = pmp_1 + 0.75 * dq[3:]
            limited_br = jnp.minimum(
                jnp.maximum(jnp.maximum(0.0, pmp_2), lac_2),
                jnp.maximum(br, jnp.minimum(jnp.minimum(0.0, pmp_2), lac_2)),
            )
            limited_bl = jnp.minimum(
                jnp.maximum(jnp.maximum(0.0, pmp_1), lac_1),
                jnp.maximum(bl, jnp.minimum(jnp.minimum(0.0, pmp_1), lac_1)),
            )
            flat = (jnp.abs(dm[:-2]) + jnp.abs(dm[1:-1]) + jnp.abs(dm[2:])) < jnp.asarray(1.0e-25, dtype=q.dtype)
            limit = jnp.abs(3.0 * (bl + br)) > jnp.abs(bl - br)
            bl = jnp.where(flat, 0.0, jnp.where(limit, limited_bl, bl))
            br = jnp.where(flat, 0.0, jnp.where(limit, limited_br, br))
        else:
            raise ValueError("order must be 1, 5, 8, or 10")

        flux = jnp.where(
            c > 0.0,
            left_cell + (1.0 - c) * (br[:-1] - c * (bl[:-1] + br[:-1])),
            right_cell + (1.0 + c) * (bl[1:] + c * (bl[1:] + br[1:])),
        )

    return jnp.moveaxis(flux, 0, axis)


def checked_compute(q, *, order, cx, cy, mass_mode, mass_scale):
    """Return C-order flattened FV3 x fluxes followed by y fluxes.

    q has shape (n+6, m+6), with physical cells q[3:-3, 3:-3].
    The supplied three-cell periodic halos are used directly.
    """
    q = jnp.asarray(q)
    if q.ndim != 2 or q.shape[0] < 12 or q.shape[1] < 12:
        raise ValueError("q must have shape (n+6, m+6) with n,m >= 6")
    if q.dtype not in (jnp.dtype("float32"), jnp.dtype("float64")):
        raise TypeError("q must be float32 or float64")
    if order not in (1, 5, 8, 10):
        raise ValueError("order must be 1, 5, 8, or 10")

    cx = jnp.asarray(cx, dtype=q.dtype)
    cy = jnp.asarray(cy, dtype=q.dtype)
    inner_order = 8 if order == 10 else order

    # First directional intermediate: y transport, then x reconstruction.
    fy_inner = _ppm(q, cy, inner_order, axis=1)
    fyy = cy * fy_inner
    q_i = (q[:, 3:-3] + fyy[:, :-1]) - fyy[:, 1:]
    fx_outer = _ppm(q_i, cx, order, axis=0)

    # Second directional intermediate: x transport, then y reconstruction.
    fx_inner = _ppm(q, cx, inner_order, axis=0)
    fxx = cx * fx_inner
    q_j = (q[3:-3, :] + fxx[:-1, :]) - fxx[1:, :]
    fy_outer = _ppm(q_j, cy, order, axis=1)

    if mass_mode:
        scale = jnp.asarray(mass_scale, dtype=q.dtype)
        x_weight = cx * scale
        y_weight = cy * scale
    else:
        x_weight = cx
        y_weight = cy

    fx = (0.5 * (fx_outer + fx_inner[:, 3:-3])) * x_weight
    fy = (0.5 * (fy_outer + fy_inner[3:-3, :])) * y_weight
    result = jnp.concatenate((jnp.ravel(fx, order="C"), jnp.ravel(fy, order="C")))
    return jax.device_put(result, jax.devices("cpu")[0])
