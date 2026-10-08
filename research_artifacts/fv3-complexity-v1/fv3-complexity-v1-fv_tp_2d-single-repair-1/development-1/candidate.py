"""JAX translation of the FV3 tp_core_mod transport path.

The supplied FV3 source is distributed under the GNU Lesser General Public
License, version 3 or later. This module retains that provenance. It implements
the specified uniform, periodic, nested-grid subset of fv_tp_2d.
"""

import jax
import jax.numpy as jnp


def _constant(value, dtype):
    return jnp.asarray(value, dtype=dtype)


def _ratio(numerator, denominator, dtype):
    return _constant(numerator, dtype) / _constant(denominator, dtype)


def _ppm(q, c, order, axis):
    """Return face values along one axis, with three halo cells per side."""
    q = jnp.moveaxis(q, axis, 0)
    dtype = q.dtype
    zero = _constant(0, dtype)
    one = _constant(1, dtype)
    two = _constant(2, dtype)
    three = _constant(3, dtype)
    half = _ratio(1, 2, dtype)

    # Face indices 2..N+4 reconstruct cells 2..N+3. The resulting
    # transport faces have indices 3..N+3.
    if order in (1, 5):
        p1 = _ratio(7, 12, dtype)
        p2 = -_ratio(1, 12, dtype)
        al = p1 * (q[1:-2] + q[2:-1]) + p2 * (q[:-3] + q[3:])
    else:
        r3 = _ratio(1, 3, dtype)
        qm = q[:-2]
        qc = q[1:-1]
        qp = q[2:]
        xt = _ratio(1, 4, dtype) * (qp - qm)
        mag = jnp.minimum(
            jnp.minimum(jnp.abs(xt), jnp.maximum(jnp.maximum(qm, qc), qp) - qc),
            qc - jnp.minimum(jnp.minimum(qm, qc), qp),
        )
        dm = jnp.where(xt < zero, -mag, mag)
        al = half * (q[1:-2] + q[2:-1]) + r3 * (dm[:-1] - dm[1:])

    cell = q[2:-2]
    bl = al[:-1] - cell
    br = al[1:] - cell

    if order == 8:
        slope = two * dm[1:-1]
        bl_mag = jnp.minimum(jnp.abs(slope), jnp.abs(bl))
        br_mag = jnp.minimum(jnp.abs(slope), jnp.abs(br))
        signed_bl = jnp.where(slope < zero, -bl_mag, bl_mag)
        signed_br = jnp.where(slope < zero, -br_mag, br_mag)
        bl = -signed_bl
        br = signed_br
    elif order == 10:
        near_zero = _constant(1.0e-25, dtype)
        flat = (
            jnp.abs(dm[:-2]) + jnp.abs(dm[1:-1]) + jnp.abs(dm[2:])
        ) < near_zero
        curved = jnp.abs(three * (bl + br)) > jnp.abs(bl - br)
        dq = two * (q[1:] - q[:-1])
        three_quarters = _ratio(3, 4, dtype)

        pmp_2 = dq[1:-2]
        lac_2 = pmp_2 - three_quarters * dq[:-3]
        br_limited = jnp.minimum(
            jnp.maximum(jnp.maximum(zero, pmp_2), lac_2),
            jnp.maximum(br, jnp.minimum(jnp.minimum(zero, pmp_2), lac_2)),
        )
        pmp_1 = -dq[2:-1]
        lac_1 = pmp_1 + three_quarters * dq[3:]
        bl_limited = jnp.minimum(
            jnp.maximum(jnp.maximum(zero, pmp_1), lac_1),
            jnp.maximum(bl, jnp.minimum(jnp.minimum(zero, pmp_1), lac_1)),
        )
        br = jnp.where(flat, zero, jnp.where(curved, br_limited, br))
        bl = jnp.where(flat, zero, jnp.where(curved, bl_limited, bl))

    positive = c > zero
    left = cell[:-1]
    right = cell[1:]
    left_correction = (one - c) * (br[:-1] - c * (bl[:-1] + br[:-1]))
    right_correction = (one + c) * (bl[1:] + c * (bl[1:] + br[1:]))
    donor = jnp.where(positive, left, right)
    correction = jnp.where(positive, left_correction, right_correction)

    if order == 1:
        limiter = _ratio(3, 2, dtype)
        smooth = jnp.abs(limiter * (bl + br)) < jnp.abs(bl - br)
        enabled = jnp.logical_or(smooth[:-1], smooth[1:])
        result = jnp.where(enabled, donor + correction, donor)
    elif order == 5:
        smooth = bl * br < zero
        enabled = jnp.logical_or(smooth[:-1], smooth[1:])
        result = jnp.where(enabled, donor + correction, donor)
    else:
        result = donor + correction

    return jnp.moveaxis(result, 0, axis)


def checked_compute(q, *, order, cx, cy, mass_mode, mass_scale):
    """Compute the specified FV3 flux vector for a periodic Cartesian tile.

    q has shape (n+6, m+6), including three periodic halo cells on each side.
    The result concatenates C-order flattened x faces (n+1, m) and y faces
    (n, m+1), and is placed on a JAX CPU device.
    """
    q = jnp.asarray(q)
    if q.ndim != 2 or q.shape[0] < 12 or q.shape[1] < 12:
        raise ValueError("q must have shape (n+6, m+6) with n,m >= 6")
    if q.dtype.name not in ("float32", "float64"):
        raise TypeError("q must have float32 or float64 dtype")
    if order not in (1, 5, 8, 10):
        raise ValueError("order must be 1, 5, 8, or 10")

    dtype = q.dtype
    cx = _constant(cx, dtype)
    cy = _constant(cy, dtype)
    mass_scale = _constant(mass_scale, dtype)
    half = _ratio(1, 2, dtype)
    inner_order = 8 if order == 10 else order

    # Y transport first, followed by the transverse X reconstruction.
    fy_inner = _ppm(q, cy, inner_order, axis=1)
    q_i = q[:, 3:-3] + cy * (fy_inner[:, :-1] - fy_inner[:, 1:])
    fx_outer = _ppm(q_i, cx, order, axis=0)

    # X transport first, followed by the transverse Y reconstruction.
    fx_inner = _ppm(q, cx, inner_order, axis=0)
    q_j = q[3:-3, :] + cx * (fx_inner[:-1, :] - fx_inner[1:, :])
    fy_outer = _ppm(q_j, cy, order, axis=1)

    if mass_mode:
        x_weight = cx * mass_scale
        y_weight = cy * mass_scale
    else:
        x_weight = cx
        y_weight = cy

    fx = (half * (fx_outer + fx_inner[:, 3:-3])) * x_weight
    fy = (half * (fy_outer + fy_inner[3:-3, :])) * y_weight
    vector = jnp.concatenate((jnp.ravel(fx), jnp.ravel(fy)))
    return jax.device_put(vector, jax.devices("cpu")[0])
