"""JAX translation of the pinned FV3 tp_core_mod xppm and yppm routines.

The source is part of the FV3 dynamical core and is distributed under the
GNU Lesser General Public License, version 3 or later, as described in the
supplied Fortran source. This module retains that provenance.

Array layout uses zero-based Python indices for the normalized Fortran tile:
q and spacing cover -2:n+3; c covers 1:n+1. For axis=1 the tile is
transposed. The other dimension has length m.
"""

from functools import partial

import jax
import jax.numpy as jnp
import numpy as np


_P1 = 7.0 / 12.0
_P2 = -1.0 / 12.0
_C1 = -2.0 / 14.0
_C2 = 11.0 / 14.0
_C3 = 5.0 / 14.0
_R3 = 1.0 / 3.0
_R12 = 1.0 / 12.0
_S11 = 11.0 / 14.0
_S14 = 4.0 / 7.0
_S15 = 3.0 / 14.0


def _standard_constraint(bl, br):
    """pert_ppm with iv=1, applied elementwise."""
    opposite = bl * br < 0.0
    da1 = bl - br
    da2 = da1 * da1
    a6da = 3.0 * (bl + br) * da1
    new_br = jnp.where(a6da < -da2, -2.0 * bl, br)
    new_bl = jnp.where(a6da > da2, -2.0 * br, bl)
    return jnp.where(opposite, new_bl, 0.0), jnp.where(opposite, new_br, 0.0)


def _positive_constraint(q0, bl, br):
    """pert_ppm with iv=0, applied elementwise."""
    a4 = -3.0 * (br + bl)
    da1 = br - bl
    safe_a4 = jnp.where(a4 != 0.0, a4, 1.0)
    minimum = q0 + (0.25 / safe_a4) * da1**2 + a4 * _R12
    repair = (jnp.abs(da1) < -a4) & (minimum < 0.0)
    both_positive = (br > 0.0) & (bl > 0.0)
    new_br = jnp.where(both_positive, 0.0, jnp.where(da1 > 0.0, -2.0 * bl, br))
    new_bl = jnp.where(both_positive, 0.0, jnp.where(da1 > 0.0, bl, -2.0 * br))
    return (jnp.where(q0 <= 0.0, 0.0, jnp.where(repair, new_bl, bl)),
            jnp.where(q0 <= 0.0, 0.0, jnp.where(repair, new_br, br)))


def _local_positive_constraint(q0, bl, br):
    """The distinct inline constraint used for orders 7 and 12."""
    a4 = -3.0 * (bl + br)
    da1 = br - bl
    safe_a4 = jnp.where(a4 != 0.0, a4, 1.0)
    minimum = q0 + (0.25 / safe_a4) * da1**2 + a4 * _R12
    repair = (jnp.abs(da1) < -a4) & (minimum < 0.0)
    same_sign = bl * br > 0.0
    new_br = jnp.where(same_sign, 0.0, jnp.where(da1 > 0.0, -2.0 * bl, br))
    new_bl = jnp.where(same_sign, 0.0, jnp.where(da1 > 0.0, bl, -2.0 * br))
    return jnp.where(repair, new_bl, bl), jnp.where(repair, new_br, br)


def _limited_slope(q):
    """dm indexed from Fortran -1 through n+2."""
    qm = q[:-2]
    q0 = q[1:-1]
    qp = q[2:]
    xt = 0.25 * (qp - qm)
    bound = jnp.minimum(jnp.maximum(jnp.maximum(qm, q0), qp) - q0,
                        q0 - jnp.minimum(jnp.minimum(qm, q0), qp))
    return jnp.copysign(jnp.minimum(jnp.abs(xt), bound), xt)


def _low_edge_interfaces(al, q, spacing, n):
    """Replace the three interfaces at each cubed-sphere edge."""
    al = al.at[0].set(_C1 * q[0] + _C2 * q[1] + _C3 * q[2])
    left_a = (((2.0 * spacing[2] + spacing[1]) * q[2]
               - spacing[2] * q[1]) / (spacing[1] + spacing[2]))
    left_b = (((2.0 * spacing[3] + spacing[4]) * q[3]
               - spacing[3] * q[4]) / (spacing[3] + spacing[4]))
    al = al.at[1].set(0.5 * (left_a + left_b))
    al = al.at[2].set(_C3 * q[3] + _C2 * q[4] + _C1 * q[5])

    al = al.at[n].set(_C1 * q[n] + _C2 * q[n + 1] + _C3 * q[n + 2])
    right_a = (((2.0 * spacing[n + 2] + spacing[n + 1]) * q[n + 2]
                - spacing[n + 2] * q[n + 1])
               / (spacing[n + 1] + spacing[n + 2]))
    right_b = (((2.0 * spacing[n + 3] + spacing[n + 4]) * q[n + 3]
                - spacing[n + 3] * q[n + 4])
               / (spacing[n + 3] + spacing[n + 4]))
    al = al.at[n + 1].set(0.5 * (right_a + right_b))
    al = al.at[n + 2].set(_C3 * q[n + 3] + _C2 * q[n + 4] + _C1 * q[n + 5])
    return al


def _high_edge_perturbations(bl, br, q, spacing, dm, al, n):
    """Install boundary perturbations and apply pert_ppm(iv=1) to them."""
    # dm[k+1] represents the Fortran slope dm(k).
    bl = bl.at[0].set(_S14 * dm[0] + _S11 * (q[1] - q[2]))
    left_a = (((2.0 * spacing[2] + spacing[1]) * q[2]
               - spacing[2] * q[1]) / (spacing[1] + spacing[2]))
    left_b = (((2.0 * spacing[3] + spacing[4]) * q[3]
               - spacing[3] * q[4]) / (spacing[3] + spacing[4]))
    xt = 0.5 * (left_a + left_b)
    local_min = jnp.minimum(jnp.minimum(q[1], q[2]), jnp.minimum(q[3], q[4]))
    local_max = jnp.maximum(jnp.maximum(q[1], q[2]), jnp.maximum(q[3], q[4]))
    xt = jnp.minimum(jnp.maximum(xt, local_min), local_max)
    br = br.at[0].set(xt - q[2])
    bl = bl.at[1].set(xt - q[3])
    xt = _S15 * q[3] + _S11 * q[4] - _S14 * dm[3]
    br = br.at[1].set(xt - q[3])
    bl = bl.at[2].set(xt - q[4])
    br = br.at[2].set(al[3] - q[4])

    bl = bl.at[n - 1].set(al[n - 1] - q[n + 1])
    xt = _S15 * q[n + 2] + _S11 * q[n + 1] + _S14 * dm[n]
    br = br.at[n - 1].set(xt - q[n + 1])
    bl = bl.at[n].set(xt - q[n + 2])
    right_a = (((2.0 * spacing[n + 2] + spacing[n + 1]) * q[n + 2]
                - spacing[n + 2] * q[n + 1])
               / (spacing[n + 1] + spacing[n + 2]))
    right_b = (((2.0 * spacing[n + 3] + spacing[n + 4]) * q[n + 3]
                - spacing[n + 3] * q[n + 4])
               / (spacing[n + 3] + spacing[n + 4]))
    xt = 0.5 * (right_a + right_b)
    local_min = jnp.minimum(jnp.minimum(q[n + 1], q[n + 2]),
                            jnp.minimum(q[n + 3], q[n + 4]))
    local_max = jnp.maximum(jnp.maximum(q[n + 1], q[n + 2]),
                            jnp.maximum(q[n + 3], q[n + 4]))
    xt = jnp.minimum(jnp.maximum(xt, local_min), local_max)
    br = br.at[n].set(xt - q[n + 2])
    bl = bl.at[n + 1].set(xt - q[n + 3])
    br = br.at[n + 1].set(_S11 * (q[n + 4] - q[n + 3]) - _S14 * dm[n + 3])

    left_bl, left_br = _standard_constraint(bl[:3], br[:3])
    right_bl, right_br = _standard_constraint(bl[n - 1:n + 2],
                                               br[n - 1:n + 2])
    bl = bl.at[:3].set(left_bl)
    br = br.at[:3].set(left_br)
    bl = bl.at[n - 1:n + 2].set(right_bl)
    br = br.at[n - 1:n + 2].set(right_br)
    return bl, br


def _low_order(q, spacing, n, order, boundary, lim_fac):
    # al[k] is the interface at Fortran index k, 0 <= k <= n+2.
    al = (_P1 * (q[1:-2] + q[2:-1])
          + _P2 * (q[:-3] + q[3:]))
    if boundary:
        al = _low_edge_interfaces(al, q, spacing, n)
    if order < 0:
        al = jnp.maximum(al, 0.0)

    q0 = q[2:n + 4]
    bl = al[:-1] - q0
    br = al[1:] - q0
    b0 = bl + br
    mode = abs(order)
    if mode == 2:
        return al, bl, br, b0, None

    if mode == 1:
        smooth = jnp.abs(lim_fac * b0) < jnp.abs(bl - br)
    elif mode == 3 or mode == 4:
        smooth = jnp.abs(b0) < jnp.abs(bl - br)
        very_smooth = 3.0 * jnp.abs(b0) < jnp.abs(bl - br)
        if mode == 3:
            return al, bl, br, b0, (smooth, very_smooth)
        smooth = ((smooth[:-1] & smooth[1:])
                  | very_smooth[:-1] | very_smooth[1:])
        return al, bl, br, b0, smooth
    elif order == 5 or order == -5:
        smooth = bl * br < 0.0
        if order == -5:
            da1 = br - bl
            a4 = -3.0 * b0
            safe_a4 = jnp.where(a4 != 0.0, a4, 1.0)
            minimum = q0 + (0.25 / safe_a4) * da1**2 + a4 * _R12
            repair = (jnp.abs(da1) < -a4) & (minimum < 0.0)
            new_br = jnp.where(~smooth, 0.0,
                               jnp.where(da1 > 0.0, -2.0 * bl, br))
            new_bl = jnp.where(~smooth, 0.0,
                               jnp.where(da1 > 0.0, bl, -2.0 * br))
            new_b0 = jnp.where(~smooth, 0.0,
                               jnp.where(da1 > 0.0, -bl, -br))
            bl = jnp.where(repair, new_bl, bl)
            br = jnp.where(repair, new_br, br)
            b0 = jnp.where(repair, new_b0, b0)
    else:
        smooth = 3.0 * jnp.abs(b0) < jnp.abs(bl - br)
        if boundary:
            edge_smooth = bl * br < 0.0
            smooth = smooth.at[:2].set(edge_smooth[:2])
            smooth = smooth.at[n:n + 2].set(edge_smooth[n:n + 2])
    return al, bl, br, b0, smooth


def _high_order(q, spacing, n, order, boundary):
    dm = _limited_slope(q)
    al = (0.5 * (q[1:-2] + q[2:-1])
          + _R3 * (dm[:-1] - dm[1:]))
    q0 = q[2:n + 4]
    raw_bl = al[:-1] - q0
    raw_br = al[1:] - q0

    if order == 8 or order == 11:
        factor = 2.0 if order == 8 else 1.5
        xt = factor * dm[1:-1]
        bl = -jnp.copysign(jnp.minimum(jnp.abs(xt), jnp.abs(raw_bl)), xt)
        br = jnp.copysign(jnp.minimum(jnp.abs(xt), jnp.abs(raw_br)), xt)
    elif order == 10:
        dq = 2.0 * (q[1:] - q[:-1])
        # dq[k+2] represents the Fortran value dq(k).
        pmp_2 = dq[1:n + 3]
        lac_2 = pmp_2 - 0.75 * dq[:n + 2]
        pmp_1 = -dq[2:n + 4]
        lac_1 = pmp_1 + 0.75 * dq[3:n + 5]
        clipped_br = jnp.minimum(
            jnp.maximum(jnp.maximum(0.0, pmp_2), lac_2),
            jnp.maximum(raw_br, jnp.minimum(jnp.minimum(0.0, pmp_2), lac_2)))
        clipped_bl = jnp.minimum(
            jnp.maximum(jnp.maximum(0.0, pmp_1), lac_1),
            jnp.maximum(raw_bl, jnp.minimum(jnp.minimum(0.0, pmp_1), lac_1)))
        flat = (jnp.abs(dm[:-2]) + jnp.abs(dm[1:-1])
                + jnp.abs(dm[2:])) < 1.0e-25
        steep = jnp.abs(3.0 * (raw_bl + raw_br)) > jnp.abs(raw_bl - raw_br)
        bl = jnp.where(flat, 0.0, jnp.where(steep, clipped_bl, raw_bl))
        br = jnp.where(flat, 0.0, jnp.where(steep, clipped_br, raw_br))
    elif order == 7 or order == 12:
        bl, br = _local_positive_constraint(q0, raw_bl, raw_br)
    elif order == 9 or order == 13:
        bl, br = _positive_constraint(q0, raw_bl, raw_br)
    else:
        bl, br = raw_bl, raw_br

    if boundary:
        bl, br = _high_edge_perturbations(bl, br, q, spacing, dm, al, n)
    return bl, br


def _reconstruct(q, c, spacing, order, nested, grid_type, lim_fac):
    n = c.shape[0] - 1
    boundary = (not nested) and grid_type < 3
    q_left = q[2:n + 3]
    q_right = q[3:n + 4]
    positive = c > 0.0
    upwind = jnp.where(positive, q_left, q_right)

    if order < 7:
        al, bl, br, b0, smooth = _low_order(
            q, spacing, n, order, boundary, lim_fac)
        if abs(order) == 2:
            left = (q_left + (1.0 - c) *
                    (al[1:n + 2] - q_left
                     - c * (al[:n + 1] + al[1:n + 2]
                            - (q_left + q_left))))
            right = (q_right + (1.0 + c) *
                     (al[1:n + 2] - q_right
                      + c * (al[1:n + 2] + al[2:n + 3]
                             - (q_right + q_right))))
            return jnp.where(positive, left, right)

        correction = jnp.where(
            positive,
            (1.0 - c) * (br[:n + 1] - c * b0[:n + 1]),
            (1.0 + c) * (bl[1:n + 2] + c * b0[1:n + 2]))
        if abs(order) == 3:
            ordinary, strong = smooth
            use = jnp.where(positive,
                            ordinary[:n + 1] | strong[1:n + 2],
                            strong[:n + 1] | ordinary[1:n + 2])
        elif abs(order) == 4:
            use = smooth
        else:
            use = smooth[:n + 1] | smooth[1:n + 2]
        return jnp.where(use, upwind + correction, upwind)

    bl, br = _high_order(q, spacing, n, order, boundary)
    if order == 7:
        b0 = bl + br
        smooth = bl * br < 0.0
        correction = jnp.where(
            positive,
            (1.0 - c) * (br[:n + 1] - c * b0[:n + 1]),
            (1.0 + c) * (bl[1:n + 2] + c * b0[1:n + 2]))
        use = smooth[:n + 1] | smooth[1:n + 2]
        return jnp.where(use, upwind + correction, upwind)

    left = (q_left + (1.0 - c) *
            (br[:n + 1] - c * (bl[:n + 1] + br[:n + 1])))
    right = (q_right + (1.0 + c) *
             (bl[1:n + 2] + c * (bl[1:n + 2] + br[1:n + 2])))
    return jnp.where(positive, left, right)


@partial(jax.jit, static_argnames=("axis", "order", "nested", "grid_type"))
def compute(q, c, spacing, *, axis, order, nested, grid_type, lim_fac):
    """Reconstruct from resident JAX arrays without host validation."""
    if axis == 1:
        q = jnp.swapaxes(q, 0, 1)
        c = jnp.swapaxes(c, 0, 1)
        spacing = jnp.swapaxes(spacing, 0, 1)
    flux = _reconstruct(q, c, spacing, order, nested, grid_type, lim_fac)
    return jnp.swapaxes(flux, 0, 1) if axis == 1 else flux


def checked_compute(q, c, spacing, *, axis, order, nested, grid_type,
                    lim_fac):
    """Validate NumPy inputs and return reconstruction on a JAX CPU device."""
    if axis not in (0, 1):
        raise ValueError("axis must be 0 or 1")
    if isinstance(order, (bool, np.bool_)) or order not in (*range(1, 14), *range(-6, 0)):
        raise ValueError("order must be 1..13 or -6..-1")
    if not isinstance(nested, (bool, np.bool_)):
        raise ValueError("nested must be boolean")
    if grid_type not in (0, 3):
        raise ValueError("grid_type must be 0 or 3")
    if not np.isfinite(lim_fac) or lim_fac != 1.5:
        raise ValueError("lim_fac must be 1.5")

    q = np.asarray(q)
    c = np.asarray(c)
    spacing = np.asarray(spacing)
    if q.ndim != 2 or c.ndim != 2 or spacing.ndim != 2:
        raise ValueError("q, c, and spacing must be two-dimensional")
    if q.dtype not in (np.dtype("float32"), np.dtype("float64")):
        raise TypeError("q must have float32 or float64 dtype")
    if c.dtype != q.dtype or spacing.dtype != q.dtype:
        raise TypeError("q, c, and spacing must have the same dtype")
    if spacing.shape != q.shape:
        raise ValueError("spacing must have the same shape as q")
    if q.shape[axis] != c.shape[axis] + 5:
        raise ValueError("the reconstruction dimension of q must have n+6 entries")
    if q.shape[1 - axis] != c.shape[1 - axis]:
        raise ValueError("the other dimension must match c")
    if c.shape[axis] < 7 or c.shape[1 - axis] < 1:
        raise ValueError("n must be at least 6 and m must be positive")
    if not np.all(np.isfinite(q)) or not np.all(np.isfinite(c)):
        raise ValueError("q and c must be finite")
    if not np.all(np.isfinite(spacing)) or not np.all(spacing > 0.0):
        raise ValueError("spacing must be finite and positive")
    if not np.all(np.abs(c) <= 1.0):
        raise ValueError("Courant numbers must satisfy |c| <= 1")

    cpu = jax.devices("cpu")[0]
    return compute(jax.device_put(q, cpu), jax.device_put(c, cpu),
                   jax.device_put(spacing, cpu), axis=axis, order=order,
                   nested=bool(nested), grid_type=grid_type, lim_fac=lim_fac)
