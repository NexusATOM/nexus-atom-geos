"""JAX translation of FV3 tp_core_mod xppm and yppm.

The FV3 dynamical core is distributed under the GNU Lesser General Public
License, version 3 or (at your option) any later version.
See http://www.gnu.org/licenses/.

Along the reconstruction axis, q and spacing represent Fortran indices
-2 through n+3; c represents faces 1 through n+1. The other axis batches
independent lines. The harness enables JAX x64 for float64 inputs.
"""

from functools import partial

import jax
import jax.numpy as jnp
import numpy as np


def _sign(magnitude, source):
    # Fortran SIGN gives a positive sign when source is zero.
    return jnp.where(source < 0, -magnitude, magnitude)


def _pert_ppm(a0, left, right, iv):
    if iv == 0:
        a4 = -3.0 * (right + left)
        da = right - left
        inside = jnp.abs(da) < -a4
        safe_a4 = jnp.where(inside, a4, 1.0)
        fmin = a0 + (0.25 / safe_a4) * da**2 + a4 * (1.0 / 12.0)
        change = (a0 > 0) & inside & (fmin < 0)
        flat = change & (right > 0) & (left > 0)
        change_right = change & ~flat & (da > 0)
        change_left = change & ~flat & ~(da > 0)
        out_left = jnp.where((a0 <= 0) | flat, 0.0, left)
        out_right = jnp.where((a0 <= 0) | flat, 0.0, right)
        out_left = jnp.where(change_left, -2.0 * right, out_left)
        out_right = jnp.where(change_right, -2.0 * left, out_right)
        return out_left, out_right

    opposed = left * right < 0
    da = left - right
    da2 = da**2
    a6da = 3.0 * (left + right) * da
    out_left = jnp.where(opposed, left, 0.0)
    out_right = jnp.where(opposed, right, 0.0)
    out_left = jnp.where(opposed & (a6da > da2), -2.0 * right, out_left)
    out_right = jnp.where(opposed & (a6da < -da2), -2.0 * left, out_right)
    return out_left, out_right


def _positive_face_flux(q, c):
    """Reconstruct only the upwind cell needed by each order-9/13 face.

    This specialization applies only when the tile has no physical boundary.
    It retains the accepted slope, interface, limiter, and flux expressions.
    """
    positive = c > 0
    qm2 = jnp.where(positive, q[:-5], q[1:-4])
    qm1 = jnp.where(positive, q[1:-4], q[2:-3])
    q0 = jnp.where(positive, q[2:-3], q[3:-2])
    qp1 = jnp.where(positive, q[3:-2], q[4:-1])
    qp2 = jnp.where(positive, q[4:-1], q[5:])

    def limited_slope(a, b, d):
        slope = 0.25 * (d - a)
        lower = jnp.minimum(jnp.minimum(a, b), d)
        upper = jnp.maximum(jnp.maximum(a, b), d)
        return _sign(
            jnp.minimum(jnp.minimum(jnp.abs(slope), upper - b), b - lower),
            slope,
        )

    dm_left = limited_slope(qm2, qm1, q0)
    dm_center = limited_slope(qm1, q0, qp1)
    dm_right = limited_slope(q0, qp1, qp2)
    al_left = 0.5 * (qm1 + q0) + (1.0 / 3.0) * (dm_left - dm_center)
    al_right = 0.5 * (q0 + qp1) + (1.0 / 3.0) * (dm_center - dm_right)
    left, right = _pert_ppm(q0, al_left - q0, al_right - q0, 0)

    forward = (1.0 - c) * (right - c * (left + right))
    backward = (1.0 + c) * (left + c * (left + right))
    return q0 + jnp.where(positive, forward, backward)


def _low_interfaces(q, spacing, physical):
    # Interface array position k corresponds to Fortran interface k.
    al = (7.0 / 12.0) * (q[1:-2] + q[2:-1]) - (1.0 / 12.0) * (q[:-3] + q[3:])
    if not physical:
        return al
    n = q.shape[0] - 6
    low = 0.5 * (
        ((2.0 * spacing[2] + spacing[1]) * q[2] - spacing[2] * q[1]) / (spacing[1] + spacing[2])
        + ((2.0 * spacing[3] + spacing[4]) * q[3] - spacing[3] * q[4]) / (spacing[3] + spacing[4])
    )
    high = 0.5 * (
        ((2.0 * spacing[n + 2] + spacing[n + 1]) * q[n + 2] - spacing[n + 2] * q[n + 1])
        / (spacing[n + 1] + spacing[n + 2])
        + ((2.0 * spacing[n + 3] + spacing[n + 4]) * q[n + 3] - spacing[n + 3] * q[n + 4])
        / (spacing[n + 3] + spacing[n + 4])
    )
    al = al.at[0].set((-2.0 / 14.0) * q[0] + (11.0 / 14.0) * q[1] + (5.0 / 14.0) * q[2])
    al = al.at[1].set(low)
    al = al.at[2].set((5.0 / 14.0) * q[3] + (11.0 / 14.0) * q[4] - (2.0 / 14.0) * q[5])
    al = al.at[n].set((-2.0 / 14.0) * q[n] + (11.0 / 14.0) * q[n + 1] + (5.0 / 14.0) * q[n + 2])
    al = al.at[n + 1].set(high)
    al = al.at[n + 2].set((5.0 / 14.0) * q[n + 3] + (11.0 / 14.0) * q[n + 4] - (2.0 / 14.0) * q[n + 5])
    return al


def _high_boundary(q, spacing, dm, al, left, right):
    n = q.shape[0] - 6
    end = n + 1

    def Q(i):
        return q[i + 2]

    def S(i):
        return spacing[i + 2]

    def D(i):
        return dm[i + 1]

    low = 0.5 * (
        ((2.0 * S(0) + S(-1)) * Q(0) - S(0) * Q(-1)) / (S(-1) + S(0))
        + ((2.0 * S(1) + S(2)) * Q(1) - S(1) * Q(2)) / (S(1) + S(2))
    )
    low = jnp.maximum(low, jnp.minimum(jnp.minimum(Q(-1), Q(0)), jnp.minimum(Q(1), Q(2))))
    low = jnp.minimum(low, jnp.maximum(jnp.maximum(Q(-1), Q(0)), jnp.maximum(Q(1), Q(2))))
    next_low = (3.0 / 14.0) * Q(1) + (11.0 / 14.0) * Q(2) - (4.0 / 7.0) * D(2)
    left = left.at[0].set((4.0 / 7.0) * D(-1) + (11.0 / 14.0) * (Q(-1) - Q(0)))
    right = right.at[0].set(low - Q(0))
    left = left.at[1].set(low - Q(1))
    right = right.at[1].set(next_low - Q(1))
    left = left.at[2].set(next_low - Q(2))
    right = right.at[2].set(al[3] - Q(2))
    limited_left, limited_right = _pert_ppm(q[2:5], left[0:3], right[0:3], 1)
    left = left.at[0:3].set(limited_left)
    right = right.at[0:3].set(limited_right)

    previous_high = (3.0 / 14.0) * Q(end - 1) + (11.0 / 14.0) * Q(end - 2) + (4.0 / 7.0) * D(end - 2)
    high = 0.5 * (
        ((2.0 * S(end - 1) + S(end - 2)) * Q(end - 1) - S(end - 1) * Q(end - 2))
        / (S(end - 2) + S(end - 1))
        + ((2.0 * S(end) + S(end + 1)) * Q(end) - S(end) * Q(end + 1))
        / (S(end) + S(end + 1))
    )
    high = jnp.maximum(high, jnp.minimum(jnp.minimum(Q(end - 2), Q(end - 1)), jnp.minimum(Q(end), Q(end + 1))))
    high = jnp.minimum(high, jnp.maximum(jnp.maximum(Q(end - 2), Q(end - 1)), jnp.maximum(Q(end), Q(end + 1))))
    left = left.at[end - 2].set(al[end - 2] - Q(end - 2))
    right = right.at[end - 2].set(previous_high - Q(end - 2))
    left = left.at[end - 1].set(previous_high - Q(end - 1))
    right = right.at[end - 1].set(high - Q(end - 1))
    left = left.at[end].set(high - Q(end))
    right = right.at[end].set((11.0 / 14.0) * (Q(end + 1) - Q(end)) - (4.0 / 7.0) * D(end + 1))
    limited_left, limited_right = _pert_ppm(q[end:end + 3], left[end - 2:end + 1], right[end - 2:end + 1], 1)
    left = left.at[end - 2:end + 1].set(limited_left)
    right = right.at[end - 2:end + 1].set(limited_right)
    return left, right


def _reconstruct(q, c, spacing, order, physical, lim_fac):
    if not physical and order in (9, 13):
        return _positive_face_flux(q, c)

    n = q.shape[0] - 6
    cell = q[2:-2]
    positive = c > 0
    upstream = q[2:-3]
    downstream = q[3:-2]

    if order < 7:
        al = _low_interfaces(q, spacing, physical)
        if order < 0:
            al = jnp.maximum(al, 0.0)
        magnitude = abs(order)
        if magnitude == 2:
            forward = upstream + (1.0 - c) * (
                al[1:-1] - upstream - c * (al[:-2] + al[1:-1] - (upstream + upstream))
            )
            backward = downstream + (1.0 + c) * (
                al[1:-1] - downstream + c * (al[1:-1] + al[2:] - (downstream + downstream))
            )
            return jnp.where(positive, forward, backward)

        left = al[:-1] - cell
        right = al[1:] - cell
        b0 = left + right
        if magnitude == 1:
            smooth = jnp.abs(lim_fac * b0) < jnp.abs(left - right)
        elif magnitude in (3, 4):
            smooth = jnp.abs(b0) < jnp.abs(left - right)
            very_smooth = 3.0 * jnp.abs(b0) < jnp.abs(left - right)
        elif order in (5, -5):
            smooth = left * right < 0
            if order == -5:
                da = right - left
                a4 = -3.0 * b0
                inside = jnp.abs(da) < -a4
                safe_a4 = jnp.where(inside, a4, 1.0)
                change = inside & (cell + (0.25 / safe_a4) * da**2 + a4 * (1.0 / 12.0) < 0)
                flat = change & ~smooth
                change_right = change & smooth & (da > 0)
                change_left = change & smooth & ~(da > 0)
                old_left, old_right = left, right
                left = jnp.where(flat, 0.0, left)
                right = jnp.where(flat, 0.0, right)
                left = jnp.where(change_left, -2.0 * old_right, left)
                right = jnp.where(change_right, -2.0 * old_left, right)
                b0 = jnp.where(flat, 0.0, b0)
                b0 = jnp.where(change_left, -old_right, b0)
                b0 = jnp.where(change_right, -old_left, b0)
        else:
            smooth = 3.0 * jnp.abs(b0) < jnp.abs(left - right)
            if physical:
                edge = left * right < 0
                smooth = smooth.at[0:2].set(edge[0:2])
                smooth = smooth.at[n:n + 2].set(edge[n:n + 2])

        inc_forward = (1.0 - c) * (right[:-1] - c * b0[:-1])
        inc_backward = (1.0 + c) * (left[1:] + c * b0[1:])
        base = jnp.where(positive, upstream, downstream)
        increment = jnp.where(positive, inc_forward, inc_backward)
        if magnitude == 3:
            enabled = jnp.where(
                positive,
                smooth[:-1] | very_smooth[1:],
                very_smooth[:-1] | smooth[1:],
            )
        elif magnitude == 4:
            enabled = (smooth[:-1] & smooth[1:]) | very_smooth[:-1] | very_smooth[1:]
        else:
            enabled = smooth[:-1] | smooth[1:]
        return jnp.where(enabled, base + increment, base)

    # dm positions represent Fortran cells -1 through n+2.
    slope = 0.25 * (q[2:] - q[:-2])
    center = q[1:-1]
    lower = jnp.minimum(jnp.minimum(q[:-2], center), q[2:])
    upper = jnp.maximum(jnp.maximum(q[:-2], center), q[2:])
    dm = _sign(jnp.minimum(jnp.minimum(jnp.abs(slope), upper - center), center - lower), slope)
    al = 0.5 * (q[1:-2] + q[2:-1]) + (1.0 / 3.0) * (dm[:-1] - dm[1:])
    left = al[:-1] - cell
    right = al[1:] - cell
    lo, stop = (3, n - 1) if physical else (0, n + 2)

    if order in (8, 11):
        xt = (2.0 if order == 8 else 1.5) * dm[1:-1]
        new_left = -_sign(jnp.minimum(jnp.abs(xt), jnp.abs(left)), xt)
        new_right = _sign(jnp.minimum(jnp.abs(xt), jnp.abs(right)), xt)
        left = left.at[lo:stop].set(new_left[lo:stop])
        right = right.at[lo:stop].set(new_right[lo:stop])
    elif order == 10:
        dq = 2.0 * (q[1:] - q[:-1])
        no_slope = jnp.abs(dm[:-2]) + jnp.abs(dm[1:-1]) + jnp.abs(dm[2:]) < 1.0e-25
        modify = jnp.abs(3.0 * (left + right)) > jnp.abs(left - right)
        pmp_right = dq[1:-2]
        lac_right = pmp_right - 0.75 * dq[:-3]
        pmp_left = -dq[2:-1]
        lac_left = pmp_left + 0.75 * dq[3:]
        zero_right = jnp.zeros_like(pmp_right)
        zero_left = jnp.zeros_like(pmp_left)
        right_low = jnp.minimum(jnp.minimum(zero_right, pmp_right), lac_right)
        right_high = jnp.maximum(jnp.maximum(zero_right, pmp_right), lac_right)
        left_low = jnp.minimum(jnp.minimum(zero_left, pmp_left), lac_left)
        left_high = jnp.maximum(jnp.maximum(zero_left, pmp_left), lac_left)
        bounded_right = jnp.minimum(right_high, jnp.maximum(right, right_low))
        bounded_left = jnp.minimum(left_high, jnp.maximum(left, left_low))
        new_right = jnp.where(no_slope, 0.0, jnp.where(modify, bounded_right, right))
        new_left = jnp.where(no_slope, 0.0, jnp.where(modify, bounded_left, left))
        left = left.at[lo:stop].set(new_left[lo:stop])
        right = right.at[lo:stop].set(new_right[lo:stop])
    elif order in (7, 12):
        a4 = -3.0 * (left + right)
        da = right - left
        inside = jnp.abs(da) < -a4
        safe_a4 = jnp.where(inside, a4, 1.0)
        change = inside & (cell + (0.25 / safe_a4) * da**2 + a4 * (1.0 / 12.0) < 0)
        same_sign = right * left > 0
        flat = change & same_sign
        change_right = change & ~same_sign & (da > 0)
        change_left = change & ~same_sign & ~(da > 0)
        new_left = jnp.where(flat, 0.0, jnp.where(change_left, -2.0 * right, left))
        new_right = jnp.where(flat, 0.0, jnp.where(change_right, -2.0 * left, right))
        left = left.at[lo:stop].set(new_left[lo:stop])
        right = right.at[lo:stop].set(new_right[lo:stop])
    elif order in (9, 13):
        new_left, new_right = _pert_ppm(cell, left, right, 0)
        left = left.at[lo:stop].set(new_left[lo:stop])
        right = right.at[lo:stop].set(new_right[lo:stop])

    if physical:
        left, right = _high_boundary(q, spacing, dm, al, left, right)

    inc_forward = (1.0 - c) * (right[:-1] - c * (left[:-1] + right[:-1]))
    inc_backward = (1.0 + c) * (left[1:] + c * (left[1:] + right[1:]))
    base = jnp.where(positive, upstream, downstream)
    increment = jnp.where(positive, inc_forward, inc_backward)
    if order == 7:
        smooth = left * right < 0
        return jnp.where(smooth[:-1] | smooth[1:], base + increment, base)
    return base + increment


@partial(jax.jit, static_argnames=("axis", "order", "nested", "grid_type"))
def compute(q, c, spacing, *, axis, order, nested, grid_type, lim_fac):
    """Resident-input JAX compute path; inputs stay on their device."""
    if axis == 1:
        q = jnp.swapaxes(q, 0, 1)
        c = jnp.swapaxes(c, 0, 1)
        spacing = jnp.swapaxes(spacing, 0, 1)
    result = _reconstruct(q, c, spacing, order, (not nested) and grid_type < 3, lim_fac)
    return jnp.swapaxes(result, 0, 1) if axis == 1 else result


def checked_compute(q, c, spacing, *, axis, order, nested, grid_type, lim_fac):
    """Validate NumPy inputs and return a JAX CPU array shaped like c."""
    if axis not in (0, 1):
        raise ValueError("axis must be 0 or 1")
    if order not in tuple(range(1, 14)) + tuple(range(-6, 0)):
        raise ValueError("unsupported reconstruction order")
    if not isinstance(nested, (bool, np.bool_)):
        raise TypeError("nested must be boolean")
    if grid_type not in (0, 3):
        raise ValueError("grid_type must be 0 or 3")
    if lim_fac != 1.5:
        raise ValueError("lim_fac must be 1.5")
    q_array = np.asarray(q)
    c_array = np.asarray(c)
    spacing_array = np.asarray(spacing)
    if q_array.ndim != 2 or c_array.ndim != 2 or spacing_array.ndim != 2:
        raise ValueError("q, c and spacing must be two-dimensional")
    if q_array.dtype not in (np.dtype("float32"), np.dtype("float64")):
        raise TypeError("inputs must have float32 or float64 dtype")
    if c_array.dtype != q_array.dtype or spacing_array.dtype != q_array.dtype:
        raise TypeError("q, c and spacing must have the same dtype")
    n = c_array.shape[axis] - 1
    other = 1 - axis
    if n < 6 or c_array.shape[other] < 1:
        raise ValueError("the reconstruction dimension needs n >= 6 and m >= 1")
    if q_array.shape[axis] != n + 6 or spacing_array.shape != q_array.shape:
        raise ValueError("q and spacing must have n+6 entries along the reconstruction axis")
    if q_array.shape[other] != c_array.shape[other]:
        raise ValueError("the other dimension must match c")
    if not np.all(np.isfinite(c_array)) or np.any(np.abs(c_array) > 1):
        raise ValueError("require finite c with |c| <= 1")
    if not np.all(np.isfinite(spacing_array)) or np.any(spacing_array <= 0):
        raise ValueError("require finite positive spacing")
    cpu = jax.devices("cpu")[0]
    return compute(
        jax.device_put(q_array, cpu),
        jax.device_put(c_array, cpu),
        jax.device_put(spacing_array, cpu),
        axis=axis,
        order=order,
        nested=bool(nested),
        grid_type=grid_type,
        lim_fac=lim_fac,
    )
