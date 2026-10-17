# SPDX-License-Identifier: LGPL-3.0-or-later
# Translation of the supplied GEOS FV3 tp_core.F90 xppm/yppm routines.
# The original FV3 dynamical core carries the GNU Lesser General Public License.
"""PPM face reconstruction on normalized, independent x or y lines.

On the reconstruction axis, q and spacing hold cells -2 through n+3;
c holds faces 1 through n+1. The other axis contains independent lines.
"""

from functools import partial

import jax
import jax.numpy as jnp
import numpy as np


def _real(value, dtype):
    # The pinned source declares its coefficients as default REAL. Keep their
    # binary32 rounding when promoting an input tile to binary64.
    return jnp.asarray(value, dtype=jnp.float32).astype(dtype)


def _fortran_sign(magnitude, sign_source):
    return jnp.where(sign_source < 0, -magnitude, magnitude)


def _standard_ppm(mean, left, right):
    difference = left - right
    square = difference * difference
    curvature_difference = _real(3.0, mean.dtype) * (left + right) * difference
    opposing = left * right < 0
    new_left = jnp.where(curvature_difference > square, -2 * right, left)
    new_right = jnp.where(curvature_difference < -square, -2 * left, right)
    return jnp.where(opposing, new_left, 0), jnp.where(opposing, new_right, 0)


def _positive_ppm(mean, left, right):
    curvature = -_real(3.0, mean.dtype) * (left + right)
    difference = right - left
    interior = jnp.abs(difference) < -curvature
    divisor = jnp.where(interior, curvature, jnp.ones_like(curvature))
    minimum = mean + _real(0.25, mean.dtype) / divisor * difference**2 + curvature * _real(1.0 / 12.0, mean.dtype)
    repair = (mean > 0) & interior & (minimum < 0)
    flatten = repair & (left > 0) & (right > 0)
    new_left = jnp.where(flatten, 0, jnp.where(repair & (difference <= 0), -2 * right, left))
    new_right = jnp.where(flatten, 0, jnp.where(repair & (difference > 0), -2 * left, right))
    return jnp.where(mean <= 0, 0, new_left), jnp.where(mean <= 0, 0, new_right)


def _local_positive_repair(mean, left, right):
    curvature = -_real(3.0, mean.dtype) * (left + right)
    difference = right - left
    interior = jnp.abs(difference) < -curvature
    divisor = jnp.where(interior, curvature, jnp.ones_like(curvature))
    minimum = mean + _real(0.25, mean.dtype) / divisor * difference**2 + curvature * _real(1.0 / 12.0, mean.dtype)
    repair = interior & (minimum < 0)
    flatten = repair & (left * right > 0)
    new_left = jnp.where(flatten, 0, jnp.where(repair & (difference <= 0), -2 * right, left))
    new_right = jnp.where(flatten, 0, jnp.where(repair & (difference > 0), -2 * left, right))
    return new_left, new_right


def _metric_face(q, spacing, a, b, c, d):
    two = _real(2.0, q.dtype)
    first = ((two * spacing[b] + spacing[a]) * q[b] - spacing[b] * q[a]) / (spacing[a] + spacing[b])
    second = ((two * spacing[c] + spacing[d]) * q[c] - spacing[c] * q[d]) / (spacing[c] + spacing[d])
    return _real(0.5, q.dtype) * (first + second)


def _upwind(qcells, courant, left, right, enabled=None):
    bow = left + right
    positive = (1 - courant) * (right[:-1] - courant * bow[:-1])
    negative = (1 + courant) * (left[1:] + courant * bow[1:])
    base = jnp.where(courant > 0, qcells[:-1], qcells[1:])
    correction = jnp.where(courant > 0, positive, negative)
    if enabled is None:
        return base + correction
    return jnp.where(enabled, base + correction, base)


def _low_order(q, courant, spacing, order, cubed):
    n = q.shape[0] - 6
    dtype = q.dtype
    mean = q[2:n + 4]  # Fortran cells 0 through n+1.
    p1 = _real(7.0 / 12.0, dtype)
    p2 = _real(-1.0 / 12.0, dtype)
    interface = p1 * (q[1:n + 4] + q[2:n + 5]) + p2 * (q[0:n + 3] + q[3:n + 6])
    if cubed:
        c1 = _real(-2.0 / 14.0, dtype)
        c2 = _real(11.0 / 14.0, dtype)
        c3 = _real(5.0 / 14.0, dtype)
        interface = interface.at[0].set(c1 * q[0] + c2 * q[1] + c3 * q[2])
        interface = interface.at[1].set(_metric_face(q, spacing, 1, 2, 3, 4))
        interface = interface.at[2].set(c3 * q[3] + c2 * q[4] + c1 * q[5])
        interface = interface.at[n].set(c1 * q[n] + c2 * q[n + 1] + c3 * q[n + 2])
        interface = interface.at[n + 1].set(_metric_face(q, spacing, n + 1, n + 2, n + 3, n + 4))
        interface = interface.at[n + 2].set(c3 * q[n + 3] + c2 * q[n + 4] + c1 * q[n + 5])
    if order < 0:
        interface = jnp.maximum(interface, 0)

    if abs(order) == 2:
        face = interface[1:n + 2]
        from_left = mean[:-1] + (1 - courant) * (face - mean[:-1] - courant * (interface[:n + 1] + face - (mean[:-1] + mean[:-1])))
        from_right = mean[1:] + (1 + courant) * (face - mean[1:] + courant * (face + interface[2:n + 3] - (mean[1:] + mean[1:])))
        return jnp.where(courant > 0, from_left, from_right)

    left = interface[:-1] - mean
    right = interface[1:] - mean
    bow = left + right
    absolute_order = abs(order)
    if absolute_order == 1:
        smooth = jnp.abs(_real(1.5, dtype) * bow) < jnp.abs(left - right)
        enabled = smooth[:-1] | smooth[1:]
    elif absolute_order == 3:
        smooth5 = jnp.abs(bow) < jnp.abs(left - right)
        smooth6 = _real(3.0, dtype) * jnp.abs(bow) < jnp.abs(left - right)
        enabled = jnp.where(courant > 0, smooth5[:-1] | smooth6[1:], smooth6[:-1] | smooth5[1:])
    elif absolute_order == 4:
        smooth5 = jnp.abs(bow) < jnp.abs(left - right)
        smooth6 = _real(3.0, dtype) * jnp.abs(bow) < jnp.abs(left - right)
        enabled = (smooth5[:-1] & smooth5[1:]) | smooth6[:-1] | smooth6[1:]
    else:
        if order == 5 or order == -5:
            smooth = left * right < 0
            if order == -5:
                difference = right - left
                curvature = -_real(3.0, dtype) * bow
                interior = jnp.abs(difference) < -curvature
                divisor = jnp.where(interior, curvature, jnp.ones_like(curvature))
                minimum = mean + _real(0.25, dtype) / divisor * difference**2 + curvature * _real(1.0 / 12.0, dtype)
                repair = interior & (minimum < 0)
                flatten = repair & ~smooth
                old_left, old_right = left, right
                left = jnp.where(flatten, 0, jnp.where(repair & (difference <= 0), -2 * old_right, old_left))
                right = jnp.where(flatten, 0, jnp.where(repair & (difference > 0), -2 * old_left, old_right))
        else:
            smooth = _real(3.0, dtype) * jnp.abs(bow) < jnp.abs(left - right)
            if cubed:
                edge_smooth = left * right < 0
                smooth = smooth.at[:2].set(edge_smooth[:2])
                smooth = smooth.at[n:n + 2].set(edge_smooth[n:n + 2])
        enabled = smooth[:-1] | smooth[1:]
    return _upwind(mean, courant, left, right, enabled)


def _high_order(q, courant, spacing, order, cubed):
    n = q.shape[0] - 6
    dtype = q.dtype
    mean = q[2:n + 4]
    slope_seed = _real(0.25, dtype) * (q[2:] - q[:-2])
    center = q[1:-1]
    upper = jnp.maximum(jnp.maximum(q[:-2], center), q[2:]) - center
    lower = center - jnp.minimum(jnp.minimum(q[:-2], center), q[2:])
    slope = _fortran_sign(jnp.minimum(jnp.minimum(jnp.abs(slope_seed), upper), lower), slope_seed)
    interface = _real(0.5, dtype) * (q[1:n + 4] + q[2:n + 5]) + _real(1.0 / 3.0, dtype) * (slope[:-1] - slope[1:])
    left = interface[:-1] - mean
    right = interface[1:] - mean

    if order == 8 or order == 11:
        factor = _real(2.0 if order == 8 else 1.5, dtype)
        limit = factor * slope[1:-1]
        left = -_fortran_sign(jnp.minimum(jnp.abs(limit), jnp.abs(left)), limit)
        right = _fortran_sign(jnp.minimum(jnp.abs(limit), jnp.abs(right)), limit)
    elif order == 10:
        difference = _real(2.0, dtype) * (q[1:] - q[:-1])
        quiet = (jnp.abs(slope[:n + 2]) + jnp.abs(slope[1:n + 3]) + jnp.abs(slope[2:n + 4])) < _real(1.0e-25, dtype)
        steep = jnp.abs(_real(3.0, dtype) * (left + right)) > jnp.abs(left - right)
        pmp2 = difference[1:n + 3]
        lac2 = pmp2 - _real(0.75, dtype) * difference[:n + 2]
        pmp1 = -difference[2:n + 4]
        lac1 = pmp1 + _real(0.75, dtype) * difference[3:n + 5]
        limited_right = jnp.minimum(jnp.maximum(jnp.maximum(0, pmp2), lac2), jnp.maximum(right, jnp.minimum(jnp.minimum(0, pmp2), lac2)))
        limited_left = jnp.minimum(jnp.maximum(jnp.maximum(0, pmp1), lac1), jnp.maximum(left, jnp.minimum(jnp.minimum(0, pmp1), lac1)))
        left = jnp.where(quiet, 0, jnp.where(steep, limited_left, left))
        right = jnp.where(quiet, 0, jnp.where(steep, limited_right, right))
    elif order == 7 or order == 12:
        left, right = _local_positive_repair(mean, left, right)
    elif order == 9 or order == 13:
        left, right = _positive_ppm(mean, left, right)

    if cubed:
        s11 = _real(11.0 / 14.0, dtype)
        s14 = _real(4.0 / 7.0, dtype)
        s15 = _real(3.0 / 14.0, dtype)
        west_face = _metric_face(q, spacing, 1, 2, 3, 4)
        west_face = jnp.maximum(west_face, jnp.minimum(jnp.minimum(q[1], q[2]), jnp.minimum(q[3], q[4])))
        west_face = jnp.minimum(west_face, jnp.maximum(jnp.maximum(q[1], q[2]), jnp.maximum(q[3], q[4])))
        west_inner = s15 * q[3] + s11 * q[4] - s14 * slope[3]
        west_left = jnp.stack((s14 * slope[0] + s11 * (q[1] - q[2]), west_face - q[3], west_inner - q[4]))
        west_right = jnp.stack((west_face - q[2], west_inner - q[3], interface[3] - q[4]))
        west_left, west_right = _standard_ppm(mean[:3], west_left, west_right)
        left = left.at[:3].set(west_left)
        right = right.at[:3].set(west_right)

        east_inner = s15 * q[n + 2] + s11 * q[n + 1] + s14 * slope[n]
        east_face = _metric_face(q, spacing, n + 1, n + 2, n + 3, n + 4)
        east_face = jnp.maximum(east_face, jnp.minimum(jnp.minimum(q[n + 1], q[n + 2]), jnp.minimum(q[n + 3], q[n + 4])))
        east_face = jnp.minimum(east_face, jnp.maximum(jnp.maximum(q[n + 1], q[n + 2]), jnp.maximum(q[n + 3], q[n + 4])))
        east_left = jnp.stack((interface[n - 1] - q[n + 1], east_inner - q[n + 2], east_face - q[n + 3]))
        east_right = jnp.stack((east_inner - q[n + 1], east_face - q[n + 2], s11 * (q[n + 4] - q[n + 3]) - s14 * slope[n + 3]))
        east_left, east_right = _standard_ppm(mean[n - 1:n + 2], east_left, east_right)
        left = left.at[n - 1:n + 2].set(east_left)
        right = right.at[n - 1:n + 2].set(east_right)

    if order == 7:
        smooth = left * right < 0
        return _upwind(mean, courant, left, right, smooth[:-1] | smooth[1:])
    return _upwind(mean, courant, left, right)


def _reconstruct(q, c, spacing, order, nested, grid_type):
    cubed = (not nested) and grid_type < 3
    if order < 7:
        return _low_order(q, c, spacing, order, cubed)
    return _high_order(q, c, spacing, order, cubed)


@partial(jax.jit, static_argnames=('axis', 'order', 'nested', 'grid_type', 'lim_fac'))
def compute(q, c, spacing, *, axis, order, nested, grid_type, lim_fac):
    """Resident-input JAX path for a normalized tile."""
    if axis == 0:
        return _reconstruct(q, c, spacing, order, nested, grid_type)
    result = _reconstruct(jnp.swapaxes(q, 0, 1), jnp.swapaxes(c, 0, 1), jnp.swapaxes(spacing, 0, 1), order, nested, grid_type)
    return jnp.swapaxes(result, 0, 1)


def checked_compute(q, c, spacing, *, axis, order, nested, grid_type, lim_fac):
    """Validate NumPy inputs and return JAX CPU faces shaped like c."""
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
