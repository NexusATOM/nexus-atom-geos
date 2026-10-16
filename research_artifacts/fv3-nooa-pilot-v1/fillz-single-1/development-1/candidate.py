# Translated from FV3 fv_fill_mod::fillz with DEV_GFS_PHYS undefined.
# FV3 is distributed under the GNU Lesser General Public License, version 3
# or (at your option) any later version. See the original FV3 source for the
# full license notice and warranty disclaimer.

import numpy as np
import jax
import jax.numpy as jnp
from jax import lax


def _level(array, k):
    return lax.dynamic_index_in_dim(array, k, axis=1, keepdims=False)


def _set_level(array, k, values):
    return lax.dynamic_update_slice_in_dim(array, values[:, None, :], k, axis=1)


def _fillz(q, dp):
    im, km, nq = q.shape
    zero = jnp.asarray(0, dtype=q.dtype)

    # Top layer: transfer its entire deficit into level 2.
    top = _level(q, 0)
    second = _level(q, 1)
    negative = top < zero
    second_new = jnp.where(negative, second + top * _level(dp, 0)[:, None] / _level(dp, 1)[:, None], second)
    q = _set_level(q, 1, second_new)
    q = _set_level(q, 0, jnp.where(negative, zero, top))
    zfix = jnp.zeros((im, nq), dtype=jnp.bool_)

    # Process levels in order: each transfer sees earlier updates.
    def interior(k, state):
        q, zfix = state
        current = _level(q, k)
        upper = _level(q, k - 1)
        dp_k = _level(dp, k)[:, None]
        dp_upper = _level(dp, k - 1)[:, None]
        was_negative = current < zero
        zfix = zfix | was_negative

        take_upper = was_negative & (upper > zero)
        dq = jnp.minimum(upper * dp_upper, -current * dp_k)
        upper_new = jnp.where(take_upper, upper - dq / dp_upper, upper)
        current = jnp.where(take_upper, current + dq / dp_k, current)
        q = _set_level(q, k - 1, upper_new)
        q = _set_level(q, k, current)

        lower = _level(q, k + 1)
        dp_lower = _level(dp, k + 1)[:, None]
        take_lower = was_negative & (current < zero) & (lower > zero)
        dq = jnp.minimum(lower * dp_lower, -current * dp_k)
        lower_new = jnp.where(take_lower, lower - dq / dp_lower, lower)
        current = jnp.where(take_lower, current + dq / dp_k, current)
        q = _set_level(q, k + 1, lower_new)
        q = _set_level(q, k, current)
        return q, zfix

    q, zfix = lax.fori_loop(1, km - 1, interior, (q, zfix))

    # Bottom layer borrows only when the level above is positive.
    k = km - 1
    bottom = _level(q, k)
    upper = _level(q, k - 1)
    dp_bottom = _level(dp, k)[:, None]
    dp_upper = _level(dp, k - 1)[:, None]
    take = (bottom < zero) & (upper > zero)
    zfix = zfix | take
    dup = jnp.minimum(-bottom * dp_bottom, upper * dp_upper)
    q = _set_level(q, k - 1, jnp.where(take, upper - dup / dp_upper, upper))
    q = _set_level(q, k, jnp.where(take, bottom + dup / dp_bottom, bottom))

    # The source sums levels 2..km sequentially, then rescales positive mass
    # only for columns marked by an interior or bottom correction.
    initial = jnp.zeros((im, nq), dtype=q.dtype)

    def sum_mass(k, total):
        dm = _level(q, k) * _level(dp, k)[:, None]
        return total + dm

    def sum_positive_mass(k, total):
        dm = _level(q, k) * _level(dp, k)[:, None]
        return total + jnp.maximum(zero, dm)

    sum0 = lax.fori_loop(1, km, sum_mass, initial)
    sum1 = lax.fori_loop(1, km, sum_positive_mass, initial)
    active = zfix & (sum0 > zero)
    fac = sum0 / jnp.where(active, sum1, jnp.ones_like(sum1))

    def rescale(k, q):
        dp_k = _level(dp, k)[:, None]
        old = _level(q, k)
        dm = old * dp_k
        new = jnp.maximum(zero, (fac * dm) / dp_k)
        return _set_level(q, k, jnp.where(active, new, old))

    return lax.fori_loop(1, km, rescale, q)


def checked_compute(q, dp):
    """Return the non-DEV_GFS_PHYS fillz result as a JAX CPU array."""
    q_np = np.asarray(q)
    dp_np = np.asarray(dp)
    if q_np.ndim != 3 or dp_np.ndim != 2:
        raise ValueError("q must have shape (im, km, nq) and dp shape (im, km)")
    im, km, nq = q_np.shape
    if im < 1 or km < 2 or nq < 1 or dp_np.shape != (im, km):
        raise ValueError("incompatible shapes or dimensions")
    if q_np.dtype not in (np.dtype("float32"), np.dtype("float64")):
        raise TypeError("q must be float32 or float64")
    if dp_np.dtype not in (np.dtype("float32"), np.dtype("float64")):
        raise TypeError("dp must be float32 or float64")
    if not np.all(np.isfinite(dp_np) & (dp_np > 0)):
        raise ValueError("dp must be finite and positive")

    cpu = jax.devices("cpu")[0]
    q_jax = jax.device_put(q_np, cpu)
    dp_jax = jax.device_put(jnp.asarray(dp_np, dtype=q_np.dtype), cpu)
    return jax.device_put(_fillz(q_jax, dp_jax), cpu)
