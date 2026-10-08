# Translated from FV3 fv_fill_mod (fillz), distributed under the GNU
# Lesser General Public License, version 3 or (at your option) later.
# Copyright and license remain with the FV3 dynamical core contributors.

import jax
import jax.numpy as jnp
from jax import lax


@jax.jit
def _fillz(q, dp):
    im, km, nq = q.shape
    zero = jnp.asarray(0, dtype=q.dtype)
    one = jnp.asarray(1, dtype=q.dtype)
    zfix = jnp.zeros((im, nq), dtype=bool)

    # Top layer: transfer the entire negative amount to level 2.
    top = q[:, 0, :]
    second = q[:, 1, :]
    negative = top < zero
    second = jnp.where(negative, second + top * dp[:, 0, None] / dp[:, 1, None], second)
    q = q.at[:, 1, :].set(second)
    q = q.at[:, 0, :].set(jnp.where(negative, zero, top))

    def interior(k, state):
        q, zfix = state
        current = q[:, k, :]
        above = q[:, k - 1, :]
        below = q[:, k + 1, :]
        current_negative = current < zero
        zfix = zfix | current_negative

        borrow_above = current_negative & (above > zero)
        amount = jnp.minimum(above * dp[:, k - 1, None], -current * dp[:, k, None])
        new_above = jnp.where(borrow_above, above - amount / dp[:, k - 1, None], above)
        current = jnp.where(borrow_above, current + amount / dp[:, k, None], current)
        q = q.at[:, k - 1, :].set(new_above)

        borrow_below = (current < zero) & (below > zero)
        amount = jnp.minimum(below * dp[:, k + 1, None], -current * dp[:, k, None])
        new_below = jnp.where(borrow_below, below - amount / dp[:, k + 1, None], below)
        current = jnp.where(borrow_below, current + amount / dp[:, k, None], current)
        q = q.at[:, k + 1, :].set(new_below)
        q = q.at[:, k, :].set(current)
        return q, zfix

    q, zfix = lax.fori_loop(1, km - 1, interior, (q, zfix))

    # Bottom layer borrows only when its upper neighbor is positive.
    bottom = q[:, km - 1, :]
    above = q[:, km - 2, :]
    borrow = (bottom < zero) & (above > zero)
    zfix = zfix | borrow
    upper_mass = above * dp[:, km - 2, None]
    deficit = -bottom * dp[:, km - 1, None]
    amount = jnp.minimum(deficit, upper_mass)
    q = q.at[:, km - 2, :].set(jnp.where(borrow, above - amount / dp[:, km - 2, None], above))
    q = q.at[:, km - 1, :].set(jnp.where(borrow, bottom + amount / dp[:, km - 1, None], bottom))

    # Accumulate in vertical order, as in the source. Level 1 is excluded.
    dm = q * dp[:, :, None]
    initial = jnp.zeros((im, nq), dtype=q.dtype)

    def add_mass(k, total):
        return total + dm[:, k, :]

    def add_positive_mass(k, total):
        return total + jnp.maximum(zero, dm[:, k, :])

    sum0 = lax.fori_loop(1, km, add_mass, initial)
    sum1 = lax.fori_loop(1, km, add_positive_mass, initial)
    fix = zfix & (sum0 > zero)
    fac = sum0 / jnp.where(fix, sum1, one)
    repaired = jnp.maximum(zero, fac[:, None, :] * dm[:, 1:, :] / dp[:, 1:, None])
    q = q.at[:, 1:, :].set(jnp.where(fix[:, None, :], repaired, q[:, 1:, :]))
    return q


def checked_compute(q, dp):
    """Apply the non-DEV_GFS_PHYS fillz branch to NumPy inputs.

    q has shape (im, km, nq), dp has shape (im, km), and both use
    the same float32 or float64 dtype. The returned array is a JAX array.
    """
    q = jnp.asarray(q)
    dp = jnp.asarray(dp)
    if q.ndim != 3:
        raise ValueError('q must have shape (im, km, nq)')
    im, km, nq = q.shape
    if im < 1 or km < 2 or nq < 1 or dp.shape != (im, km):
        raise ValueError('invalid q or dp shape')
    if q.dtype not in (jnp.dtype('float32'), jnp.dtype('float64')) or dp.dtype != q.dtype:
        raise TypeError('q and dp must have the same float32 or float64 dtype')
    return _fillz(q, dp)
