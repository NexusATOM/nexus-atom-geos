"""JAX translation of FV3 fv_fill_mod.fillz with DEV_GFS_PHYS undefined.

The original FV3 dynamical core source is distributed under the GNU Lesser
General Public License, version 3 or (at your option) any later version.
See http://www.gnu.org/licenses/.
"""

import jax.numpy as jnp
from jax import lax


def checked_compute(q, dp):
    q = jnp.asarray(q)
    dp = jnp.asarray(dp, dtype=q.dtype)
    im, km, nq = q.shape
    if dp.shape != (im, km) or im < 1 or km < 2 or nq < 1:
        raise ValueError('Expected q (im, km, nq), dp (im, km), im/nq >= 1, km >= 2')

    zero = jnp.asarray(0, dtype=q.dtype)
    one = jnp.asarray(1, dtype=q.dtype)

    # Top layer: transfer each negative value into the layer below.
    top = q[:, 0, :]
    second = q[:, 1, :]
    negative = top < zero
    second = jnp.where(negative, second + top * dp[:, 0, None] / dp[:, 1, None], second)
    q = q.at[:, 1, :].set(second)
    q = q.at[:, 0, :].set(jnp.where(negative, zero, top))
    zfix = jnp.zeros((im, nq), dtype=jnp.bool_)

    def interior(k, state):
        q, zfix = state
        above = q[:, k - 1, :]
        current = q[:, k, :]
        below = q[:, k + 1, :]
        dp_above = dp[:, k - 1, None]
        dp_current = dp[:, k, None]
        dp_below = dp[:, k + 1, None]
        needs_fix = current < zero
        zfix = zfix | needs_fix

        borrow_above = needs_fix & (above > zero)
        amount = jnp.minimum(above * dp_above, -current * dp_current)
        above = jnp.where(borrow_above, above - amount / dp_above, above)
        current = jnp.where(borrow_above, current + amount / dp_current, current)

        borrow_below = needs_fix & (current < zero) & (below > zero)
        amount = jnp.minimum(below * dp_below, -current * dp_current)
        below = jnp.where(borrow_below, below - amount / dp_below, below)
        current = jnp.where(borrow_below, current + amount / dp_current, current)

        q = q.at[:, k - 1, :].set(above)
        q = q.at[:, k, :].set(current)
        q = q.at[:, k + 1, :].set(below)
        return q, zfix

    q, zfix = lax.fori_loop(1, km - 1, interior, (q, zfix))

    # Bottom layer borrows only from the layer above.
    above = q[:, km - 2, :]
    bottom = q[:, km - 1, :]
    borrow = (bottom < zero) & (above > zero)
    zfix = zfix | borrow
    amount = jnp.minimum(-bottom * dp[:, km - 1, None], above * dp[:, km - 2, None])
    q = q.at[:, km - 2, :].set(jnp.where(borrow, above - amount / dp[:, km - 2, None], above))
    q = q.at[:, km - 1, :].set(jnp.where(borrow, bottom + amount / dp[:, km - 1, None], bottom))

    # Accumulate in vertical order, as in the source routine.
    def sum_mass(k, total):
        return total + q[:, k, :] * dp[:, k, None]

    sum0 = lax.fori_loop(1, km, sum_mass, jnp.zeros((im, nq), dtype=q.dtype))

    def sum_positive(k, total):
        mass = q[:, k, :] * dp[:, k, None]
        return total + jnp.maximum(zero, mass)

    sum1 = lax.fori_loop(1, km, sum_positive, jnp.zeros((im, nq), dtype=q.dtype))
    apply_fix = zfix & (sum0 > zero)
    factor = sum0 / jnp.where(apply_fix, sum1, one)

    def redistribute(k, q):
        mass = q[:, k, :] * dp[:, k, None]
        filled = jnp.maximum(zero, factor * mass / dp[:, k, None])
        return q.at[:, k, :].set(jnp.where(apply_fix, filled, q[:, k, :]))

    return lax.fori_loop(1, km, redistribute, q)
