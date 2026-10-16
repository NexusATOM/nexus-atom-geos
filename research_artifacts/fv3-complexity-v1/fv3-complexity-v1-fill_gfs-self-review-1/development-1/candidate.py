# Derived from FV3's fv_fill_mod, subroutine fill_gfs.
# FV3 is distributed under the GNU Lesser General Public License,
# version 3 or (at your option) any later version.

import jax.numpy as jnp
from jax import lax


def checked_compute(q, pe, *, q_min):
    """Apply fill_gfs to a column array in the precision of q.

    q and pe have shapes (im, km) and (im, km + 1), respectively.
    q's dtype selects the reference precision (float32 or float64).
    """
    q = jnp.asarray(q)
    pe = jnp.asarray(pe, dtype=q.dtype)
    q_min = jnp.asarray(q_min, dtype=q.dtype)
    zero = jnp.asarray(0.0, dtype=q.dtype)
    dp = lax.optimization_barrier(pe[:, :-1] - pe[:, 1:])
    km = q.shape[1]

    def bottom_up(k, state):
        current = state[:, k]
        next_level = state[:, k + 1]
        needs_fill = current < q_min

        deficit = lax.optimization_barrier(current - q_min)
        mass = lax.optimization_barrier(deficit * dp[:, k])
        correction = lax.optimization_barrier(mass / dp[:, k + 1])
        updated_next = next_level + correction

        state = state.at[:, k + 1].set(
            jnp.where(needs_fill, updated_next, next_level)
        )
        state = state.at[:, k].set(jnp.where(needs_fill, q_min, current))
        return state

    q = lax.fori_loop(0, km - 1, bottom_up, q)

    def top_down(step, state):
        k = km - 1 - step
        current = state[:, k]
        previous_level = state[:, k - 1]
        needs_fill = current < zero

        mass = lax.optimization_barrier(current * dp[:, k])
        correction = lax.optimization_barrier(mass / dp[:, k - 1])
        updated_previous = previous_level + correction

        state = state.at[:, k - 1].set(
            jnp.where(needs_fill, updated_previous, previous_level)
        )
        state = state.at[:, k].set(jnp.where(needs_fill, zero, current))
        return state

    return lax.fori_loop(0, km - 1, top_down, q)
