# Derived from FV3's fv_fill_mod, fill_gfs.
# FV3 is distributed under the GNU Lesser General Public License,
# version 3 or (at your option) any later version.

import jax
import jax.numpy as jnp
from jax import lax


def checked_compute(q, pe, *, q_min):
    """Apply the two sequential vertical sweeps of FV3 fill_gfs."""
    q = jnp.asarray(q)
    pe = jnp.asarray(pe, dtype=q.dtype)
    q_min = jnp.asarray(q_min, dtype=q.dtype)
    zero = jnp.asarray(0.0, dtype=q.dtype)
    dp = pe[:, :-1] - pe[:, 1:]
    km = q.shape[1]

    def bottom_up(k, state):
        lower = state[:, k]
        upper = state[:, k + 1]
        needs_fill = lower < q_min

        deficit = lax.optimization_barrier(lower - q_min)
        mass = lax.optimization_barrier(deficit * dp[:, k])
        correction = lax.optimization_barrier(mass / dp[:, k + 1])
        new_upper = upper + correction

        state = state.at[:, k + 1].set(jnp.where(needs_fill, new_upper, upper))
        state = state.at[:, k].set(jnp.where(needs_fill, q_min, lower))
        return state

    q = lax.fori_loop(0, km - 1, bottom_up, q)

    def top_down(step, state):
        k = km - 1 - step
        upper = state[:, k]
        lower = state[:, k - 1]
        needs_fill = upper < zero

        mass = lax.optimization_barrier(upper * dp[:, k])
        correction = lax.optimization_barrier(mass / dp[:, k - 1])
        new_lower = lower + correction

        state = state.at[:, k - 1].set(jnp.where(needs_fill, new_lower, lower))
        state = state.at[:, k].set(jnp.where(needs_fill, zero, upper))
        return state

    return lax.fori_loop(0, km - 1, top_down, q)
