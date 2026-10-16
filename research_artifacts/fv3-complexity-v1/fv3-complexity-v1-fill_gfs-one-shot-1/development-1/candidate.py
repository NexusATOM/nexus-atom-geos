# Copyright (c) FV3 dynamical core contributors.
# This translation derives from fv_fill_mod, distributed under the GNU Lesser
# General Public License, version 3 or (at your option) any later version.
# See the FV3 distribution for the full license and warranty notice.
"""JAX translation of the supplied FV3 fill_gfs routine."""

import jax.numpy as jnp
from jax import lax


def checked_compute(q, pe, *, q_min):
    """Apply the two sequential vertical sweeps of FV3 fill_gfs."""
    q = jnp.asarray(q)
    pe = jnp.asarray(pe, dtype=q.dtype)
    q_min = jnp.asarray(q_min, dtype=q.dtype)
    zero = jnp.zeros((), dtype=q.dtype)
    km = q.shape[1]

    # Fortran: dp(i,k) = pe2(i,k) - pe2(i,k+1).
    dp = pe[:, :-1] - pe[:, 1:]

    def column_at(a, k):
        return lax.dynamic_slice_in_dim(a, k, 1, axis=1)

    def put_column(a, k, values):
        return lax.dynamic_update_slice_in_dim(a, values, k, axis=1)

    def bottom_up(k, state):
        next_k = k + 1
        current = column_at(state, k)
        above = column_at(state, next_k)
        current_dp = column_at(dp, k)
        above_dp = column_at(dp, next_k)
        needs_fill = current < q_min

        deficit = lax.optimization_barrier(current - q_min)
        weighted = lax.optimization_barrier(deficit * current_dp)
        transfer = lax.optimization_barrier(weighted / above_dp)
        new_above = jnp.where(needs_fill, above + transfer, above)
        new_current = jnp.where(needs_fill, q_min, current)
        state = put_column(state, next_k, new_above)
        return put_column(state, k, new_current)

    q = lax.fori_loop(0, km - 1, bottom_up, q)

    def top_down(step, state):
        k = km - 1 - step
        below_k = k - 1
        current = column_at(state, k)
        below = column_at(state, below_k)
        current_dp = column_at(dp, k)
        below_dp = column_at(dp, below_k)
        needs_fill = current < zero

        weighted = lax.optimization_barrier(current * current_dp)
        transfer = lax.optimization_barrier(weighted / below_dp)
        new_below = jnp.where(needs_fill, below + transfer, below)
        new_current = jnp.where(needs_fill, zero, current)
        state = put_column(state, below_k, new_below)
        return put_column(state, k, new_current)

    return lax.fori_loop(0, km - 1, top_down, q)
