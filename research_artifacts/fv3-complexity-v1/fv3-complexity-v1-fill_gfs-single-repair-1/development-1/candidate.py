# Translated from FV3 dynamical core, module fv_fill_mod, subroutine fill_gfs.
#
# Copyright and license provenance: the supplied Fortran source is part of
# the FV3 dynamical core and is distributed under the GNU Lesser General
# Public License, version 3 or (at your option) any later version. It is
# provided without warranty. See the GNU Lesser General Public License for
# details.

"""JAX translation of the supplied FV3 fill_gfs subroutine."""

import jax.numpy as jnp
from jax import lax


def checked_compute(q, pe, *, q_min):
    """Apply the two sequential vertical sweeps of fill_gfs.

    q has shape (im, km), and pe has shape (im, km + 1). The input contract
    requires decreasing interface pressures and km >= 2. The result has the
    same shape and floating-point precision as q.
    """
    result = jnp.asarray(q)
    pressure = jnp.asarray(pe, dtype=result.dtype)
    minimum = jnp.asarray(q_min, dtype=result.dtype)
    zero = jnp.asarray(0, dtype=result.dtype)
    km = result.shape[1]

    # Fortran: dp(i,k) = pe2(i,k) - pe2(i,k+1).
    dp = pressure[:, :-1] - pressure[:, 1:]

    # From bottom up: k = 1, ..., km-1 in Fortran indexing.
    def bottom_up(k, state):
        current = state[:, k]
        neighbor = state[:, k + 1]
        below_minimum = current < minimum
        transfer = ((current - minimum) * dp[:, k]) / dp[:, k + 1]
        state = state.at[:, k + 1].set(
            jnp.where(below_minimum, neighbor + transfer, neighbor)
        )
        return state.at[:, k].set(
            jnp.where(below_minimum, minimum, current)
        )

    result = lax.fori_loop(0, km - 1, bottom_up, result)

    # From top down: k = km, ..., 2 in Fortran indexing. This sweep checks
    # against zero, as in the source, rather than against q_min.
    def top_down(step, state):
        k = km - 1 - step
        current = state[:, k]
        neighbor = state[:, k - 1]
        negative = current < zero
        transfer = (current * dp[:, k]) / dp[:, k - 1]
        state = state.at[:, k - 1].set(
            jnp.where(negative, neighbor + transfer, neighbor)
        )
        return state.at[:, k].set(jnp.where(negative, zero, current))

    return lax.fori_loop(0, km - 1, top_down, result)
