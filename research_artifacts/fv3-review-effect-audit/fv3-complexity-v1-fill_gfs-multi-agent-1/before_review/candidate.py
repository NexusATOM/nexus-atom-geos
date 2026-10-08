# Translated from FV3's fv_fill_mod, fill_gfs.
#
# This source retains the provenance of the FV3 dynamical core, distributed
# under the GNU Lesser General Public License, version 3 or later.
# The original source carries no warranty, including implied warranties of
# merchantability or fitness for a particular purpose.

import jax.numpy as jnp
from jax import lax


def checked_compute(q, pe, *, q_min):
    """Apply the two sequential vertical sweeps of FV3 fill_gfs.

    q has shape (im, km), and pe has shape (im, km + 1). The returned array
    has q's shape and dtype. JAX's x64 setting is supplied by the caller.
    """
    result = jnp.asarray(q)
    pressure = jnp.asarray(pe, dtype=result.dtype)
    minimum = jnp.asarray(q_min, dtype=result.dtype)
    zero = jnp.asarray(0.0, dtype=result.dtype)
    dp = pressure[:, :-1] - pressure[:, 1:]
    km = result.shape[1]

    # Fortran k = 1, ..., km - 1: transfer a deficit to the next level.
    def bottom_up(k, field):
        current = field[:, k]
        next_level = field[:, k + 1]
        deficit = current < minimum
        transfer = ((current - minimum) * dp[:, k]) / dp[:, k + 1]
        field = field.at[:, k + 1].set(
            jnp.where(deficit, next_level + transfer, next_level)
        )
        return field.at[:, k].set(jnp.where(deficit, minimum, current))

    result = lax.fori_loop(0, km - 1, bottom_up, result)

    # Fortran k = km, ..., 2: this sweep tests against zero, not q_min.
    def top_down(step, field):
        k = km - 1 - step
        current = field[:, k]
        previous = field[:, k - 1]
        negative = current < zero
        transfer = (current * dp[:, k]) / dp[:, k - 1]
        field = field.at[:, k - 1].set(
            jnp.where(negative, previous + transfer, previous)
        )
        return field.at[:, k].set(jnp.where(negative, zero, current))

    return lax.fori_loop(0, km - 1, top_down, result)
