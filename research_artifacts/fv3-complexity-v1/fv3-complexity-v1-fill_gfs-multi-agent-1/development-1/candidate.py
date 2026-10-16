# Translated from FV3's fv_fill_mod, subroutine fill_gfs.
# FV3 is distributed under the GNU Lesser General Public License,
# version 3 or later, without warranty. See the original FV3 source
# for the full license notice.

import jax
import jax.numpy as jnp
from jax import lax


def checked_compute(q, pe, *, q_min):
    """Return the result of fill_gfs's two sequential vertical sweeps.

    q has shape (im, km), pe has shape (im, km + 1), and all inputs use
    the selected reference precision. The returned array has q's shape
    and dtype and resides on a JAX CPU device.
    """
    cpu = jax.devices("cpu")[0]
    with jax.default_device(cpu):
        field = jax.device_put(jnp.asarray(q), cpu)
        pressure = jax.device_put(jnp.asarray(pe, dtype=field.dtype), cpu)
        minimum = jnp.asarray(q_min, dtype=field.dtype)
        zero = jnp.asarray(0.0, dtype=field.dtype)
        dp = pressure[:, :-1] - pressure[:, 1:]
        km = field.shape[1]

        # Fortran k = 1, ..., km - 1.
        def bottom_up(k, current_field):
            value = current_field[:, k]
            neighbor = current_field[:, k + 1]
            below_minimum = value < minimum
            transfer = ((value - minimum) * dp[:, k]) / dp[:, k + 1]
            current_field = current_field.at[:, k + 1].set(
                jnp.where(below_minimum, neighbor + transfer, neighbor)
            )
            return current_field.at[:, k].set(
                jnp.where(below_minimum, minimum, value)
            )

        field = lax.fori_loop(0, km - 1, bottom_up, field)

        # Fortran k = km, ..., 2; this comparison uses zero, not q_min.
        def top_down(step, current_field):
            k = km - 1 - step
            value = current_field[:, k]
            neighbor = current_field[:, k - 1]
            negative = value < zero
            transfer = (value * dp[:, k]) / dp[:, k - 1]
            current_field = current_field.at[:, k - 1].set(
                jnp.where(negative, neighbor + transfer, neighbor)
            )
            return current_field.at[:, k].set(jnp.where(negative, zero, value))

        return lax.fori_loop(0, km - 1, top_down, field)
