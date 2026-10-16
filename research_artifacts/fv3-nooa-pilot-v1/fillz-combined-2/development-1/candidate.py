# Derived from FV3 fv_fill_mod, distributed under the GNU Lesser General Public License,
# version 3 or (at your option) any later version.
# See http://www.gnu.org/licenses/ for license details.

import jax
import jax.numpy as jnp
from jax import lax
import numpy as np


def checked_compute(q, dp):
    """Translate fillz with DEV_GFS_PHYS undefined.

    q and dp are NumPy arrays of the same float32 or float64 dtype.
    The result is a JAX array on the CPU with the shape and dtype of q.
    """
    q_input = np.asarray(q)
    dp_input = np.asarray(dp)
    if q_input.ndim != 3:
        raise ValueError('q must have shape (im, km, nq)')
    im, km, nq = q_input.shape
    if im < 1 or km < 2 or nq < 1:
        raise ValueError('im and nq must be positive, and km must be at least 2')
    if dp_input.shape != (im, km):
        raise ValueError('dp must have shape (im, km)')
    if q_input.dtype not in (np.dtype('float32'), np.dtype('float64')):
        raise TypeError('q must be float32 or float64')
    if dp_input.dtype != q_input.dtype:
        raise TypeError('dp must have the same dtype as q')
    if not np.all(np.isfinite(dp_input) & (dp_input > 0)):
        raise ValueError('dp must be finite and strictly positive')

    cpu = jax.devices('cpu')[0]
    values = jax.device_put(q_input, cpu)
    thickness = jax.device_put(dp_input, cpu)
    zero = jnp.zeros((im, nq), dtype=values.dtype)

    top = values[:, 0, :]
    second = values[:, 1, :]
    top_negative = top < 0
    transferred_second = second + top * thickness[:, 0, None] / thickness[:, 1, None]
    values = values.at[:, 0, :].set(jnp.where(top_negative, zero, top))
    values = values.at[:, 1, :].set(jnp.where(top_negative, transferred_second, second))

    def interior_step(k, state):
        values, zfix = state
        current = values[:, k, :]
        above = values[:, k - 1, :]
        below = values[:, k + 1, :]
        negative = current < 0
        zfix = zfix | negative

        borrow_above = negative & (above > 0)
        mass_above = jnp.minimum(
            above * thickness[:, k - 1, None],
            -current * thickness[:, k, None],
        )
        new_above = above - mass_above / thickness[:, k - 1, None]
        new_current = current + mass_above / thickness[:, k, None]
        above = jnp.where(borrow_above, new_above, above)
        current = jnp.where(borrow_above, new_current, current)
        values = values.at[:, k - 1, :].set(above)

        borrow_below = negative & (current < 0) & (below > 0)
        mass_below = jnp.minimum(
            below * thickness[:, k + 1, None],
            -current * thickness[:, k, None],
        )
        new_below = below - mass_below / thickness[:, k + 1, None]
        new_current = current + mass_below / thickness[:, k, None]
        below = jnp.where(borrow_below, new_below, below)
        current = jnp.where(borrow_below, new_current, current)
        values = values.at[:, k + 1, :].set(below)
        values = values.at[:, k, :].set(current)
        return values, zfix

    values, zfix = lax.fori_loop(
        1, km - 1, interior_step, (values, jnp.zeros((im, nq), dtype=bool))
    )

    bottom = values[:, km - 1, :]
    above = values[:, km - 2, :]
    borrow = (bottom < 0) & (above > 0)
    zfix = zfix | borrow
    amount = jnp.minimum(
        -bottom * thickness[:, km - 1, None],
        above * thickness[:, km - 2, None],
    )
    new_above = above - amount / thickness[:, km - 2, None]
    new_bottom = bottom + amount / thickness[:, km - 1, None]
    values = values.at[:, km - 2, :].set(jnp.where(borrow, new_above, above))
    values = values.at[:, km - 1, :].set(jnp.where(borrow, new_bottom, bottom))

    # The final check visits levels 2..km only, in ascending order.
    dm = values[:, 1:, :] * thickness[:, 1:, None]
    sum0 = lax.fori_loop(0, km - 1, lambda k, total: total + dm[:, k, :], zero)
    sum1 = lax.fori_loop(
        0, km - 1,
        lambda k, total: total + jnp.maximum(zero, dm[:, k, :]),
        zero,
    )
    rescale = zfix & (sum0 > 0)
    fac = sum0 / jnp.where(rescale, sum1, jnp.ones_like(sum1))

    def final_step(k, values):
        original = values[:, k, :]
        replacement = jnp.maximum(
            zero, fac * dm[:, k - 1, :] / thickness[:, k, None]
        )
        return values.at[:, k, :].set(jnp.where(rescale, replacement, original))

    return lax.fori_loop(1, km, final_step, values)
