# JAX translation of FV3 fillz with DEV_GFS_PHYS undefined.
# Derived from the FV3 dynamical core, licensed under the GNU Lesser
# General Public License, version 3 or later.
# See http://www.gnu.org/licenses/.

import jax
import jax.numpy as jnp
from jax import lax


def checked_compute(q, dp):
    """Apply fillz to q[longitude, level, tracer] on the CPU."""
    cpu = jax.devices("cpu")[0]
    q = jax.device_put(q, cpu)
    dp = jax.device_put(dp, cpu)

    if q.ndim != 3 or dp.ndim != 2:
        raise ValueError("q must be 3D and dp must be 2D")
    im, km, nq = q.shape
    if im < 1 or km < 2 or nq < 1 or dp.shape != (im, km):
        raise ValueError("incompatible q and dp shapes")
    if q.dtype not in (jnp.float32, jnp.float64):
        raise TypeError("q must have float32 or float64 dtype")
    if dp.dtype not in (jnp.float32, jnp.float64):
        raise TypeError("dp must have float32 or float64 dtype")

    dp = dp.astype(q.dtype)
    levels = jnp.moveaxis(q, 1, 0)
    thickness = jnp.moveaxis(dp, 1, 0)[:, :, None]
    zero = jnp.array(0, dtype=q.dtype)

    # Transfer a top-layer deficit entirely to the second layer.
    top = levels[0]
    second = levels[1]
    top_negative = top < zero
    second = jnp.where(
        top_negative, second + top * thickness[0] / thickness[1], second
    )
    levels = levels.at[0].set(jnp.where(top_negative, zero, top))
    levels = levels.at[1].set(second)
    zfix = jnp.zeros((im, nq), dtype=jnp.bool_)

    def interior(k, state):
        levels, zfix = state
        above, current, below = levels[k - 1], levels[k], levels[k + 1]
        negative = current < zero
        zfix = zfix | negative

        borrow_above = negative & (above > zero)
        amount = jnp.minimum(
            above * thickness[k - 1], -current * thickness[k]
        )
        above_new = jnp.where(
            borrow_above, above - amount / thickness[k - 1], above
        )
        current = jnp.where(
            borrow_above, current + amount / thickness[k], current
        )

        borrow_below = negative & (current < zero) & (below > zero)
        amount = jnp.minimum(
            below * thickness[k + 1], -current * thickness[k]
        )
        below_new = jnp.where(
            borrow_below, below - amount / thickness[k + 1], below
        )
        current = jnp.where(
            borrow_below, current + amount / thickness[k], current
        )

        levels = levels.at[k - 1].set(above_new)
        levels = levels.at[k].set(current)
        levels = levels.at[k + 1].set(below_new)
        return levels, zfix

    levels, zfix = lax.fori_loop(1, km - 1, interior, (levels, zfix))

    # The bottom layer can borrow only from the layer above.
    above, bottom = levels[km - 2], levels[km - 1]
    borrow = (bottom < zero) & (above > zero)
    zfix = zfix | borrow
    amount = jnp.minimum(
        -bottom * thickness[km - 1], above * thickness[km - 2]
    )
    levels = levels.at[km - 2].set(
        jnp.where(borrow, above - amount / thickness[km - 2], above)
    )
    levels = levels.at[km - 1].set(
        jnp.where(borrow, bottom + amount / thickness[km - 1], bottom)
    )

    # The final fix excludes the top layer and runs only for marked columns
    # whose remaining mass over layers 2 through km is positive.
    def mass_sums(k, sums):
        total, positive = sums
        mass = levels[k] * thickness[k]
        return total + mass, positive + jnp.maximum(zero, mass)

    initial = (
        jnp.zeros((im, nq), dtype=q.dtype),
        jnp.zeros((im, nq), dtype=q.dtype),
    )
    total, positive = lax.fori_loop(1, km, mass_sums, initial)
    fix = zfix & (total > zero)
    safe_positive = jnp.where(fix, positive, jnp.ones_like(positive))
    factor = total / safe_positive
    mass = levels[1:] * thickness[1:]
    replacement = jnp.maximum(
        zero, factor[None, :, :] * mass / thickness[1:]
    )
    levels = levels.at[1:].set(
        jnp.where(fix[None, :, :], replacement, levels[1:])
    )
    return jnp.moveaxis(levels, 0, 1)
