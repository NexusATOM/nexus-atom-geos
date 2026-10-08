# Derived from FV3 dynamical core, fv_fill_mod::fillz.
# Copyright and license provenance: FV3 dynamical core is distributed under
# the GNU Lesser General Public License, version 3 or (at your option) later.
# See https://www.gnu.org/licenses/ for the license text.

"""JAX translation of the non-DEV_GFS_PHYS branch of FV3 fillz."""

import jax
import jax.numpy as jnp


def checked_compute(q, dp):
    """Fill tracer columns and return a JAX array on the CPU."""
    cpu = jax.devices("cpu")[0]
    result = jax.device_put(jnp.asarray(q), cpu)
    thickness = jax.device_put(jnp.asarray(dp, dtype=result.dtype), cpu)

    if result.ndim != 3:
        raise ValueError("q must have shape (im, km, nq)")
    im, km, nq = result.shape
    if im < 1 or km < 2 or nq < 1 or thickness.shape != (im, km):
        raise ValueError("invalid q or dp shape")
    if result.dtype not in (jnp.dtype("float32"), jnp.dtype("float64")):
        raise TypeError("q must be float32 or float64")

    zero = jnp.asarray(0, dtype=result.dtype)
    one = jnp.asarray(1, dtype=result.dtype)

    for tracer in range(nq):
        field = result[:, :, tracer]

        # Top layer: transfer its entire negative mass to level 2.
        top = field[:, 0]
        second = field[:, 1]
        negative = top < zero
        new_second = jnp.where(
            negative, second + top * thickness[:, 0] / thickness[:, 1], second
        )
        field = field.at[:, 1].set(new_second)
        field = field.at[:, 0].set(jnp.where(negative, zero, top))

        zfix = jnp.zeros((im,), dtype=bool)

        # Interior levels are visited in increasing Fortran k order. The lower
        # neighbor check sees the level after any transfer from above.
        for level in range(1, km - 1):
            current = field[:, level]
            above = field[:, level - 1]
            below = field[:, level + 1]
            negative = current < zero
            zfix = zfix | negative

            borrow_above = negative & (above > zero)
            dq = jnp.minimum(
                above * thickness[:, level - 1],
                -current * thickness[:, level],
            )
            new_above = jnp.where(
                borrow_above, above - dq / thickness[:, level - 1], above
            )
            current = jnp.where(
                borrow_above, current + dq / thickness[:, level], current
            )
            field = field.at[:, level - 1].set(new_above)

            borrow_below = negative & (current < zero) & (below > zero)
            dq = jnp.minimum(
                below * thickness[:, level + 1],
                -current * thickness[:, level],
            )
            new_below = jnp.where(
                borrow_below, below - dq / thickness[:, level + 1], below
            )
            current = jnp.where(
                borrow_below, current + dq / thickness[:, level], current
            )
            field = field.at[:, level + 1].set(new_below)
            field = field.at[:, level].set(current)

        # Bottom layer.
        bottom = field[:, km - 1]
        above = field[:, km - 2]
        borrow_above = (bottom < zero) & (above > zero)
        zfix = zfix | borrow_above
        qup = above * thickness[:, km - 2]
        qly = -bottom * thickness[:, km - 1]
        dup = jnp.minimum(qly, qup)
        field = field.at[:, km - 2].set(
            jnp.where(borrow_above, above - dup / thickness[:, km - 2], above)
        )
        field = field.at[:, km - 1].set(
            jnp.where(borrow_above, bottom + dup / thickness[:, km - 1], bottom)
        )

        # Compute masses and both sums in the source's level order. A column
        # with insufficient total mass retains its remaining negatives.
        masses = []
        sum0 = jnp.zeros((im,), dtype=result.dtype)
        for level in range(1, km):
            mass = field[:, level] * thickness[:, level]
            masses.append(mass)
            sum0 = sum0 + mass

        sum1 = jnp.zeros((im,), dtype=result.dtype)
        for mass in masses:
            sum1 = sum1 + jnp.maximum(zero, mass)

        fix = zfix & (sum0 > zero)
        fac = sum0 / jnp.where(fix, sum1, one)
        for level, mass in enumerate(masses, start=1):
            filled = jnp.maximum(zero, fac * mass / thickness[:, level])
            field = field.at[:, level].set(
                jnp.where(fix, filled, field[:, level])
            )

        result = result.at[:, :, tracer].set(field)

    return result
