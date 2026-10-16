# Derived from the FV3 dynamical core, module fv_fill_mod, subroutine fillz.
# Original source notice:
#***********************************************************************
#*                   GNU Lesser General Public License
#*
#* This file is part of the FV3 dynamical core.
#*
#* The FV3 dynamical core is free software: you can redistribute it
#* and/or modify it under the terms of the
#* GNU Lesser General Public License as published by the
#* Free Software Foundation, either version 3 of the License, or
#* (at your option) any later version.
#*
#* The FV3 dynamical core is distributed in the hope that it will be
#* useful, but WITHOUT ANYWARRANTY; without even the implied warranty
#* of MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.
#* See the GNU General Public License for more details.
#*
#* You should have received a copy of the GNU Lesser General Public
#* License along with the FV3 dynamical core.
#* If not, see <http://www.gnu.org/licenses/>.
#***********************************************************************
"""JAX translation of fillz with DEV_GFS_PHYS undefined."""

import numpy as np
import jax
import jax.numpy as jnp
from jax import lax


def checked_compute(q, dp):
    """Return the filled tracer field as a JAX array on the CPU."""
    if len(q.shape) != 3:
        raise ValueError("q must have shape (im, km, nq)")
    im, km, nq = q.shape
    if im < 1 or km < 2 or nq < 1:
        raise ValueError("require im >= 1, km >= 2, and nq >= 1")
    if dp.shape != (im, km):
        raise ValueError("dp must have shape (im, km)")
    if q.dtype not in (np.dtype("float32"), np.dtype("float64")):
        raise TypeError("q must be float32 or float64")
    if dp.dtype != q.dtype:
        raise TypeError("dp and q must have the same dtype")

    cpu = jax.devices("cpu")[0]
    state = jax.device_put(q, cpu)
    thickness = jax.device_put(dp, cpu)
    zero = jnp.asarray(0.0, dtype=state.dtype)
    if not bool(jnp.all(jnp.isfinite(thickness) & (thickness > zero))):
        raise ValueError("dp must be finite and positive")

    def fill_tracer(ic, all_q):
        field = all_q[:, :, ic]

        top = field[:, 0]
        second = field[:, 1]
        top_negative = top < zero
        second = jnp.where(
            top_negative,
            second + top * thickness[:, 0] / thickness[:, 1],
            second,
        )
        field = field.at[:, 1].set(second)
        field = field.at[:, 0].set(jnp.where(top_negative, zero, top))

        def interior_step(k, carry):
            field, zfix = carry
            above = field[:, k - 1]
            current = field[:, k]
            below = field[:, k + 1]
            negative = current < zero
            zfix = zfix | negative

            borrow_above = negative & (above > zero)
            dq_above = jnp.minimum(
                above * thickness[:, k - 1],
                -current * thickness[:, k],
            )
            new_above = jnp.where(
                borrow_above,
                above - dq_above / thickness[:, k - 1],
                above,
            )
            current = jnp.where(
                borrow_above,
                current + dq_above / thickness[:, k],
                current,
            )

            borrow_below = negative & (current < zero) & (below > zero)
            dq_below = jnp.minimum(
                below * thickness[:, k + 1],
                -current * thickness[:, k],
            )
            new_below = jnp.where(
                borrow_below,
                below - dq_below / thickness[:, k + 1],
                below,
            )
            current = jnp.where(
                borrow_below,
                current + dq_below / thickness[:, k],
                current,
            )
            field = field.at[:, k - 1].set(new_above)
            field = field.at[:, k].set(current)
            field = field.at[:, k + 1].set(new_below)
            return field, zfix

        field, zfix = lax.fori_loop(
            1, km - 1, interior_step,
            (field, jnp.zeros((im,), dtype=jnp.bool_)),
        )

        bottom = field[:, km - 1]
        above = field[:, km - 2]
        borrow_bottom = (bottom < zero) & (above > zero)
        zfix = zfix | borrow_bottom
        qup = above * thickness[:, km - 2]
        qly = -bottom * thickness[:, km - 1]
        dup = jnp.minimum(qly, qup)
        field = field.at[:, km - 2].set(
            jnp.where(borrow_bottom, above - dup / thickness[:, km - 2], above)
        )
        field = field.at[:, km - 1].set(
            jnp.where(borrow_bottom, bottom + dup / thickness[:, km - 1], bottom)
        )

        def add_mass(k, total):
            return total + field[:, k] * thickness[:, k]

        sum0 = lax.fori_loop(
            1, km, add_mass, jnp.zeros((im,), dtype=state.dtype)
        )

        def add_positive_mass(k, total):
            dm = field[:, k] * thickness[:, k]
            return total + jnp.maximum(zero, dm)

        sum1 = lax.fori_loop(
            1, km, add_positive_mass, jnp.zeros((im,), dtype=state.dtype)
        )
        fix = zfix & (sum0 > zero)
        safe_sum1 = jnp.where(fix, sum1, jnp.ones_like(sum1))
        fac = sum0 / safe_sum1

        def rescale(k, field):
            old = field[:, k]
            dm = old * thickness[:, k]
            replacement = jnp.maximum(zero, fac * dm / thickness[:, k])
            return field.at[:, k].set(jnp.where(fix, replacement, old))

        field = lax.fori_loop(1, km, rescale, field)
        return all_q.at[:, :, ic].set(field)

    return lax.fori_loop(0, nq, fill_tracer, state)
