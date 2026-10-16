# ***********************************************************************
# *                   GNU Lesser General Public License
# *
# * This file is part of the FV3 dynamical core.
# *
# * The FV3 dynamical core is free software: you can redistribute it
# * and/or modify it under the terms of the
# * GNU Lesser General Public License as published by the
# * Free Software Foundation, either version 3 of the License, or
# * (at your option) any later version.
# *
# * The FV3 dynamical core is distributed in the hope that it will be
# * useful, but WITHOUT ANYWARRANTY; without even the implied warranty
# * of MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.
# * See the GNU General Public License for more details.
# *
# * You should have received a copy of the GNU Lesser General Public
# * License along with the FV3 dynamical core.
# * If not, see <http://www.gnu.org/licenses/>.
# ***********************************************************************
"""JAX translation of fv_fill_mod.fillz with DEV_GFS_PHYS undefined."""

import jax
import jax.numpy as jnp
from jax import lax


def _mass(value, thickness):
    # Keep the multiplication as a separately rounded operation.
    return lax.optimization_barrier(value * thickness)


def _ratio(mass, thickness):
    # Keep division separate from the following addition or subtraction.
    return lax.optimization_barrier(mass / thickness)


def _fillz_impl(q, dp):
    im, km, nq = q.shape
    zero = jnp.asarray(0, dtype=q.dtype)

    def fill_tracer(ic, q_all):
        column = lax.dynamic_index_in_dim(q_all, ic, axis=2, keepdims=False)
        zfix = jnp.zeros((im,), dtype=jnp.bool_)

        # Top layer: pass a negative value to level 2.
        top = column[:, 0]
        second = column[:, 1]
        negative = top < zero
        transferred = second + _ratio(_mass(top, dp[:, 0]), dp[:, 1])
        column = column.at[:, 1].set(jnp.where(negative, transferred, second))
        column = column.at[:, 0].set(jnp.where(negative, zero, top))

        def fill_interior(k, state):
            col, flags = state
            current = col[:, k]
            above = col[:, k - 1]
            below = col[:, k + 1]
            negative_here = current < zero
            flags = flags | negative_here

            borrow_above = negative_here & (above > zero)
            amount_above = jnp.minimum(
                _mass(above, dp[:, k - 1]), _mass(-current, dp[:, k])
            )
            next_above = above - _ratio(amount_above, dp[:, k - 1])
            next_current = current + _ratio(amount_above, dp[:, k])
            above = jnp.where(borrow_above, next_above, above)
            current = jnp.where(borrow_above, next_current, current)
            col = col.at[:, k - 1].set(above)

            borrow_below = negative_here & (current < zero) & (below > zero)
            amount_below = jnp.minimum(
                _mass(below, dp[:, k + 1]), _mass(-current, dp[:, k])
            )
            next_below = below - _ratio(amount_below, dp[:, k + 1])
            next_current = current + _ratio(amount_below, dp[:, k])
            below = jnp.where(borrow_below, next_below, below)
            current = jnp.where(borrow_below, next_current, current)
            col = col.at[:, k + 1].set(below)
            col = col.at[:, k].set(current)
            return col, flags

        column, zfix = lax.fori_loop(1, km - 1, fill_interior, (column, zfix))

        # Bottom layer: borrow only if the level above is positive.
        k = km - 1
        current = column[:, k]
        above = column[:, k - 1]
        borrow = (current < zero) & (above > zero)
        zfix = zfix | borrow
        qup = _mass(above, dp[:, k - 1])
        qly = _mass(-current, dp[:, k])
        amount = jnp.minimum(qly, qup)
        column = column.at[:, k - 1].set(
            jnp.where(borrow, above - _ratio(amount, dp[:, k - 1]), above)
        )
        column = column.at[:, k].set(
            jnp.where(borrow, current + _ratio(amount, dp[:, k]), current)
        )

        # The final check excludes the top layer and sums in vertical order.
        dm = jnp.zeros((im, km), dtype=q.dtype)
        sum0 = jnp.zeros((im,), dtype=q.dtype)

        def accumulate_mass(level, state):
            masses, total = state
            mass = _mass(column[:, level], dp[:, level])
            masses = masses.at[:, level].set(mass)
            return masses, total + mass

        dm, sum0 = lax.fori_loop(1, km, accumulate_mass, (dm, sum0))

        def accumulate_positive(level, total):
            return total + jnp.maximum(zero, dm[:, level])

        sum1 = lax.fori_loop(
            1, km, accumulate_positive, jnp.zeros((im,), dtype=q.dtype)
        )
        redistribute = zfix & (sum0 > zero)
        safe_sum1 = jnp.where(redistribute, sum1, jnp.ones_like(sum1))
        fac = _ratio(sum0, safe_sum1)

        def rescale(level, col):
            old = col[:, level]
            corrected = jnp.maximum(
                zero, _ratio(_mass(fac, dm[:, level]), dp[:, level])
            )
            return col.at[:, level].set(jnp.where(redistribute, corrected, old))

        column = lax.fori_loop(1, km, rescale, column)
        return q_all.at[:, :, ic].set(column)

    return lax.fori_loop(0, nq, fill_tracer, q)


_fillz_jit = jax.jit(_fillz_impl, backend="cpu")


def checked_compute(q, dp):
    """Return a CPU JAX array shaped like q, using q's float precision."""
    cpu = jax.devices("cpu")[0]
    q = jnp.asarray(jax.device_put(q, cpu))
    dp = jnp.asarray(jax.device_put(dp, cpu))
    if q.ndim != 3:
        raise ValueError("q must have shape (im, km, nq)")
    im, km, nq = q.shape
    if im < 1 or km < 2 or nq < 1 or dp.shape != (im, km):
        raise ValueError("invalid q or dp shape")
    if q.dtype not in (jnp.float32, jnp.float64) or dp.dtype != q.dtype:
        raise TypeError("q and dp must have the same float32 or float64 dtype")
    return _fillz_jit(q, dp)
