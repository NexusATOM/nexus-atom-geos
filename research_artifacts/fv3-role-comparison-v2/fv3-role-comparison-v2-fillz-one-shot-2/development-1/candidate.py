# ***********************************************************************
# *                   GNU Lesser General Public License
# *
# * This file is part of the FV3 dynamical core.
# *
# * The FV3 dynamical core is free software: you can redistribute it
# * and/or modify it under the terms of the GNU Lesser General Public
# * License as published by the Free Software Foundation, either version
# * 3 of the License, or (at your option) any later version.
# *
# * The FV3 dynamical core is distributed in the hope that it will be
# * useful, but WITHOUT ANY WARRANTY; without even the implied warranty
# * of MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the GNU
# * General Public License for more details.
# *
# * You should have received a copy of the GNU Lesser General Public
# * License along with the FV3 dynamical core.
# * If not, see <http://www.gnu.org/licenses/>.
# ***********************************************************************
"""JAX translation of fv_fill_mod:fillz with DEV_GFS_PHYS undefined."""

import jax
import jax.numpy as jnp
from jax import lax


def _fillz(q, dp):
    im, km, nq = q.shape
    zero = jnp.zeros((im, nq), dtype=q.dtype)
    one = jnp.asarray(1.0, dtype=q.dtype)

    # The top layer sends its entire deficit to the next layer.
    top = q[:, 0, :]
    second = q[:, 1, :]
    top_negative = top < zero
    second_new = second + top * dp[:, 0, None] / dp[:, 1, None]
    q = q.at[:, 1, :].set(jnp.where(top_negative, second_new, second))
    q = q.at[:, 0, :].set(jnp.where(top_negative, zero, top))

    zfix = jnp.zeros((im, nq), dtype=jnp.bool_)

    def interior(k, state):
        q, zfix = state
        above = q[:, k - 1, :]
        middle = q[:, k, :]
        below = q[:, k + 1, :]
        dpa = dp[:, k - 1, None]
        dpm = dp[:, k, None]
        dpb = dp[:, k + 1, None]

        negative = middle < zero
        zfix = zfix | negative

        borrow_above = negative & (above > zero)
        dq_above = jnp.minimum(above * dpa, -middle * dpm)
        above_new = jnp.where(borrow_above, above - dq_above / dpa, above)
        middle_after_above = jnp.where(
            borrow_above, middle + dq_above / dpm, middle
        )
        q = q.at[:, k - 1, :].set(above_new)

        borrow_below = negative & (middle_after_above < zero) & (below > zero)
        dq_below = jnp.minimum(below * dpb, -middle_after_above * dpm)
        below_new = jnp.where(borrow_below, below - dq_below / dpb, below)
        middle_new = jnp.where(
            borrow_below, middle_after_above + dq_below / dpm,
            middle_after_above,
        )
        q = q.at[:, k + 1, :].set(below_new)
        q = q.at[:, k, :].set(middle_new)
        return q, zfix

    q, zfix = lax.fori_loop(1, km - 1, interior, (q, zfix))

    # The bottom layer borrows only when the layer immediately above is positive.
    above = q[:, km - 2, :]
    bottom = q[:, km - 1, :]
    dpa = dp[:, km - 2, None]
    dpb = dp[:, km - 1, None]
    borrow = (bottom < zero) & (above > zero)
    zfix = zfix | borrow
    qup = above * dpa
    qly = -bottom * dpb
    dup = jnp.minimum(qly, qup)
    q = q.at[:, km - 2, :].set(
        jnp.where(borrow, above - dup / dpa, above)
    )
    q = q.at[:, km - 1, :].set(
        jnp.where(borrow, bottom + dup / dpb, bottom)
    )

    # Retain the source's ordered accumulation over levels 2 through km.
    dm = q * dp[:, :, None]

    def add_mass(k, total):
        return total + dm[:, k, :]

    sum0 = lax.fori_loop(1, km, add_mass, zero)

    def add_positive_mass(k, total):
        return total + jnp.maximum(zero, dm[:, k, :])

    sum1 = lax.fori_loop(1, km, add_positive_mass, zero)
    fix = zfix & (sum0 > zero)
    safe_sum1 = jnp.where(fix, sum1, one)
    fac = sum0 / safe_sum1

    def redistribute(k, q):
        old = q[:, k, :]
        replacement = jnp.maximum(
            zero, fac * dm[:, k, :] / dp[:, k, None]
        )
        return q.at[:, k, :].set(jnp.where(fix, replacement, old))

    return lax.fori_loop(1, km, redistribute, q)


_fillz_cpu = jax.jit(_fillz, backend="cpu")


def checked_compute(q, dp):
    """Apply fillz to q(im, km, nq) using positive pressure thickness dp."""
    q_array = jnp.asarray(q)
    if q_array.ndim != 3:
        raise ValueError("q must have shape (im, km, nq)")
    im, km, nq = q_array.shape
    if im < 1 or km < 2 or nq < 1:
        raise ValueError("require im >= 1, km >= 2, and nq >= 1")
    if q_array.dtype not in (jnp.dtype("float32"), jnp.dtype("float64")):
        raise TypeError("q must have float32 or float64 dtype")
    dp_array = jnp.asarray(dp, dtype=q_array.dtype)
    if dp_array.shape != (im, km):
        raise ValueError("dp must have shape (im, km)")
    return _fillz_cpu(q_array, dp_array)
