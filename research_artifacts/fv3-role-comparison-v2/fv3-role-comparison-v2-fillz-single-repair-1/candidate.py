# Derived from FV3 fv_fill_mod, fillz (DEV_GFS_PHYS undefined).
# Copyright and license provenance: the supplied FV3 source is distributed
# under the GNU Lesser General Public License, version 3 or later.
# See <http://www.gnu.org/licenses/>.

import jax
import jax.numpy as jnp
from jax import lax


@jax.jit
def _fillz(q, dp):
    im, km, nq = q.shape
    zero = jnp.asarray(0.0, dtype=q.dtype)
    one = jnp.asarray(1.0, dtype=q.dtype)

    def tracer_step(ic, values):
        zfix = jnp.zeros((im,), dtype=jnp.bool_)

        # Top layer: transfer its entire negative mass into level 2.
        top = values[:, 0, ic]
        next_level = values[:, 1, ic]
        negative = top < zero
        transferred = next_level + top * dp[:, 0] / dp[:, 1]
        values = values.at[:, 1, ic].set(jnp.where(negative, transferred, next_level))
        values = values.at[:, 0, ic].set(jnp.where(negative, zero, top))

        def interior_step(k, state):
            values, zfix = state
            above = values[:, k - 1, ic]
            current = values[:, k, ic]
            below = values[:, k + 1, ic]
            was_negative = current < zero
            zfix = zfix | was_negative

            borrow_above = was_negative & (above > zero)
            dq = jnp.minimum(above * dp[:, k - 1], -current * dp[:, k])
            above_after = jnp.where(borrow_above, above - dq / dp[:, k - 1], above)
            current_after = jnp.where(borrow_above, current + dq / dp[:, k], current)

            borrow_below = was_negative & (current_after < zero) & (below > zero)
            dq = jnp.minimum(below * dp[:, k + 1], -current_after * dp[:, k])
            below_after = jnp.where(borrow_below, below - dq / dp[:, k + 1], below)
            current_after = jnp.where(
                borrow_below, current_after + dq / dp[:, k], current_after
            )

            values = values.at[:, k - 1, ic].set(above_after)
            values = values.at[:, k, ic].set(current_after)
            values = values.at[:, k + 1, ic].set(below_after)
            return values, zfix

        values, zfix = lax.fori_loop(1, km - 1, interior_step, (values, zfix))

        # Bottom layer borrows only when the level above is positive.
        above = values[:, km - 2, ic]
        bottom = values[:, km - 1, ic]
        borrow = (bottom < zero) & (above > zero)
        zfix = zfix | borrow
        qup = above * dp[:, km - 2]
        qly = -bottom * dp[:, km - 1]
        dup = jnp.minimum(qly, qup)
        values = values.at[:, km - 2, ic].set(
            jnp.where(borrow, above - dup / dp[:, km - 2], above)
        )
        values = values.at[:, km - 1, ic].set(
            jnp.where(borrow, bottom + dup / dp[:, km - 1], bottom)
        )

        # Accumulate in ascending level order, as in the Fortran loops.
        def add_mass(k, total):
            dm = values[:, k, ic] * dp[:, k]
            return total + dm

        sum0 = lax.fori_loop(1, km, add_mass, jnp.zeros((im,), dtype=q.dtype))

        def add_positive_mass(k, total):
            dm = values[:, k, ic] * dp[:, k]
            return total + jnp.maximum(zero, dm)

        sum1 = lax.fori_loop(
            1, km, add_positive_mass, jnp.zeros((im,), dtype=q.dtype)
        )
        fix = zfix & (sum0 > zero)
        fac = sum0 / jnp.where(fix, sum1, one)

        def rescale(k, values):
            old = values[:, k, ic]
            dm = old * dp[:, k]
            replacement = jnp.maximum(zero, fac * dm / dp[:, k])
            return values.at[:, k, ic].set(jnp.where(fix, replacement, old))

        return lax.fori_loop(1, km, rescale, values)

    return lax.fori_loop(0, nq, tracer_step, q)


def checked_compute(q, dp):
    """Return the non-DEV_GFS_PHYS fillz result as a JAX array.

    q has shape (im, km, nq); dp has shape (im, km). Inputs use the
    reference precision, float32 or float64. The harness enables JAX x64.
    """
    q_array = jnp.asarray(q)
    if q_array.ndim != 3:
        raise ValueError("q must have shape (im, km, nq)")
    im, km, nq = q_array.shape
    if im < 1 or km < 2 or nq < 1:
        raise ValueError("im and nq must be positive, and km must be at least 2")
    if q_array.dtype not in (jnp.dtype("float32"), jnp.dtype("float64")):
        raise TypeError("q must have float32 or float64 dtype")
    dp_array = jnp.asarray(dp, dtype=q_array.dtype)
    if dp_array.shape != (im, km):
        raise ValueError("dp must have shape (im, km)")
    return _fillz(q_array, dp_array)
