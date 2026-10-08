# This translation derives from fv_fill_mod in the FV3 dynamical core.
# The original source is distributed under the GNU Lesser General Public
# License, version 3 or (at your option) any later version.
# See <http://www.gnu.org/licenses/>.
"""JAX translation of fillz with DEV_GFS_PHYS undefined."""

import jax
import jax.numpy as jnp


def checked_compute(q, dp):
    """Apply the fillz operation and return a JAX CPU array."""
    cpu = jax.devices("cpu")[0]
    q = jax.device_put(q, cpu)
    dp = jax.device_put(dp, cpu)

    if q.ndim != 3:
        raise ValueError("q must have shape (im, km, nq)")
    im, km, nq = q.shape
    if im < 1 or km < 2 or nq < 1 or dp.shape != (im, km):
        raise ValueError("invalid q or dp shape")
    if str(q.dtype) not in ("float32", "float64") or dp.dtype != q.dtype:
        raise TypeError("q and dp must have the same float32 or float64 dtype")

    zero = jax.device_put(jnp.asarray(0.0, dtype=q.dtype), cpu)
    one = jax.device_put(jnp.asarray(1.0, dtype=q.dtype), cpu)
    if not bool(jnp.all(jnp.isfinite(dp) & (dp > zero))):
        raise ValueError("dp must be finite and positive")

    for ic in range(nq):
        top = q[:, 0, ic]
        second = q[:, 1, ic]
        negative = top < zero
        transfer = (top * dp[:, 0]) / dp[:, 1]
        q = q.at[:, 1, ic].set(jnp.where(negative, second + transfer, second))
        q = q.at[:, 0, ic].set(jnp.where(negative, zero, top))

        zfix = jnp.zeros((im,), dtype=jnp.bool_)

        for k in range(1, km - 1):
            current = q[:, k, ic]
            above = q[:, k - 1, ic]
            below = q[:, k + 1, ic]
            negative = current < zero
            zfix = zfix | negative

            borrow_above = negative & (above > zero)
            dq = jnp.minimum(above * dp[:, k - 1], (-current) * dp[:, k])
            new_above = above - dq / dp[:, k - 1]
            new_current = current + dq / dp[:, k]
            q = q.at[:, k - 1, ic].set(jnp.where(borrow_above, new_above, above))
            current = jnp.where(borrow_above, new_current, current)
            q = q.at[:, k, ic].set(current)

            borrow_below = negative & (current < zero) & (below > zero)
            dq = jnp.minimum(below * dp[:, k + 1], (-current) * dp[:, k])
            new_below = below - dq / dp[:, k + 1]
            new_current = current + dq / dp[:, k]
            q = q.at[:, k + 1, ic].set(jnp.where(borrow_below, new_below, below))
            q = q.at[:, k, ic].set(jnp.where(borrow_below, new_current, current))

        k = km - 1
        bottom = q[:, k, ic]
        above = q[:, k - 1, ic]
        borrow = (bottom < zero) & (above > zero)
        zfix = zfix | borrow
        qup = above * dp[:, k - 1]
        qly = (-bottom) * dp[:, k]
        dup = jnp.minimum(qly, qup)
        q = q.at[:, k - 1, ic].set(
            jnp.where(borrow, above - dup / dp[:, k - 1], above)
        )
        q = q.at[:, k, ic].set(
            jnp.where(borrow, bottom + dup / dp[:, k], bottom)
        )

        dm = [q[:, k, ic] * dp[:, k] for k in range(1, km)]
        sum0 = jnp.zeros((im,), dtype=q.dtype)
        for mass in dm:
            sum0 = sum0 + mass

        sum1 = jnp.zeros((im,), dtype=q.dtype)
        for mass in dm:
            sum1 = sum1 + jnp.maximum(zero, mass)

        fix = zfix & (sum0 > zero)
        fac = sum0 / jnp.where(fix, sum1, one)
        for k, mass in enumerate(dm, start=1):
            replacement = jnp.maximum(zero, (fac * mass) / dp[:, k])
            old = q[:, k, ic]
            q = q.at[:, k, ic].set(jnp.where(fix, replacement, old))

    return q
