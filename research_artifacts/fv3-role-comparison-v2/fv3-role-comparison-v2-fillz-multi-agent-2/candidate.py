# Derived from FV3 dynamical core, fv_fill_mod / fillz.
# Copyright and license provenance: the supplied Fortran source is distributed
# under the GNU Lesser General Public License, version 3 or (at your option)
# any later version. See http://www.gnu.org/licenses/.

import jax
import jax.numpy as jnp
from jax import lax


_CPU = jax.devices("cpu")[0]


def _fill_one(q, dp):
    """Apply the non-DEV_GFS_PHYS fillz branch to one vertical column."""
    km = q.shape[0]
    zero = jnp.asarray(0.0, dtype=q.dtype)

    def fix_top(q):
        transferred = q[1] + (q[0] * dp[0]) / dp[1]
        return q.at[1].set(transferred).at[0].set(zero)

    q = lax.cond(q[0] < zero, fix_top, lambda x: x, q)

    def interior_step(k, state):
        q, zfix = state
        negative = q[k] < zero

        def fix_interior(q):
            def borrow_above(q):
                dq = jnp.minimum(q[k - 1] * dp[k - 1], (-q[k]) * dp[k])
                above = q[k - 1] - dq / dp[k - 1]
                current = q[k] + dq / dp[k]
                return q.at[k - 1].set(above).at[k].set(current)

            q = lax.cond(q[k - 1] > zero, borrow_above, lambda x: x, q)

            def borrow_below(q):
                dq = jnp.minimum(q[k + 1] * dp[k + 1], (-q[k]) * dp[k])
                below = q[k + 1] - dq / dp[k + 1]
                current = q[k] + dq / dp[k]
                return q.at[k + 1].set(below).at[k].set(current)

            condition = (q[k] < zero) & (q[k + 1] > zero)
            return lax.cond(condition, borrow_below, lambda x: x, q)

        q = lax.cond(negative, fix_interior, lambda x: x, q)
        return q, zfix | negative

    q, zfix = lax.fori_loop(1, km - 1, interior_step, (q, jnp.bool_(False)))

    bottom_condition = (q[km - 1] < zero) & (q[km - 2] > zero)

    def fix_bottom(q):
        qup = q[km - 2] * dp[km - 2]
        qly = (-q[km - 1]) * dp[km - 1]
        dup = jnp.minimum(qly, qup)
        above = q[km - 2] - dup / dp[km - 2]
        bottom = q[km - 1] + dup / dp[km - 1]
        return q.at[km - 2].set(above).at[km - 1].set(bottom)

    q = lax.cond(bottom_condition, fix_bottom, lambda x: x, q)
    zfix = zfix | bottom_condition

    def final_check(q):
        # Store dm before redistribution, as in the Fortran routine. Both sums
        # accumulate from level 2 through the bottom level in source order.
        def mass_step(k, state):
            dm, total = state
            mass = q[k] * dp[k]
            return dm.at[k].set(mass), total + mass

        dm, sum0 = lax.fori_loop(
            1, km, mass_step, (jnp.zeros_like(q), zero)
        )

        def redistribute(q):
            def positive_mass_step(k, total):
                return total + jnp.maximum(zero, dm[k])

            sum1 = lax.fori_loop(1, km, positive_mass_step, zero)
            fac = sum0 / sum1

            def level_step(k, q):
                value = jnp.maximum(zero, (fac * dm[k]) / dp[k])
                return q.at[k].set(value)

            return lax.fori_loop(1, km, level_step, q)

        return lax.cond(sum0 > zero, redistribute, lambda x: x, q)

    return lax.cond(zfix, final_check, lambda x: x, q)


def _fillz(q, dp):
    im, _, nq = q.shape

    def tracer_step(ic, q):
        def column_step(i, q):
            filled = _fill_one(q[i, :, ic], dp[i, :])
            return q.at[i, :, ic].set(filled)

        return lax.fori_loop(0, im, column_step, q)

    return lax.fori_loop(0, nq, tracer_step, q)


_fillz_cpu = jax.jit(_fillz, device=_CPU)


def checked_compute(q, dp):
    """Return the non-DEV_GFS_PHYS fillz result as a JAX CPU array."""
    q = jax.device_put(q, _CPU)
    dp = jax.device_put(dp, _CPU)
    if q.ndim != 3 or dp.ndim != 2 or dp.shape != q.shape[:2]:
        raise ValueError("expected q (im, km, nq) and dp (im, km)")
    if min(q.shape) < 1 or q.shape[1] < 2:
        raise ValueError("expected im, nq >= 1 and km >= 2")
    if q.dtype not in (jnp.float32, jnp.float64) or dp.dtype != q.dtype:
        raise TypeError("q and dp must have the same float32 or float64 dtype")
    return _fillz_cpu(q, dp)
