# Translated from fv_fill_mod in the FV3 dynamical core.
# The FV3 dynamical core is free software under the GNU Lesser General
# Public License, version 3 or (at your option) any later version.
# It is distributed without any warranty. See the GNU Lesser General
# Public License for details.

import jax.numpy as jnp


def checked_compute(q, dp):
    """Apply fillz with DEV_GFS_PHYS undefined.

    q has shape (im, km, nq) and dp has shape (im, km). Inputs are NumPy
    arrays. Arithmetic uses q's float32 or float64 dtype; dp is converted
    to that dtype, corresponding to the source's single real kind.
    The result is a JAX array with q's shape and dtype.
    """
    q = jnp.asarray(q)
    dp = jnp.asarray(dp, dtype=q.dtype)
    im, km, nq = q.shape
    zero = jnp.asarray(0.0, dtype=q.dtype)
    zfix = jnp.zeros((im, nq), dtype=bool)

    # Top layer: transfer a negative value into level 2.
    top = q[:, 0, :]
    second = q[:, 1, :]
    negative = top < zero
    transferred = second + top * dp[:, 0, None] / dp[:, 1, None]
    q = q.at[:, 1, :].set(jnp.where(negative, transferred, second))
    q = q.at[:, 0, :].set(jnp.where(negative, zero, top))

    # Interior levels are processed in order. The lower-neighbor test uses
    # the current value after any borrowing from above.
    for k in range(1, km - 1):
        above = q[:, k - 1, :]
        current = q[:, k, :]
        below = q[:, k + 1, :]
        dp_above = dp[:, k - 1, None]
        dp_current = dp[:, k, None]
        dp_below = dp[:, k + 1, None]

        negative = current < zero
        zfix = zfix | negative

        borrow_above = negative & (above > zero)
        dq = jnp.minimum(above * dp_above, (-current) * dp_current)
        new_above = jnp.where(borrow_above, above - dq / dp_above, above)
        current = jnp.where(borrow_above, current + dq / dp_current, current)

        borrow_below = negative & (current < zero) & (below > zero)
        dq = jnp.minimum(below * dp_below, (-current) * dp_current)
        new_below = jnp.where(borrow_below, below - dq / dp_below, below)
        current = jnp.where(borrow_below, current + dq / dp_current, current)

        q = q.at[:, k - 1, :].set(new_above)
        q = q.at[:, k, :].set(current)
        q = q.at[:, k + 1, :].set(new_below)

    # Bottom layer borrows only from the level above.
    above = q[:, km - 2, :]
    bottom = q[:, km - 1, :]
    dp_above = dp[:, km - 2, None]
    dp_bottom = dp[:, km - 1, None]
    borrow_above = (bottom < zero) & (above > zero)
    zfix = zfix | borrow_above
    qup = above * dp_above
    qly = (-bottom) * dp_bottom
    dup = jnp.minimum(qly, qup)
    q = q.at[:, km - 2, :].set(
        jnp.where(borrow_above, above - dup / dp_above, above)
    )
    q = q.at[:, km - 1, :].set(
        jnp.where(borrow_above, bottom + dup / dp_bottom, bottom)
    )

    # The source's final check includes levels 2..km, excluding level 1.
    # Accumulate in vertical order and retain the original masses for every
    # corrected level. A nonpositive sum leaves those levels unchanged.
    dm = q[:, 1:, :] * dp[:, 1:, None]
    sum0 = jnp.zeros((im, nq), dtype=q.dtype)
    for k in range(km - 1):
        sum0 = sum0 + dm[:, k, :]

    sum1 = jnp.zeros((im, nq), dtype=q.dtype)
    for k in range(km - 1):
        sum1 = sum1 + jnp.maximum(zero, dm[:, k, :])

    positive_total = sum0 > zero
    fac = sum0 / jnp.where(positive_total, sum1, jnp.ones_like(sum1))
    apply_fix = zfix & positive_total
    for k in range(1, km):
        corrected = jnp.maximum(zero, fac * dm[:, k - 1, :] / dp[:, k, None])
        original = q[:, k, :]
        q = q.at[:, k, :].set(jnp.where(apply_fix, corrected, original))

    return q
