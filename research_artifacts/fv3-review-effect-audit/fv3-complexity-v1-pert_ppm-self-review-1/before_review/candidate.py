"""JAX translation of pert_ppm from the FV3 dynamical core.

The original FV3 source is distributed under the GNU Lesser General Public
License, version 3 or (at your option) any later version.
"""

import jax.numpy as jnp


def checked_compute(a0, al, ar, *, iv):
    """Return updated left and right PPM perturbations as a (2, n) JAX array."""
    if iv not in (0, 1):
        raise ValueError("iv must be 0 or 1")

    dtype = jnp.result_type(a0, al, ar)
    a0 = jnp.asarray(a0, dtype=dtype)
    al = jnp.asarray(al, dtype=dtype)
    ar = jnp.asarray(ar, dtype=dtype)

    zero = jnp.asarray(0.0, dtype=dtype)
    one = jnp.asarray(1.0, dtype=dtype)
    two = jnp.asarray(2.0, dtype=dtype)
    three = jnp.asarray(3.0, dtype=dtype)

    if iv == 0:
        quarter = jnp.asarray(0.25, dtype=dtype)
        r12 = jnp.asarray(1.0 / 12.0, dtype=dtype)

        a4 = -three * (ar + al)
        da1 = ar - al
        curved = jnp.abs(da1) < -a4
        divisor = jnp.where(curved, a4, one)
        fmin = a0 + (quarter / divisor) * (da1 ** 2) + a4 * r12
        repair = (a0 > zero) & curved & (fmin < zero)
        flatten = repair & (ar > zero) & (al > zero)
        repair_right = repair & ~flatten & (da1 > zero)
        repair_left = repair & ~flatten & ~(da1 > zero)
        clear = (a0 <= zero) | flatten

        updated_al = jnp.where(clear, zero,
                               jnp.where(repair_left, -two * ar, al))
        updated_ar = jnp.where(clear, zero,
                               jnp.where(repair_right, -two * al, ar))
    else:
        opposite = al * ar < zero
        da1 = al - ar
        da2 = da1 ** 2
        a6da = (three * (al + ar)) * da1
        repair_right = opposite & (a6da < -da2)
        repair_left = opposite & ~repair_right & (a6da > da2)

        updated_al = jnp.where(opposite,
                               jnp.where(repair_left, -two * ar, al), zero)
        updated_ar = jnp.where(opposite,
                               jnp.where(repair_right, -two * al, ar), zero)

    return jnp.stack((updated_al, updated_ar), axis=0)
