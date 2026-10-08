"""JAX translation of FV3 tp_core_mod:pert_ppm.

The source is part of the FV3 dynamical core and is licensed under the GNU
Lesser General Public License, version 3 or (at your option) any later version.
"""

import jax.numpy as jnp


def checked_compute(a0, al, ar, *, iv):
    """Return updated perturbations as a JAX array with rows (al, ar)."""
    a0 = jnp.asarray(a0)
    al = jnp.asarray(al)
    ar = jnp.asarray(ar)

    if a0.ndim != 1 or al.ndim != 1 or ar.ndim != 1:
        raise ValueError("a0, al, and ar must be vectors")
    if a0.shape != al.shape or a0.shape != ar.shape:
        raise ValueError("a0, al, and ar must have equal lengths")
    if a0.dtype != al.dtype or a0.dtype != ar.dtype:
        raise TypeError("a0, al, and ar must have the same dtype")
    if a0.dtype not in (jnp.float32, jnp.float64):
        raise TypeError("inputs must have float32 or float64 dtype")
    if iv not in (0, 1):
        raise ValueError("iv must be 0 or 1")

    dtype = a0.dtype
    zero = jnp.asarray(0.0, dtype=dtype)
    two = jnp.asarray(2.0, dtype=dtype)
    three = jnp.asarray(3.0, dtype=dtype)

    if iv == 0:
        quarter = jnp.asarray(0.25, dtype=dtype)
        r12 = jnp.asarray(1.0 / 12.0, dtype=dtype)

        a4 = -jnp.multiply(three, jnp.add(ar, al))
        da1 = jnp.subtract(ar, al)
        interior = jnp.less(jnp.abs(da1), -a4)
        active = jnp.logical_and(jnp.greater(a0, zero), interior)

        # The divisor is used only where the Fortran branch evaluates fmin.
        safe_a4 = jnp.where(active, a4, jnp.ones_like(a4))
        da1_squared = jnp.multiply(da1, da1)
        fmin = jnp.add(
            jnp.add(a0, jnp.multiply(jnp.divide(quarter, safe_a4), da1_squared)),
            jnp.multiply(a4, r12),
        )
        adjust = jnp.logical_and(active, jnp.less(fmin, zero))
        flatten = jnp.logical_and(
            adjust, jnp.logical_and(jnp.greater(ar, zero), jnp.greater(al, zero))
        )
        rising = jnp.logical_and(
            jnp.logical_and(adjust, jnp.logical_not(flatten)),
            jnp.greater(da1, zero),
        )
        falling = jnp.logical_and(
            jnp.logical_and(adjust, jnp.logical_not(flatten)),
            jnp.logical_not(jnp.greater(da1, zero)),
        )

        updated_al = jnp.where(
            jnp.logical_or(jnp.less_equal(a0, zero), flatten),
            zero,
            jnp.where(falling, -jnp.multiply(two, ar), al),
        )
        updated_ar = jnp.where(
            jnp.logical_or(jnp.less_equal(a0, zero), flatten),
            zero,
            jnp.where(rising, -jnp.multiply(two, al), ar),
        )
    else:
        opposite = jnp.less(jnp.multiply(al, ar), zero)
        da1 = jnp.subtract(al, ar)
        da2 = jnp.multiply(da1, da1)
        a6da = jnp.multiply(
            jnp.multiply(three, jnp.add(al, ar)), da1
        )
        change_ar = jnp.logical_and(opposite, jnp.less(a6da, -da2))
        change_al = jnp.logical_and(
            jnp.logical_and(opposite, jnp.logical_not(change_ar)),
            jnp.greater(a6da, da2),
        )
        updated_al = jnp.where(
            opposite, jnp.where(change_al, -jnp.multiply(two, ar), al), zero
        )
        updated_ar = jnp.where(
            opposite, jnp.where(change_ar, -jnp.multiply(two, al), ar), zero
        )

    return jnp.stack((updated_al, updated_ar), axis=0)
