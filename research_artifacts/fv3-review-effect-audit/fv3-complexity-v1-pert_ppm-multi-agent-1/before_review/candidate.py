"""JAX translation of pert_ppm from the FV3 dynamical core tp_core_mod.

The source is distributed under the GNU Lesser General Public License,
version 3 or later. See https://www.gnu.org/licenses/.
"""

import jax
import jax.numpy as jnp


def checked_compute(a0, al, ar, *, iv):
    """Return updated left and right PPM perturbations as a (2, n) CPU array."""
    if iv not in (0, 1):
        raise ValueError("iv must be 0 or 1")

    cpu = jax.devices("cpu")[0]
    a0 = jax.device_put(a0, cpu)
    al = jax.device_put(al, cpu)
    ar = jax.device_put(ar, cpu)
    if a0.ndim != 1 or al.ndim != 1 or ar.ndim != 1:
        raise ValueError("inputs must be vectors")
    if a0.shape != al.shape or al.shape != ar.shape:
        raise ValueError("inputs must have equal lengths")
    if a0.dtype != al.dtype or al.dtype != ar.dtype:
        raise ValueError("inputs must have the same dtype")
    if al.dtype not in (jnp.dtype("float32"), jnp.dtype("float64")):
        raise TypeError("inputs must be float32 or float64")

    dtype = al.dtype
    zero = jnp.asarray(0.0, dtype=dtype)
    two = jnp.asarray(2.0, dtype=dtype)
    three = jnp.asarray(3.0, dtype=dtype)

    if iv == 0:
        quarter = jnp.asarray(0.25, dtype=dtype)
        r12 = jnp.asarray(1.0, dtype=dtype) / jnp.asarray(12.0, dtype=dtype)
        a4 = -three * (ar + al)
        da1 = ar - al
        inside = jnp.abs(da1) < -a4
        safe_a4 = jnp.where(inside, a4, jnp.asarray(1.0, dtype=dtype))
        fmin = a0 + (quarter / safe_a4) * (da1 ** 2) + a4 * r12
        adjust = (a0 > zero) & inside & (fmin < zero)
        flatten = adjust & (ar > zero) & (al > zero)
        adjust_right = adjust & ~flatten & (da1 > zero)
        adjust_left = adjust & ~flatten & ~(da1 > zero)
        out_al = jnp.where(a0 <= zero, zero,
                           jnp.where(flatten | adjust_left,
                                     jnp.where(flatten, zero, -two * ar), al))
        out_ar = jnp.where(a0 <= zero, zero,
                           jnp.where(flatten | adjust_right,
                                     jnp.where(flatten, zero, -two * al), ar))
    else:
        opposite = al * ar < zero
        da1 = al - ar
        da2 = da1 ** 2
        a6da = (three * (al + ar)) * da1
        adjust_right = opposite & (a6da < -da2)
        adjust_left = opposite & ~adjust_right & (a6da > da2)
        out_al = jnp.where(opposite, jnp.where(adjust_left, -two * ar, al), zero)
        out_ar = jnp.where(opposite, jnp.where(adjust_right, -two * al, ar), zero)

    return jnp.stack((out_al, out_ar), axis=0)
