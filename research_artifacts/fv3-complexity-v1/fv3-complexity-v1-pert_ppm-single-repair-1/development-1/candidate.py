# Translated from pert_ppm in FV3 tp_core_mod.
#
# Copyright and license provenance: the supplied FV3 source is distributed
# under the GNU Lesser General Public License, version 3 or later.
# See <http://www.gnu.org/licenses/>.

"""JAX translation of the FV3 PPM perturbation constraints."""

import jax
import jax.numpy as jnp


def checked_compute(a0, al, ar, *, iv):
    """Return updated left and right perturbations as a JAX array (2, n).

    iv=0 applies the positive definite constraint; iv=1 applies the
    standard PPM constraint. Inputs are equal length NumPy vectors.
    """
    a0 = jnp.asarray(a0)
    al = jnp.asarray(al)
    ar = jnp.asarray(ar)
    if a0.ndim != 1 or al.ndim != 1 or ar.ndim != 1 or not (a0.shape == al.shape == ar.shape):
        raise ValueError("a0, al, and ar must be equal length vectors")

    dtype = jnp.result_type(a0, al, ar)
    a0 = a0.astype(dtype)
    al = al.astype(dtype)
    ar = ar.astype(dtype)
    zero = jnp.asarray(0.0, dtype=dtype)
    one = jnp.asarray(1.0, dtype=dtype)
    two = jnp.asarray(2.0, dtype=dtype)
    three = jnp.asarray(3.0, dtype=dtype)
    quarter = jnp.asarray(0.25, dtype=dtype)
    r12 = one / jnp.asarray(12.0, dtype=dtype)

    def positive_definite(_):
        a4 = -three * (ar + al)
        da1 = ar - al
        interior = jnp.abs(da1) < -a4
        # The Fortran division is reached only for interior cells. A benign
        # denominator keeps the array expression defined elsewhere.
        safe_a4 = jnp.where(interior, a4, one)
        fmin = a0 + (quarter / safe_a4) * (da1 * da1) + a4 * r12
        limit = (a0 > zero) & interior & (fmin < zero)
        both_positive = (ar > zero) & (al > zero)
        raise_right = da1 > zero
        new_al = jnp.where(
            a0 <= zero,
            zero,
            jnp.where(limit & both_positive, zero,
                      jnp.where(limit & ~both_positive & ~raise_right,
                                -two * ar, al)),
        )
        new_ar = jnp.where(
            a0 <= zero,
            zero,
            jnp.where(limit & both_positive, zero,
                      jnp.where(limit & ~both_positive & raise_right,
                                -two * al, ar)),
        )
        return jnp.stack((new_al, new_ar), axis=0)

    def standard(_):
        opposite = al * ar < zero
        da1 = al - ar
        da2 = da1 * da1
        a6da = (three * (al + ar)) * da1
        change_right = a6da < -da2
        change_left = (~change_right) & (a6da > da2)
        new_al = jnp.where(opposite,
                           jnp.where(change_left, -two * ar, al), zero)
        new_ar = jnp.where(opposite,
                           jnp.where(change_right, -two * al, ar), zero)
        return jnp.stack((new_al, new_ar), axis=0)

    return jax.lax.cond(jnp.asarray(iv) == 0, positive_definite, standard, operand=None)
