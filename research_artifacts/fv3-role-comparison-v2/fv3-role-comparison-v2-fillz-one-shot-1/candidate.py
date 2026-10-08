# Translated from FV3 fv_fill_mod, fillz (DEV_GFS_PHYS undefined).
# Copyright and license provenance: FV3 dynamical core, GNU Lesser General
# Public License, version 3 or (at your option) any later version.
# https://www.gnu.org/licenses/

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax


def _add(a, b):
    return lax.optimization_barrier(jnp.add(a, b))


def _sub(a, b):
    return lax.optimization_barrier(jnp.subtract(a, b))


def _mul(a, b):
    return lax.optimization_barrier(jnp.multiply(a, b))


def _div(a, b):
    return lax.optimization_barrier(jnp.divide(a, b))


def checked_compute(q, dp):
    """Apply the default FV3 fillz branch to (im, km, nq) tracers."""
    q_host = np.asarray(q)
    dp_host = np.asarray(dp)
    if q_host.ndim != 3:
        raise ValueError("q must have shape (im, km, nq)")
    im, km, nq = q_host.shape
    if im < 1 or km < 2 or nq < 1 or dp_host.shape != (im, km):
        raise ValueError("invalid q or dp shape")
    if q_host.dtype not in (np.dtype("float32"), np.dtype("float64")):
        raise TypeError("q must be float32 or float64")
    if not np.issubdtype(dp_host.dtype, np.floating):
        raise TypeError("dp must be floating point")
    dp_host = dp_host.astype(q_host.dtype, copy=False)
    if not np.all(np.isfinite(dp_host) & (dp_host > 0)):
        raise ValueError("dp must be finite and positive at q precision")

    cpu = jax.devices("cpu")[0]
    with jax.default_device(cpu):
        result = jnp.asarray(q_host)
        thickness = jnp.asarray(dp_host)
        zero = jnp.asarray(0, dtype=result.dtype)
        zfix = jnp.zeros((im, nq), dtype=jnp.bool_)

        # Top layer: transfer its entire negative mass to layer 2.
        top = result[:, 0, :]
        second = result[:, 1, :]
        top_negative = top < zero
        transferred = _div(_mul(top, thickness[:, 0, None]),
                           thickness[:, 1, None])
        result = result.at[:, 1, :].set(
            jnp.where(top_negative, _add(second, transferred), second))
        result = result.at[:, 0, :].set(jnp.where(top_negative, zero, top))

        # Interior layers are processed in ascending order. Each layer sees
        # changes made to it by the preceding layer.
        def interior(k, state):
            field, marked = state
            above = field[:, k - 1, :]
            here = field[:, k, :]
            below = field[:, k + 1, :]
            d_above = thickness[:, k - 1, None]
            d_here = thickness[:, k, None]
            d_below = thickness[:, k + 1, None]

            negative = here < zero
            marked = marked | negative
            from_above = negative & (above > zero)
            borrowed = jnp.minimum(_mul(above, d_above),
                                   _mul(-here, d_here))
            new_above = jnp.where(from_above,
                                  _sub(above, _div(borrowed, d_above)), above)
            after_above = jnp.where(from_above,
                                    _add(here, _div(borrowed, d_here)), here)

            from_below = negative & (after_above < zero) & (below > zero)
            borrowed = jnp.minimum(_mul(below, d_below),
                                   _mul(-after_above, d_here))
            new_below = jnp.where(from_below,
                                  _sub(below, _div(borrowed, d_below)), below)
            new_here = jnp.where(from_below,
                                 _add(after_above, _div(borrowed, d_here)),
                                 after_above)

            field = field.at[:, k - 1, :].set(new_above)
            field = field.at[:, k, :].set(new_here)
            field = field.at[:, k + 1, :].set(new_below)
            return field, marked

        result, zfix = lax.fori_loop(1, km - 1, interior, (result, zfix))

        # Bottom layer borrows only from the layer immediately above it.
        above = result[:, km - 2, :]
        bottom = result[:, km - 1, :]
        d_above = thickness[:, km - 2, None]
        d_bottom = thickness[:, km - 1, None]
        borrow_bottom = (bottom < zero) & (above > zero)
        zfix = zfix | borrow_bottom
        borrowed = jnp.minimum(_mul(-bottom, d_bottom),
                               _mul(above, d_above))
        result = result.at[:, km - 2, :].set(
            jnp.where(borrow_bottom,
                      _sub(above, _div(borrowed, d_above)), above))
        result = result.at[:, km - 1, :].set(
            jnp.where(borrow_bottom,
                      _add(bottom, _div(borrowed, d_bottom)), bottom))

        # The original final check sums layers 2..km in order. Keep those
        # masses fixed while applying its nonlocal rescaling.
        dm = _mul(result[:, 1:, :], thickness[:, 1:, None])
        initial_sum = jnp.zeros((im, nq), dtype=result.dtype)

        def sum_mass(k, acc):
            return _add(acc, dm[:, k, :])

        def sum_positive_mass(k, acc):
            return _add(acc, jnp.maximum(zero, dm[:, k, :]))

        sum0 = lax.fori_loop(0, km - 1, sum_mass, initial_sum)
        sum1 = lax.fori_loop(0, km - 1, sum_positive_mass, initial_sum)
        apply_fix = zfix & (sum0 > zero)
        fac = jnp.where(apply_fix, _div(sum0, sum1), zero)

        def rescale(k, field):
            original = field[:, k + 1, :]
            scaled = jnp.maximum(
                zero,
                _div(_mul(fac, dm[:, k, :]), thickness[:, k + 1, None]),
            )
            return field.at[:, k + 1, :].set(
                jnp.where(apply_fix, scaled, original))

        result = lax.fori_loop(0, km - 1, rescale, result)
        return result