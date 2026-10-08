# SPDX-License-Identifier: LGPL-3.0-or-later
# Derived from GEOS-ESM/GFDL_atmos_cubed_sphere tp_core.F90; see upstream/NOTICE.md.
"""JAX translation of full-tile xppm/yppm with exactly three halo cells.

Array axes retain Fortran's logical (i,j) order. This reconstructs face values,
not the complete conservative transport update. No automatic differentiation
or GPU qualification is claimed. Use checked_compute for external inputs.
"""

from functools import partial

import jax
import jax.numpy as jnp
import numpy as np

ORDERS = tuple(range(1, 14)) + tuple(range(-6, 0))


def sign(a, b):
    return jnp.copysign(jnp.abs(a), b)


def pert(q, bl, br, standard=False):
    """Elementwise original pert_ppm; safe inactive denominators for JAX selects."""
    if standard:
        da = bl - br
        a6 = 3.0 * (bl + br) * da
        active = bl * br < 0.0
        return (
            jnp.where(active, jnp.where(a6 > da**2, -2.0 * br, bl), 0.0),
            jnp.where(active, jnp.where(a6 < -(da**2), -2.0 * bl, br), 0.0),
        )
    a4, da = -3.0 * (br + bl), br - bl
    fmin = q + 0.25 / jnp.where(a4 != 0, a4, 1.0) * da**2 + a4 / 12.0
    fix = (jnp.abs(da) < -a4) & (fmin < 0.0)
    both = (br > 0.0) & (bl > 0.0)
    return (
        jnp.where(
            q <= 0, 0.0, jnp.where(fix, jnp.where(both, 0.0, jnp.where(da <= 0, -2.0 * br, bl)), bl)
        ),
        jnp.where(
            q <= 0, 0.0, jnp.where(fix, jnp.where(both, 0.0, jnp.where(da > 0, -2.0 * bl, br)), br)
        ),
    )


@partial(jax.jit, static_argnames=("axis", "order", "nested", "grid_type"))
def compute(q, c, spacing, *, axis, order, nested=True, grid_type=0, lim_fac=1.5):
    """Unchecked JIT primitive; caller validates shapes, finite values and configuration."""
    if axis == 1:
        q, c, spacing = q.T, c.T, spacing.T
    # Normalized Fortran indices: lower bound -2 maps to Python 0; is=1, ie=n.
    n = q.shape[0] - 6

    def Q(i):
        return q[i + 2]

    def D(i):
        return spacing[i + 2]

    cells = jnp.arange(0, n + 2)
    edges = jnp.arange(0, n + 3)
    cubed = not nested and grid_type < 3
    mord = abs(order)
    if order < 7:
        al = (7.0 / 12.0) * (Q(edges - 1) + Q(edges)) - (1.0 / 12.0) * (Q(edges - 2) + Q(edges + 1))
        if cubed:
            al = al.at[0].set((-2.0 * Q(-2) + 11.0 * Q(-1) + 5.0 * Q(0)) / 14.0)
            al = al.at[1].set(edge_value(Q, D, 1))
            al = al.at[2].set((5.0 * Q(1) + 11.0 * Q(2) - 2.0 * Q(3)) / 14.0)
            al = al.at[n].set((-2.0 * Q(n - 2) + 11.0 * Q(n - 1) + 5.0 * Q(n)) / 14.0)
            al = al.at[n + 1].set(edge_value(Q, D, n + 1))
            al = al.at[n + 2].set((5.0 * Q(n + 1) + 11.0 * Q(n + 2) - 2.0 * Q(n + 3)) / 14.0)
        if order < 0:
            al = jnp.maximum(0.0, al)
        bl, br = al[:-1] - Q(cells), al[1:] - Q(cells)
        b0 = bl + br
        if mord == 2:
            # Preserve the expression grouping in the original linear branch.
            left, right = Q(cells[:-1]), Q(cells[1:])
            out = jnp.where(
                c > 0,
                left + (1 - c) * (al[1:-1] - left - c * (al[:-2] + al[1:-1] - (left + left))),
                right + (1 + c) * (al[1:-1] - right + c * (al[1:-1] + al[2:] - (right + right))),
            )
            return out.T if axis == 1 else out
        if mord == 1:
            smt = jnp.abs(lim_fac * b0) < jnp.abs(bl - br)
        elif mord in (3, 4):
            smt = jnp.abs(b0) < jnp.abs(bl - br)
            smt6 = 3.0 * jnp.abs(b0) < jnp.abs(bl - br)
        elif order in (5, -5):
            smt = bl * br < 0
            if order == -5:
                a4, da = -3 * b0, br - bl
                fix = (jnp.abs(da) < -a4) & (
                    Q(cells) + 0.25 / jnp.where(a4 != 0, a4, 1) * da**2 + a4 / 12 < 0
                )
                oldbl, oldbr = bl, br
                bl = jnp.where(
                    fix, jnp.where(~smt, 0, jnp.where(da <= 0, -2 * oldbr, oldbl)), oldbl
                )
                br = jnp.where(fix, jnp.where(~smt, 0, jnp.where(da > 0, -2 * oldbl, oldbr)), oldbr)
        else:
            smt = 3 * jnp.abs(b0) < jnp.abs(bl - br)
            if cubed:
                smt = smt.at[jnp.array([0, 1, n, n + 1])].set(
                    (bl * br < 0)[jnp.array([0, 1, n, n + 1])]
                )
    else:
        k = jnp.arange(-1, n + 3)
        xt = 0.25 * (Q(k + 1) - Q(k - 1))
        dm = sign(
            jnp.minimum(
                jnp.abs(xt),
                jnp.minimum(
                    jnp.maximum(jnp.maximum(Q(k - 1), Q(k)), Q(k + 1)) - Q(k),
                    Q(k) - jnp.minimum(jnp.minimum(Q(k - 1), Q(k)), Q(k + 1)),
                ),
            ),
            xt,
        )

        def M(i):
            return dm[i + 1]

        al = 0.5 * (Q(edges - 1) + Q(edges)) + (M(edges - 1) - M(edges)) / 3.0
        bl, br = al[:-1] - Q(cells), al[1:] - Q(cells)
        if order in (8, 11):
            xt = (2.0 if order == 8 else 1.5) * M(cells)
            bl, br = (
                -sign(jnp.minimum(jnp.abs(xt), jnp.abs(bl)), xt),
                sign(jnp.minimum(jnp.abs(xt), jnp.abs(br)), xt),
            )
        elif order == 10:

            def dq(i):
                return 2 * (Q(i + 1) - Q(i))

            p2, p1 = dq(cells - 1), -dq(cells)
            l2, l1 = p2 - 0.75 * dq(cells - 2), p1 + 0.75 * dq(cells + 1)
            flat = jnp.abs(M(cells - 1)) + jnp.abs(M(cells)) + jnp.abs(M(cells + 1)) < 1e-25
            fix = jnp.abs(3 * (bl + br)) > jnp.abs(bl - br)
            bl = jnp.where(
                flat,
                0,
                jnp.where(
                    fix,
                    jnp.minimum(
                        jnp.maximum(jnp.maximum(0, p1), l1),
                        jnp.maximum(bl, jnp.minimum(jnp.minimum(0, p1), l1)),
                    ),
                    bl,
                ),
            )
            br = jnp.where(
                flat,
                0,
                jnp.where(
                    fix,
                    jnp.minimum(
                        jnp.maximum(jnp.maximum(0, p2), l2),
                        jnp.maximum(br, jnp.minimum(jnp.minimum(0, p2), l2)),
                    ),
                    br,
                ),
            )
        elif order in (7, 12):
            a4, da = -3 * (bl + br), br - bl
            fix = (jnp.abs(da) < -a4) & (
                Q(cells) + 0.25 / jnp.where(a4 != 0, a4, 1) * da**2 + a4 / 12 < 0
            )
            both = bl * br > 0
            oldbl, oldbr = bl, br
            bl = jnp.where(fix, jnp.where(both, 0, jnp.where(da <= 0, -2 * oldbr, oldbl)), oldbl)
            br = jnp.where(fix, jnp.where(both, 0, jnp.where(da > 0, -2 * oldbl, oldbr)), oldbr)
        elif order in (9, 13):
            bl, br = pert(Q(cells), bl, br)
        if cubed:
            # Original special edges overwrite the three cells at each end.
            edge = jnp.clip(
                edge_value(Q, D, 1),
                jnp.min(Q(jnp.arange(-1, 3)), axis=0),
                jnp.max(Q(jnp.arange(-1, 3)), axis=0),
            )
            xt = (3.0 / 14.0) * Q(1) + (11.0 / 14.0) * Q(2) - (4.0 / 7.0) * M(2)
            bl = bl.at[0].set((4.0 / 7.0) * M(-1) + (11.0 / 14.0) * (Q(-1) - Q(0)))
            br = br.at[0].set(edge - Q(0))
            bl = bl.at[1].set(edge - Q(1))
            br = br.at[1].set(xt - Q(1))
            bl = bl.at[2].set(xt - Q(2))
            br = br.at[2].set(al[3] - Q(2))
            a, b = pert(Q(jnp.arange(0, 3)), bl[:3], br[:3], True)
            bl, br = bl.at[:3].set(a), br.at[:3].set(b)
            xt = (3.0 / 14.0) * Q(n) + (11.0 / 14.0) * Q(n - 1) + (4.0 / 7.0) * M(n - 1)
            edge = jnp.clip(
                edge_value(Q, D, n + 1),
                jnp.min(Q(jnp.arange(n - 1, n + 3)), axis=0),
                jnp.max(Q(jnp.arange(n - 1, n + 3)), axis=0),
            )
            bl = bl.at[n - 1].set(al[n - 1] - Q(n - 1))
            br = br.at[n - 1].set(xt - Q(n - 1))
            bl = bl.at[n].set(xt - Q(n))
            br = br.at[n].set(edge - Q(n))
            bl = bl.at[n + 1].set(edge - Q(n + 1))
            br = br.at[n + 1].set((11.0 / 14.0) * (Q(n + 2) - Q(n + 1)) - (4.0 / 7.0) * M(n + 2))
            a, b = pert(Q(jnp.arange(n - 1, n + 2)), bl[n - 1 :], br[n - 1 :], True)
            bl, br = bl.at[n - 1 :].set(a), br.at[n - 1 :].set(b)
        smt = bl * br < 0
    b0 = bl + br
    base = jnp.where(c > 0, Q(cells[:-1]), Q(cells[1:]))
    correction = jnp.where(
        c > 0, (1 - c) * (br[:-1] - c * b0[:-1]), (1 + c) * (bl[1:] + c * b0[1:])
    )
    if order < 7 and mord == 3:
        use = jnp.where(c > 0, smt[:-1] | smt6[1:], smt6[:-1] | smt[1:])
    elif order < 7 and mord == 4:
        use = (smt[:-1] & smt[1:]) | smt6[:-1] | smt6[1:]
    else:
        use = smt[:-1] | smt[1:] if order < 7 or order == 7 else True
    out = base + jnp.where(use, correction, 0)
    return out.T if axis == 1 else out


def edge_value(q, d, i):
    return 0.5 * (
        ((2 * d(i - 1) + d(i - 2)) * q(i - 1) - d(i - 1) * q(i - 2)) / (d(i - 2) + d(i - 1))
        + ((2 * d(i) + d(i + 1)) * q(i) - d(i) * q(i + 1)) / (d(i) + d(i + 1))
    )


def checked_compute(q, c, spacing, *, axis, order, nested=True, grid_type=0, lim_fac=1.5):
    """Host validation; fixed full-tile layout only. Inputs must be float32/float64."""
    if axis not in (0, 1) or order not in ORDERS or grid_type not in (0, 1, 2, 3):
        raise ValueError("Unsupported axis, order or grid_type")
    if not isinstance(nested, bool) or not np.isfinite(lim_fac):
        raise ValueError("Invalid nested/lim_fac")
    q, c, spacing = map(np.asarray, (q, c, spacing))
    if q.ndim != 2 or q.shape[axis] < 12 or q.shape[1 - axis] < 1:
        raise ValueError("Need at least six interior cells and three halo cells per side")
    expected = list(q.shape)
    expected[axis] -= 5
    if c.shape != tuple(expected) or spacing.shape != q.shape:
        raise ValueError("Invalid Courant/spacing shape for full-tile layout")
    if (
        q.dtype not in (np.dtype("float32"), np.dtype("float64"))
        or c.dtype != q.dtype
        or spacing.dtype != q.dtype
    ):
        raise ValueError("Matching float32/float64 inputs required")
    if q.dtype == np.float64 and not jax.config.x64_enabled:
        raise ValueError("Enable JAX_ENABLE_X64=1; refusing silent precision loss")
    if (
        not all(np.isfinite(x).all() for x in (q, c, spacing))
        or np.any(spacing <= 0)
        or np.any(np.abs(c) > 1)
    ):
        raise ValueError("Finite data, positive spacing, and |Courant| <= 1 required")
    return compute(
        q, c, spacing, axis=axis, order=order, nested=nested, grid_type=grid_type, lim_fac=lim_fac
    )
