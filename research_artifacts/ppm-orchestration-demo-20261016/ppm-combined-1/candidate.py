# Derived from FV3 tp_core_mod (xppm, yppm, and pert_ppm).
# The supplied FV3 source is distributed under the GNU Lesser General
# Public License, version 3 or later.
# SPDX-License-Identifier: LGPL-3.0-or-later

"""JAX translation of the supplied FV3 PPM face reconstruction routines."""

import jax
import jax.numpy as jnp


def _fortran_sign(magnitude, sign_source):
    return jnp.where(sign_source >= 0, jnp.abs(magnitude), -jnp.abs(magnitude))


def _pert_ppm(a0, al, ar, iv):
    """Perturbation-form PPM constraint."""
    if iv == 0:
        a4 = -3.0 * (ar + al)
        da1 = ar - al
        inside = jnp.abs(da1) < -a4
        safe_a4 = jnp.where(inside, a4, 1.0)
        fmin = a0 + 0.25 / safe_a4 * da1**2 + a4 / 12.0
        repair = (a0 > 0) & inside & (fmin < 0)
        flatten = repair & (ar > 0) & (al > 0)
        change_ar = repair & ~flatten & (da1 > 0)
        change_al = repair & ~flatten & ~(da1 > 0)
        new_al = jnp.where(flatten | change_al, jnp.where(change_al, -2.0 * ar, 0.0), al)
        new_ar = jnp.where(flatten | change_ar, jnp.where(change_ar, -2.0 * al, 0.0), ar)
        return jnp.where(a0 <= 0, 0.0, new_al), jnp.where(a0 <= 0, 0.0, new_ar)

    opposite = al * ar < 0
    da1 = al - ar
    da2 = da1**2
    a6da = 3.0 * (al + ar) * da1
    new_ar = jnp.where(a6da < -da2, -2.0 * al, ar)
    new_al = jnp.where(a6da > da2, -2.0 * ar, al)
    return jnp.where(opposite, new_al, 0.0), jnp.where(opposite, new_ar, 0.0)


def _reconstruct(q, c, spacing, order, nested, grid_type, lim_fac):
    """Reconstruct along the leading dimension; columns are independent."""
    n = c.shape[0] - 1
    m = c.shape[1]
    dtype = q.dtype
    cube = (not nested) and grid_type < 3

    # Fortran cell k is q[k + 2]; edge k is al[k + 1].
    # Cell k's left and right perturbations are bl[k] and br[k].
    al = jnp.zeros((n + 4, m), dtype=dtype)
    bl = jnp.zeros((n + 2, m), dtype=dtype)
    br = jnp.zeros((n + 2, m), dtype=dtype)

    def Q(k):
        return q[k + 2]

    def A(k):
        return al[k + 1]

    def set_a(array, k, value):
        return array.at[k + 1].set(value)

    def metric_edge(left, right):
        wl = spacing[left + 2]
        wlm = spacing[left + 1]
        wr = spacing[right + 2]
        wrp = spacing[right + 3]
        extrap_left = ((2.0 * wl + wlm) * Q(left) - wl * Q(left - 1)) / (wlm + wl)
        extrap_right = ((2.0 * wr + wrp) * Q(right) - wr * Q(right + 1)) / (wr + wrp)
        return 0.5 * (extrap_left + extrap_right)

    if order < 7:
        first = 3 if cube else 0
        last = n - 1 if cube else n + 2
        k = jnp.arange(first, last + 1)
        values = (7.0 / 12.0) * (q[k + 1] + q[k + 2]) - (1.0 / 12.0) * (q[k] + q[k + 3])
        al = al.at[k + 1].set(values)

        if cube:
            al = set_a(al, 0, (-2.0 / 14.0) * Q(-2) + (11.0 / 14.0) * Q(-1) + (5.0 / 14.0) * Q(0))
            al = set_a(al, 1, metric_edge(0, 1))
            al = set_a(al, 2, (5.0 / 14.0) * Q(1) + (11.0 / 14.0) * Q(2) - (2.0 / 14.0) * Q(3))
            al = set_a(al, n, (-2.0 / 14.0) * Q(n - 2) + (11.0 / 14.0) * Q(n - 1) + (5.0 / 14.0) * Q(n))
            al = set_a(al, n + 1, metric_edge(n, n + 1))
            al = set_a(al, n + 2, (5.0 / 14.0) * Q(n + 1) + (11.0 / 14.0) * Q(n + 2) - (2.0 / 14.0) * Q(n + 3))

        if order < 0:
            al = al.at[1:n + 4].set(jnp.maximum(0.0, al[1:n + 4]))

        if abs(order) == 2:
            edge = al[2:n + 3]
            left_q = q[2:n + 3]
            right_q = q[3:n + 4]
            positive = left_q + (1.0 - c) * (edge - left_q - c * (al[1:n + 2] + edge - 2.0 * left_q))
            negative = right_q + (1.0 + c) * (edge - right_q + c * (edge + al[3:n + 4] - 2.0 * right_q))
            return jnp.where(c > 0, positive, negative)

        bl = al[1:n + 3] - q[2:n + 4]
        br = al[2:n + 4] - q[2:n + 4]
        b0 = bl + br
        difference = bl - br
        magnitude = jnp.abs(b0)
        slope = jnp.abs(difference)
        mord = abs(order)

        if mord == 1:
            smooth = jnp.abs(lim_fac * b0) < slope
            use = smooth[:n + 1] | smooth[1:n + 2]
        elif mord == 3:
            smooth5 = magnitude < slope
            smooth6 = 3.0 * magnitude < slope
            positive_use = smooth5[:n + 1] | smooth6[1:n + 2]
            negative_use = smooth6[:n + 1] | smooth5[1:n + 2]
            use = jnp.where(c > 0, positive_use, negative_use)
        elif mord == 4:
            smooth5 = magnitude < slope
            smooth6 = 3.0 * magnitude < slope
            use = (smooth5[:n + 1] & smooth5[1:n + 2]) | smooth6[:n + 1] | smooth6[1:n + 2]
        elif order == 5 or order == -5:
            smooth = bl * br < 0
            if order == -5:
                da1 = br - bl
                a4 = -3.0 * b0
                inside = jnp.abs(da1) < -a4
                safe_a4 = jnp.where(inside, a4, 1.0)
                negative_mean = q[2:n + 4] + 0.25 / safe_a4 * da1**2 + a4 / 12.0 < 0
                repair = inside & negative_mean
                flatten = repair & ~smooth
                change_br = repair & smooth & (da1 > 0)
                change_bl = repair & smooth & ~(da1 > 0)
                old_bl, old_br = bl, br
                bl = jnp.where(flatten, 0.0, jnp.where(change_bl, -2.0 * old_br, old_bl))
                br = jnp.where(flatten, 0.0, jnp.where(change_br, -2.0 * old_bl, old_br))
                b0 = bl + br
            use = smooth[:n + 1] | smooth[1:n + 2]
        else:
            smooth = 3.0 * magnitude < slope
            if cube:
                edge_smooth = bl * br < 0
                smooth = smooth.at[0:2].set(edge_smooth[0:2])
                smooth = smooth.at[n:n + 2].set(edge_smooth[n:n + 2])
            use = smooth[:n + 1] | smooth[1:n + 2]

        positive_increment = (1.0 - c) * (br[:n + 1] - c * b0[:n + 1])
        negative_increment = (1.0 + c) * (bl[1:n + 2] + c * b0[1:n + 2])
        base = jnp.where(c > 0, q[2:n + 3], q[3:n + 4])
        increment = jnp.where(c > 0, positive_increment, negative_increment)
        return jnp.where(use, base + increment, base)

    # dm[t] represents the slope of Fortran cell t-1.
    centered = 0.25 * (q[2:n + 6] - q[0:n + 4])
    center_q = q[1:n + 5]
    lower = jnp.minimum(jnp.minimum(q[0:n + 4], center_q), q[2:n + 6])
    upper = jnp.maximum(jnp.maximum(q[0:n + 4], center_q), q[2:n + 6])
    dm = _fortran_sign(jnp.minimum(jnp.minimum(jnp.abs(centered), upper - center_q), center_q - lower), centered)

    first = 3 if cube else 0
    last = n - 2 if cube else n + 1
    edges = jnp.arange(first, last + 2)
    al_values = 0.5 * (q[edges + 1] + q[edges + 2]) + (dm[edges] - dm[edges + 1]) / 3.0
    al = al.at[edges + 1].set(al_values)

    cells = jnp.arange(first, last + 1)
    aleft = al[cells + 1] - q[cells + 2]
    aright = al[cells + 2] - q[cells + 2]

    if order == 8 or order == 11:
        factor = 2.0 if order == 8 else 1.5
        xt = factor * dm[cells + 1]
        aleft = -_fortran_sign(jnp.minimum(jnp.abs(xt), jnp.abs(aleft)), xt)
        aright = _fortran_sign(jnp.minimum(jnp.abs(xt), jnp.abs(aright)), xt)
    elif order == 10:
        # dq[t] represents source dq(t-2) = 2*(q(t-1)-q(t-2)).
        dq = 2.0 * (q[1:n + 6] - q[0:n + 5])
        tiny = (jnp.abs(dm[cells]) + jnp.abs(dm[cells + 1]) + jnp.abs(dm[cells + 2])) < 1.0e-25
        steep = jnp.abs(3.0 * (aleft + aright)) > jnp.abs(aleft - aright)
        adjust = ~tiny & steep
        pmp2 = dq[cells + 1]
        lac2 = pmp2 - 0.75 * dq[cells]
        new_right = jnp.minimum(jnp.maximum(jnp.maximum(0.0, pmp2), lac2), jnp.maximum(aright, jnp.minimum(jnp.minimum(0.0, pmp2), lac2)))
        pmp1 = -dq[cells + 2]
        lac1 = pmp1 + 0.75 * dq[cells + 3]
        new_left = jnp.minimum(jnp.maximum(jnp.maximum(0.0, pmp1), lac1), jnp.maximum(aleft, jnp.minimum(jnp.minimum(0.0, pmp1), lac1)))
        aleft = jnp.where(tiny, 0.0, jnp.where(adjust, new_left, aleft))
        aright = jnp.where(tiny, 0.0, jnp.where(adjust, new_right, aright))
    elif order == 7 or order == 12:
        a4 = -3.0 * (aleft + aright)
        da1 = aright - aleft
        inside = jnp.abs(da1) < -a4
        safe_a4 = jnp.where(inside, a4, 1.0)
        repair = inside & (q[cells + 2] + 0.25 / safe_a4 * da1**2 + a4 / 12.0 < 0)
        flatten = repair & (aleft * aright > 0)
        change_right = repair & ~flatten & (da1 > 0)
        change_left = repair & ~flatten & ~(da1 > 0)
        old_left, old_right = aleft, aright
        aleft = jnp.where(flatten, 0.0, jnp.where(change_left, -2.0 * old_right, old_left))
        aright = jnp.where(flatten, 0.0, jnp.where(change_right, -2.0 * old_left, old_right))

    if order == 9 or order == 13:
        aleft, aright = _pert_ppm(q[cells + 2], aleft, aright, 0)

    bl = bl.at[cells].set(aleft)
    br = br.at[cells].set(aright)

    if cube:
        # Lower cubed-sphere edge, cells 0, 1, 2.
        bl = bl.at[0].set((4.0 / 7.0) * dm[0] + (11.0 / 14.0) * (Q(-1) - Q(0)))
        xt = metric_edge(0, 1)
        xt = jnp.maximum(xt, jnp.minimum(jnp.minimum(Q(-1), Q(0)), jnp.minimum(Q(1), Q(2))))
        xt = jnp.minimum(xt, jnp.maximum(jnp.maximum(Q(-1), Q(0)), jnp.maximum(Q(1), Q(2))))
        br = br.at[0].set(xt - Q(0))
        bl = bl.at[1].set(xt - Q(1))
        xt = (3.0 / 14.0) * Q(1) + (11.0 / 14.0) * Q(2) - (4.0 / 7.0) * dm[3]
        br = br.at[1].set(xt - Q(1))
        bl = bl.at[2].set(xt - Q(2))
        br = br.at[2].set(A(3) - Q(2))
        fixed_left, fixed_right = _pert_ppm(q[2:5], bl[0:3], br[0:3], 1)
        bl = bl.at[0:3].set(fixed_left)
        br = br.at[0:3].set(fixed_right)

        # Upper cubed-sphere edge, cells n-1, n, n+1.
        bl = bl.at[n - 1].set(A(n - 1) - Q(n - 1))
        xt = (3.0 / 14.0) * Q(n) + (11.0 / 14.0) * Q(n - 1) + (4.0 / 7.0) * dm[n]
        br = br.at[n - 1].set(xt - Q(n - 1))
        bl = bl.at[n].set(xt - Q(n))
        xt = metric_edge(n, n + 1)
        xt = jnp.maximum(xt, jnp.minimum(jnp.minimum(Q(n - 1), Q(n)), jnp.minimum(Q(n + 1), Q(n + 2))))
        xt = jnp.minimum(xt, jnp.maximum(jnp.maximum(Q(n - 1), Q(n)), jnp.maximum(Q(n + 1), Q(n + 2))))
        br = br.at[n].set(xt - Q(n))
        bl = bl.at[n + 1].set(xt - Q(n + 1))
        br = br.at[n + 1].set((11.0 / 14.0) * (Q(n + 2) - Q(n + 1)) - (4.0 / 7.0) * dm[n + 3])
        fixed_left, fixed_right = _pert_ppm(q[n + 1:n + 4], bl[n - 1:n + 2], br[n - 1:n + 2], 1)
        bl = bl.at[n - 1:n + 2].set(fixed_left)
        br = br.at[n - 1:n + 2].set(fixed_right)

    left_increment = (1.0 - c) * (br[:n + 1] - c * (bl[:n + 1] + br[:n + 1]))
    right_increment = (1.0 + c) * (bl[1:n + 2] + c * (bl[1:n + 2] + br[1:n + 2]))
    base = jnp.where(c > 0, q[2:n + 3], q[3:n + 4])
    increment = jnp.where(c > 0, left_increment, right_increment)
    if order == 7:
        smooth = bl * br < 0
        use = smooth[:n + 1] | smooth[1:n + 2]
        return jnp.where(use, base + increment, base)
    return base + increment


def checked_compute(q, c, spacing, *, axis, order, nested, grid_type, lim_fac):
    """Return reconstructed face values on a JAX CPU device.

    Along the reconstruction axis, q and spacing represent Fortran cells
    -2 through n+3, and c represents faces 1 through n+1.
    """
    if axis not in (0, 1):
        raise ValueError("axis must be 0 or 1")
    if order not in tuple(range(1, 14)) + tuple(range(-6, 0)):
        raise ValueError("unsupported order")
    if grid_type not in (0, 3):
        raise ValueError("grid_type must be 0 or 3")
    if not isinstance(nested, bool):
        raise TypeError("nested must be bool")

    cpu = jax.devices("cpu")[0]
    q = jax.device_put(jnp.asarray(q), cpu)
    c = jax.device_put(jnp.asarray(c), cpu)
    spacing = jax.device_put(jnp.asarray(spacing), cpu)
    if q.ndim != 2 or c.ndim != 2 or spacing.ndim != 2:
        raise ValueError("q, c, and spacing must be two-dimensional")
    if q.dtype.kind != "f" or c.dtype.kind != "f" or spacing.dtype.kind != "f":
        raise TypeError("q, c, and spacing must have floating dtypes")
    if q.dtype != c.dtype or q.dtype != spacing.dtype:
        raise TypeError("q, c, and spacing must have the same dtype")
    n = c.shape[axis] - 1
    other = 1 - axis
    if n < 6 or q.shape[axis] != n + 6 or spacing.shape != q.shape or q.shape[other] != c.shape[other]:
        raise ValueError("incompatible normalized tile shapes")
    if not bool(jnp.all(jnp.isfinite(q))) or not bool(jnp.all(jnp.isfinite(c))) or not bool(jnp.all(jnp.isfinite(spacing))):
        raise ValueError("inputs must be finite")
    if not bool(jnp.all(jnp.abs(c) <= 1)):
        raise ValueError("Courant magnitudes must not exceed one")
    if not bool(jnp.all(spacing > 0)):
        raise ValueError("spacing must be positive")

    if axis == 1:
        q = jnp.swapaxes(q, 0, 1)
        c = jnp.swapaxes(c, 0, 1)
        spacing = jnp.swapaxes(spacing, 0, 1)
    result = _reconstruct(q, c, spacing, order, nested, grid_type, lim_fac)
    return jnp.swapaxes(result, 0, 1) if axis == 1 else result
