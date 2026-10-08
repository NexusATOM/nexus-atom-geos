# ***********************************************************************
#                    GNU Lesser General Public License
#
# This file is part of the FV3 dynamical core.
#
# The FV3 dynamical core is free software: you can redistribute it
# and/or modify it under the terms of the
# GNU Lesser General Public License as published by the
# Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#
# The FV3 dynamical core is distributed in the hope that it will be
# useful, but WITHOUT ANY WARRANTY; without even the implied warranty
# of MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.
# See the GNU General Public License for more details.
#
# You should have received a copy of the GNU Lesser General Public
# License along with the FV3 dynamical core.
# If not, see <http://www.gnu.org/licenses/>.
# ***********************************************************************
"""JAX translation of the supplied FV3 xppm and yppm kernels."""

import jax.numpy as jnp


def _standard_ppm(bl, br):
    opposite = bl * br < 0
    delta = bl - br
    curve = 3 * (bl + br) * delta
    square = delta * delta
    new_br = jnp.where(curve < -square, -2 * bl, br)
    new_bl = jnp.where(curve > square, -2 * br, bl)
    return jnp.where(opposite, new_bl, 0), jnp.where(opposite, new_br, 0)


def _floor_test(q, bl, br):
    a4 = -3 * (bl + br)
    da1 = br - bl
    inside = jnp.abs(da1) < -a4
    safe_a4 = jnp.where(inside, a4, 1)
    fmin = q + (0.25 / safe_a4) * (da1 ** 2) + a4 * (1 / 12)
    return inside & (fmin < 0), da1


def _positive_ppm(q, bl, br):
    fix, da1 = _floor_test(q, bl, br)
    both = (br > 0) & (bl > 0)
    new_br = jnp.where(both, 0, jnp.where(da1 > 0, -2 * bl, br))
    new_bl = jnp.where(both, 0, jnp.where(da1 > 0, bl, -2 * br))
    return (jnp.where(q <= 0, 0, jnp.where(fix, new_bl, bl)),
            jnp.where(q <= 0, 0, jnp.where(fix, new_br, br)))


def _floor_without_zero(q, bl, br):
    fix, da1 = _floor_test(q, bl, br)
    both = bl * br > 0
    new_br = jnp.where(both, 0, jnp.where(da1 > 0, -2 * bl, br))
    new_bl = jnp.where(both, 0, jnp.where(da1 > 0, bl, -2 * br))
    return jnp.where(fix, new_bl, bl), jnp.where(fix, new_br, br)


def checked_compute(q, c, spacing, *, axis, order, nested, grid_type, lim_fac):
    """Return FV3 PPM face states for a complete normalized x or y tile.

    The reconstruction direction contains n+6 q and spacing points with
    Fortran indices -2 through n+3. Courant numbers have indices 1 through
    n+1. The other dimension contains independent reconstruction lines.
    """
    if axis not in (0, 1):
        raise ValueError('axis must be 0 or 1')
    if order not in tuple(range(1, 14)) + tuple(range(-6, 0)):
        raise ValueError('unsupported order')
    if grid_type not in (0, 3):
        raise ValueError('grid_type must be 0 or 3')
    q = jnp.asarray(q)
    c = jnp.asarray(c)
    spacing = jnp.asarray(spacing)
    if q.ndim != 2 or c.ndim != 2 or spacing.ndim != 2:
        raise ValueError('q, c, and spacing must be two-dimensional')
    q = jnp.moveaxis(q, axis, 0)
    c = jnp.moveaxis(c, axis, 0)
    spacing = jnp.moveaxis(spacing, axis, 0)
    n = c.shape[0] - 1
    if n < 6 or q.shape != spacing.shape or q.shape != (n + 6, c.shape[1]):
        raise ValueError('incompatible tile shapes')
    edge = (not nested) and grid_type < 3
    idx = jnp.arange(-2, n + 4)

    def take(a, i):
        return jnp.take(a, i + 2, axis=0, mode='clip')

    def put(a, i, value):
        return a.at[i + 2].set(value)

    def edge_mean(left):
        if left:
            first = ((2 * take(spacing, 0) + take(spacing, -1)) * take(q, 0)
                     - take(spacing, 0) * take(q, -1)) / (take(spacing, -1) + take(spacing, 0))
            second = ((2 * take(spacing, 1) + take(spacing, 2)) * take(q, 1)
                      - take(spacing, 1) * take(q, 2)) / (take(spacing, 1) + take(spacing, 2))
        else:
            first = ((2 * take(spacing, n) + take(spacing, n - 1)) * take(q, n)
                     - take(spacing, n) * take(q, n - 1)) / (take(spacing, n - 1) + take(spacing, n))
            second = ((2 * take(spacing, n + 1) + take(spacing, n + 2)) * take(q, n + 1)
                      - take(spacing, n + 1) * take(q, n + 2)) / (take(spacing, n + 1) + take(spacing, n + 2))
        return 0.5 * (first + second)

    if order < 7:
        al = ((7 / 12) * (take(q, idx - 1) + take(q, idx))
              - (1 / 12) * (take(q, idx - 2) + take(q, idx + 1)))
        if edge:
            al = put(al, 0, (-2 / 14) * take(q, -2) + (11 / 14) * take(q, -1) + (5 / 14) * take(q, 0))
            al = put(al, 1, edge_mean(True))
            al = put(al, 2, (5 / 14) * take(q, 1) + (11 / 14) * take(q, 2) - (2 / 14) * take(q, 3))
            al = put(al, n, (-2 / 14) * take(q, n - 2) + (11 / 14) * take(q, n - 1) + (5 / 14) * take(q, n))
            al = put(al, n + 1, edge_mean(False))
            al = put(al, n + 2, (5 / 14) * take(q, n + 1) + (11 / 14) * take(q, n + 2) - (2 / 14) * take(q, n + 3))
        if order < 0:
            al = jnp.maximum(al, 0)
        bl = al - q
        br = take(al, idx + 1) - q
        b0 = bl + br
        if abs(order) == 1:
            mask = jnp.abs(lim_fac * b0) < jnp.abs(bl - br)
        elif abs(order) == 2:
            pass
        elif abs(order) in (3, 4):
            mask5 = jnp.abs(b0) < jnp.abs(bl - br)
            mask6 = 3 * jnp.abs(b0) < jnp.abs(bl - br)
        elif order in (5, -5):
            mask = bl * br < 0
            if order == -5:
                bl, br = _floor_without_zero(q, bl, br)
                b0 = bl + br
        else:
            mask = 3 * jnp.abs(b0) < jnp.abs(bl - br)
            if edge:
                for k in (0, 1, n, n + 1):
                    mask = put(mask, k, take(bl, k) * take(br, k) < 0)
    else:
        slope = 0.25 * (take(q, idx + 1) - take(q, idx - 1))
        lo = jnp.minimum(jnp.minimum(take(q, idx - 1), q), take(q, idx + 1))
        hi = jnp.maximum(jnp.maximum(take(q, idx - 1), q), take(q, idx + 1))
        dm = jnp.copysign(jnp.minimum(jnp.minimum(jnp.abs(slope), hi - q), q - lo), slope)
        al = 0.5 * (take(q, idx - 1) + q) + (take(dm, idx - 1) - dm) / 3
        bl = al - q
        br = take(al, idx + 1) - q
        if order in (8, 11):
            bound = (2 if order == 8 else 1.5) * dm
            bl = -jnp.copysign(jnp.minimum(jnp.abs(bound), jnp.abs(bl)), bound)
            br = jnp.copysign(jnp.minimum(jnp.abs(bound), jnp.abs(br)), bound)
        elif order == 10:
            dq = 2 * (take(q, idx + 1) - q)
            p2 = take(dq, idx - 1)
            l2 = p2 - 0.75 * take(dq, idx - 2)
            p1 = -dq
            l1 = p1 + 0.75 * take(dq, idx + 1)
            new_br = jnp.minimum(jnp.maximum(jnp.maximum(0, p2), l2), jnp.maximum(br, jnp.minimum(jnp.minimum(0, p2), l2)))
            new_bl = jnp.minimum(jnp.maximum(jnp.maximum(0, p1), l1), jnp.maximum(bl, jnp.minimum(jnp.minimum(0, p1), l1)))
            flat = (jnp.abs(take(dm, idx - 1)) + jnp.abs(dm) + jnp.abs(take(dm, idx + 1))) < 1e-25
            curve = jnp.abs(3 * (bl + br)) > jnp.abs(bl - br)
            bl = jnp.where(flat, 0, jnp.where(curve, new_bl, bl))
            br = jnp.where(flat, 0, jnp.where(curve, new_br, br))
        elif order in (7, 12):
            bl, br = _floor_without_zero(q, bl, br)
        elif order in (9, 13):
            new_bl, new_br = _positive_ppm(q, bl, br)
            interior = (idx >= (3 if edge else 0)) & (idx <= (n - 2 if edge else n + 1))
            bl = jnp.where(interior[:, None], new_bl, bl)
            br = jnp.where(interior[:, None], new_br, br)
        if edge:
            bl = put(bl, 0, (4 / 7) * take(dm, -1) + (11 / 14) * (take(q, -1) - take(q, 0)))
            x = edge_mean(True)
            low = jnp.minimum(jnp.minimum(take(q, -1), take(q, 0)), jnp.minimum(take(q, 1), take(q, 2)))
            high = jnp.maximum(jnp.maximum(take(q, -1), take(q, 0)), jnp.maximum(take(q, 1), take(q, 2)))
            x = jnp.clip(x, low, high)
            br = put(br, 0, x - take(q, 0))
            bl = put(bl, 1, x - take(q, 1))
            x = (3 / 14) * take(q, 1) + (11 / 14) * take(q, 2) - (4 / 7) * take(dm, 2)
            br = put(br, 1, x - take(q, 1))
            bl = put(bl, 2, x - take(q, 2))
            br = put(br, 2, take(al, 3) - take(q, 2))
            bl = put(bl, n - 1, take(al, n - 1) - take(q, n - 1))
            x = (3 / 14) * take(q, n) + (11 / 14) * take(q, n - 1) + (4 / 7) * take(dm, n - 1)
            br = put(br, n - 1, x - take(q, n - 1))
            bl = put(bl, n, x - take(q, n))
            x = edge_mean(False)
            low = jnp.minimum(jnp.minimum(take(q, n - 1), take(q, n)), jnp.minimum(take(q, n + 1), take(q, n + 2)))
            high = jnp.maximum(jnp.maximum(take(q, n - 1), take(q, n)), jnp.maximum(take(q, n + 1), take(q, n + 2)))
            x = jnp.clip(x, low, high)
            br = put(br, n, x - take(q, n))
            bl = put(bl, n + 1, x - take(q, n + 1))
            br = put(br, n + 1, (11 / 14) * (take(q, n + 2) - take(q, n + 1)) - (4 / 7) * take(dm, n + 2))
            for k in (0, 1, 2, n - 1, n, n + 1):
                left, right = _standard_ppm(take(bl, k), take(br, k))
                bl = put(bl, k, left)
                br = put(br, k, right)

    left_q = q[2:n + 3]
    right_q = q[3:n + 4]
    positive = c > 0
    if abs(order) == 2:
        face = al[3:n + 4]
        left_face = al[2:n + 3]
        right_face = al[4:n + 5]
        left_result = left_q + (1 - c) * (face - left_q - c * (left_face + face - (left_q + left_q)))
        right_result = right_q + (1 + c) * (face - right_q + c * (face + right_face - (right_q + right_q)))
        return jnp.moveaxis(jnp.where(positive, left_result, right_result), 0, axis)

    left_bl = bl[2:n + 3]
    left_br = br[2:n + 3]
    right_bl = bl[3:n + 4]
    right_br = br[3:n + 4]
    base = jnp.where(positive, left_q, right_q)
    correction = jnp.where(positive,
        (1 - c) * (left_br - c * (left_bl + left_br)),
        (1 + c) * (right_bl + c * (right_bl + right_br)))
    if order < 7:
        magnitude = abs(order)
        if magnitude == 1:
            use = mask[2:n + 3] | mask[3:n + 4]
        elif magnitude == 3:
            use = jnp.where(positive,
                mask5[2:n + 3] | mask6[3:n + 4],
                mask6[2:n + 3] | mask5[3:n + 4])
        elif magnitude == 4:
            use = ((mask5[2:n + 3] & mask5[3:n + 4])
                   | mask6[2:n + 3] | mask6[3:n + 4])
        else:
            use = mask[2:n + 3] | mask[3:n + 4]
        result = base + jnp.where(use, correction, 0)
    elif order == 7:
        use = (left_bl * left_br < 0) | (right_bl * right_br < 0)
        result = base + jnp.where(use, correction, 0)
    else:
        result = base + correction
    return jnp.moveaxis(result, 0, axis)
