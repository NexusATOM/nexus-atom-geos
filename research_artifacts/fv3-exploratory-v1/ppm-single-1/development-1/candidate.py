# Derived from tp_core_mod in the FV3 dynamical core.
# Copyright and license provenance: GNU Lesser General Public License,
# version 3 or any later version, as stated in the supplied source.
# The FV3 dynamical core is provided without warranty.
# See <http://www.gnu.org/licenses/> for the license text.

import jax.numpy as jnp


def _standard(bl, br):
    opposite = bl * br < 0
    d = bl - br
    a6d = 3 * (bl + br) * d
    new_br = jnp.where(opposite & (a6d < -(d * d)), -2 * bl, br)
    new_bl = jnp.where(opposite & (a6d > d * d), -2 * br, bl)
    return jnp.where(opposite, new_bl, 0), jnp.where(opposite, new_br, 0)


def _positive(q, bl, br):
    a4 = -3 * (bl + br)
    d = br - bl
    safe_a4 = jnp.where(a4 == 0, 1, a4)
    minimum = q + 0.25 * d * d / safe_a4 + a4 / 12
    adjust = (q > 0) & (jnp.abs(d) < -a4) & (minimum < 0)
    both = (bl > 0) & (br > 0)
    new_br = jnp.where(both, 0, jnp.where(d > 0, -2 * bl, br))
    new_bl = jnp.where(both, 0, jnp.where(d > 0, bl, -2 * br))
    return (jnp.where(q <= 0, 0, jnp.where(adjust, new_bl, bl)),
            jnp.where(q <= 0, 0, jnp.where(adjust, new_br, br)))


def _positive_7(q, bl, br):
    a4 = -3 * (bl + br)
    d = br - bl
    safe_a4 = jnp.where(a4 == 0, 1, a4)
    minimum = q + 0.25 * d * d / safe_a4 + a4 / 12
    adjust = (jnp.abs(d) < -a4) & (minimum < 0)
    both = bl * br > 0
    new_br = jnp.where(both, 0, jnp.where(d > 0, -2 * bl, br))
    new_bl = jnp.where(both, 0, jnp.where(d > 0, bl, -2 * br))
    return jnp.where(adjust, new_bl, bl), jnp.where(adjust, new_br, br)


def _edge(q, spacing, k):
    def v(a):
        return q[a + 2]

    def s(a):
        return spacing[a + 2]

    left = ((2 * s(k) + s(k - 1)) * v(k) - s(k) * v(k - 1)) / (s(k - 1) + s(k))
    right = ((2 * s(k + 1) + s(k + 2)) * v(k + 1) - s(k + 1) * v(k + 2)) / (s(k + 1) + s(k + 2))
    return 0.5 * (left + right)


def _line(q, c, spacing, order, nested, grid_type, lim_fac):
    n = c.shape[0] - 1
    boundary = not nested and grid_type < 3
    cell = lambda i: q[i + 2]
    dm_at = lambda dm, i: dm[i + 2]
    al = jnp.zeros_like(q)

    if order < 7:
        interfaces = jnp.arange(3, n) if boundary else jnp.arange(0, n + 3)
        values = (7 / 12) * (cell(interfaces - 1) + cell(interfaces)) - (1 / 12) * (cell(interfaces - 2) + cell(interfaces + 1))
        al = al.at[interfaces + 2].set(values)
        if boundary:
            al = al.at[2].set(-2 / 14 * cell(-2) + 11 / 14 * cell(-1) + 5 / 14 * cell(0))
            al = al.at[3].set(_edge(q, spacing, 0))
            al = al.at[4].set(5 / 14 * cell(1) + 11 / 14 * cell(2) - 2 / 14 * cell(3))
            al = al.at[n + 2].set(-2 / 14 * cell(n - 2) + 11 / 14 * cell(n - 1) + 5 / 14 * cell(n))
            al = al.at[n + 3].set(_edge(q, spacing, n))
            al = al.at[n + 4].set(5 / 14 * cell(n + 1) + 11 / 14 * cell(n + 2) - 2 / 14 * cell(n + 3))
        if order < 0:
            al = al.at[2:n + 5].set(jnp.maximum(0, al[2:n + 5]))

        if abs(order) == 2:
            left_q, right_q = q[2:n + 3], q[3:n + 4]
            positive = left_q + (1 - c) * (al[3:n + 4] - left_q - c * (al[2:n + 3] + al[3:n + 4] - 2 * left_q))
            negative = right_q + (1 + c) * (al[3:n + 4] - right_q + c * (al[3:n + 4] + al[4:n + 5] - 2 * right_q))
            return jnp.where(c > 0, positive, negative)

        bl = al[2:n + 4] - q[2:n + 4]
        br = al[3:n + 5] - q[2:n + 4]
        b0 = bl + br
        magnitude = abs(order)
        if magnitude == 1:
            mask = jnp.abs(lim_fac * b0) < jnp.abs(bl - br)
            use = mask[:-1] | mask[1:]
        elif magnitude == 3:
            weak = jnp.abs(b0) < jnp.abs(bl - br)
            strong = 3 * jnp.abs(b0) < jnp.abs(bl - br)
            use_pos = weak[:-1] | strong[1:]
            use_neg = strong[:-1] | weak[1:]
            use = jnp.where(c > 0, use_pos, use_neg)
        elif magnitude == 4:
            weak = jnp.abs(b0) < jnp.abs(bl - br)
            strong = 3 * jnp.abs(b0) < jnp.abs(bl - br)
            use = (weak[:-1] & weak[1:]) | strong[:-1] | strong[1:]
        else:
            if order == 5 or order == -5:
                mask = bl * br < 0
                if order == -5:
                    bl, br = _positive_7(q[2:n + 4], bl, br)
                    b0 = bl + br
            else:
                mask = 3 * jnp.abs(b0) < jnp.abs(bl - br)
                if boundary:
                    edge_mask = bl * br < 0
                    mask = mask.at[0:2].set(edge_mask[0:2])
                    mask = mask.at[n - 1:n + 2].set(edge_mask[n - 1:n + 2])
            use = mask[:-1] | mask[1:]

        left_q, right_q = q[2:n + 3], q[3:n + 4]
        base = jnp.where(c > 0, left_q, right_q)
        correction = jnp.where(c > 0, (1 - c) * (br[:-1] - c * b0[:-1]), (1 + c) * (bl[1:] + c * b0[1:]))
        return base + jnp.where(use, correction, 0)

    positions = jnp.arange(-1, n + 3)
    slope = 0.25 * (cell(positions + 1) - cell(positions - 1))
    triplet_max = jnp.maximum(jnp.maximum(cell(positions - 1), cell(positions)), cell(positions + 1))
    triplet_min = jnp.minimum(jnp.minimum(cell(positions - 1), cell(positions)), cell(positions + 1))
    limited = jnp.minimum(jnp.abs(slope), jnp.minimum(triplet_max - cell(positions), cell(positions) - triplet_min))
    dm = jnp.zeros_like(q).at[positions + 2].set(jnp.where(slope < 0, -limited, limited))
    interfaces = jnp.arange(3, n) if boundary else jnp.arange(0, n + 3)
    al_values = 0.5 * (cell(interfaces - 1) + cell(interfaces)) + (dm_at(dm, interfaces - 1) - dm_at(dm, interfaces)) / 3
    al = al.at[interfaces + 2].set(al_values)

    cells = jnp.arange(3, n - 1) if boundary else jnp.arange(0, n + 2)
    qi = cell(cells)
    low = al[cells + 2] - qi
    high = al[cells + 3] - qi
    if order == 8 or order == 11:
        factor = 2 if order == 8 else 1.5
        extent = factor * dm_at(dm, cells)
        low = jnp.where(extent < 0, 1, -1) * jnp.minimum(jnp.abs(extent), jnp.abs(low))
        high = jnp.where(extent < 0, -1, 1) * jnp.minimum(jnp.abs(extent), jnp.abs(high))
    elif order == 10:
        flat = (jnp.abs(dm_at(dm, cells - 1)) + jnp.abs(dm_at(dm, cells)) + jnp.abs(dm_at(dm, cells + 1))) < 1e-25
        curve = jnp.abs(3 * (low + high)) > jnp.abs(low - high)
        dq_prev = 2 * (cell(cells) - cell(cells - 1))
        dq_prev2 = 2 * (cell(cells - 1) - cell(cells - 2))
        dq_here = 2 * (cell(cells + 1) - cell(cells))
        dq_next = 2 * (cell(cells + 2) - cell(cells + 1))
        lac_high = dq_prev - 0.75 * dq_prev2
        lac_low = -dq_here + 0.75 * dq_next
        high_bound = jnp.minimum(jnp.maximum(jnp.maximum(0, dq_prev), lac_high), jnp.maximum(high, jnp.minimum(jnp.minimum(0, dq_prev), lac_high)))
        low_bound = jnp.minimum(jnp.maximum(jnp.maximum(0, -dq_here), lac_low), jnp.maximum(low, jnp.minimum(jnp.minimum(0, -dq_here), lac_low)))
        low = jnp.where(flat, 0, jnp.where(curve, low_bound, low))
        high = jnp.where(flat, 0, jnp.where(curve, high_bound, high))
    elif order == 7 or order == 12:
        low, high = _positive_7(qi, low, high)
    elif order == 9 or order == 13:
        low, high = _positive(qi, low, high)

    bl = jnp.zeros((n + 2,) + q.shape[1:], dtype=q.dtype).at[cells].set(low)
    br = jnp.zeros_like(bl).at[cells].set(high)
    if boundary:
        bl = bl.at[0].set((4 / 7) * dm_at(dm, -1) + (11 / 14) * (cell(-1) - cell(0)))
        edge_left = _edge(q, spacing, 0)
        edge_left = jnp.clip(edge_left, jnp.minimum(jnp.minimum(cell(-1), cell(0)), jnp.minimum(cell(1), cell(2))), jnp.maximum(jnp.maximum(cell(-1), cell(0)), jnp.maximum(cell(1), cell(2))))
        br = br.at[0].set(edge_left - cell(0))
        bl = bl.at[1].set(edge_left - cell(1))
        second_left = (3 / 14) * cell(1) + (11 / 14) * cell(2) - (4 / 7) * dm_at(dm, 2)
        br = br.at[1].set(second_left - cell(1))
        bl = bl.at[2].set(second_left - cell(2))
        br = br.at[2].set(al[5] - cell(2))
        left_bl, left_br = _standard(bl[0:3], br[0:3])
        bl = bl.at[0:3].set(left_bl)
        br = br.at[0:3].set(left_br)

        bl = bl.at[n - 1].set(al[n + 1] - cell(n - 1))
        first_right = (3 / 14) * cell(n) + (11 / 14) * cell(n - 1) + (4 / 7) * dm_at(dm, n - 1)
        br = br.at[n - 1].set(first_right - cell(n - 1))
        bl = bl.at[n].set(first_right - cell(n))
        edge_right = _edge(q, spacing, n)
        edge_right = jnp.clip(edge_right, jnp.minimum(jnp.minimum(cell(n - 1), cell(n)), jnp.minimum(cell(n + 1), cell(n + 2))), jnp.maximum(jnp.maximum(cell(n - 1), cell(n)), jnp.maximum(cell(n + 1), cell(n + 2))))
        br = br.at[n].set(edge_right - cell(n))
        bl = bl.at[n + 1].set(edge_right - cell(n + 1))
        br = br.at[n + 1].set((11 / 14) * (cell(n + 2) - cell(n + 1)) - (4 / 7) * dm_at(dm, n + 2))
        right_bl, right_br = _standard(bl[n - 1:n + 2], br[n - 1:n + 2])
        bl = bl.at[n - 1:n + 2].set(right_bl)
        br = br.at[n - 1:n + 2].set(right_br)

    b0 = bl + br
    left_q, right_q = q[2:n + 3], q[3:n + 4]
    base = jnp.where(c > 0, left_q, right_q)
    correction = jnp.where(c > 0, (1 - c) * (br[:-1] - c * b0[:-1]), (1 + c) * (bl[1:] + c * b0[1:]))
    if order == 7:
        mask = bl * br < 0
        correction = jnp.where(mask[:-1] | mask[1:], correction, 0)
    return base + correction


def checked_compute(q, c, spacing, *, axis, order, nested, grid_type, lim_fac):
    """Reconstruct FV3 PPM face values on a normalized full tile.

    q and spacing have n+6 entries along axis, with physical indices
    -2 through n+3. c has n+1 entries, for faces 1 through n+1.
    """
    q = jnp.asarray(q)
    c = jnp.asarray(c, dtype=q.dtype)
    spacing = jnp.asarray(spacing, dtype=q.dtype)
    if axis not in (0, 1):
        raise ValueError('axis must be 0 or 1')
    if order not in tuple(range(1, 14)) + tuple(range(-6, 0)):
        raise ValueError('unsupported order')
    if grid_type not in (0, 3):
        raise ValueError('grid_type must be 0 or 3')
    if q.ndim != 2 or c.ndim != 2 or spacing.shape != q.shape:
        raise ValueError('expected two-dimensional q, c, and spacing arrays')
    if q.shape[axis] != c.shape[axis] + 5 or q.shape[1 - axis] != c.shape[1 - axis] or c.shape[axis] < 7:
        raise ValueError('inconsistent normalized tile shapes')
    q_line = jnp.moveaxis(q, axis, 0)
    c_line = jnp.moveaxis(c, axis, 0)
    spacing_line = jnp.moveaxis(spacing, axis, 0)
    result = _line(q_line, c_line, spacing_line, order, nested, grid_type, lim_fac)
    return jnp.moveaxis(result, 0, axis)
