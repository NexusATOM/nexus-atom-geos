# Translation of the supplied LGPL FV3 xppm, yppm, and pert_ppm routines.
# Retain the original FV3 LGPL provenance when redistributing this module.
import jax.numpy as jnp


def _v(a, i):
    return a[i + 2]


def _put(a, i, value):
    return a.at[i + 2].set(value)


def _roll(a, k):
    return jnp.roll(a, k, axis=0)


def _edge(q, d, a, b, c, e):
    left = ((2 * _v(d, a) + _v(d, b)) * _v(q, a) - _v(d, a) * _v(q, b)) / (_v(d, b) + _v(d, a))
    right = ((2 * _v(d, c) + _v(d, e)) * _v(q, c) - _v(d, c) * _v(q, e)) / (_v(d, c) + _v(d, e))
    return 0.5 * (left + right)


def _positive(q, bl, br, clear_nonpositive):
    a4 = -3 * (bl + br)
    da = br - bl
    active = jnp.abs(da) < -a4
    safe_a4 = jnp.where(a4 == 0, 1, a4)
    fmin = q + 0.25 * da * da / safe_a4 + a4 / 12
    bad = active & (fmin < 0)
    flat = bad & (bl > 0) & (br > 0) if clear_nonpositive else bad & (bl * br > 0)
    out_bl = jnp.where(flat, 0, jnp.where(bad & (da <= 0), -2 * br, bl))
    out_br = jnp.where(flat, 0, jnp.where(bad & (da > 0), -2 * bl, br))
    if clear_nonpositive:
        out_bl = jnp.where(q <= 0, 0, out_bl)
        out_br = jnp.where(q <= 0, 0, out_br)
    return out_bl, out_br


def _standard(bl, br):
    da = bl - br
    a6da = 3 * (bl + br) * da
    opposite = bl * br < 0
    out_br = jnp.where(opposite & (a6da < -da * da), -2 * bl, br)
    out_bl = jnp.where(opposite & (a6da > da * da), -2 * br, bl)
    return jnp.where(opposite, out_bl, 0), jnp.where(opposite, out_br, 0)


def _compute(q, c, d, order, nested, grid_type, lim_fac):
    n = c.shape[0] - 1
    cube = (not nested) and grid_type == 0
    qm = _roll(q, 1)
    qp = _roll(q, -1)
    if order < 7:
        al = (7 / 12) * (qm + q) - (1 / 12) * (_roll(q, 2) + qp)
        if cube:
            al = _put(al, 0, (-2 / 14) * _v(q, -2) + (11 / 14) * _v(q, -1) + (5 / 14) * _v(q, 0))
            al = _put(al, 1, _edge(q, d, 0, -1, 1, 2))
            al = _put(al, 2, (5 / 14) * _v(q, 1) + (11 / 14) * _v(q, 2) - (2 / 14) * _v(q, 3))
            al = _put(al, n, (-2 / 14) * _v(q, n - 2) + (11 / 14) * _v(q, n - 1) + (5 / 14) * _v(q, n))
            al = _put(al, n + 1, _edge(q, d, n, n - 1, n + 1, n + 2))
            al = _put(al, n + 2, (5 / 14) * _v(q, n + 1) + (11 / 14) * _v(q, n + 2) - (2 / 14) * _v(q, n + 3))
        if order < 0:
            al = jnp.maximum(al, 0)
        bl = al - q
        br = _roll(al, -1) - q
        b0 = bl + br
        mord = abs(order)
        if mord == 1:
            mask = jnp.abs(lim_fac * b0) < jnp.abs(bl - br)
        elif mord == 2:
            mask = None
        elif mord in (3, 4):
            mask5 = jnp.abs(b0) < jnp.abs(bl - br)
            mask6 = 3 * jnp.abs(b0) < jnp.abs(bl - br)
            if mord == 3:
                mask = (_roll(mask5, 1) | mask6, _roll(mask6, 1) | mask5)
            else:
                mask = (_roll(mask5, 1) & mask5) | _roll(mask6, 1) | mask6
        elif order == 5 or order == -5:
            mask = bl * br < 0
            if order == -5:
                a4 = -3 * b0
                da = br - bl
                safe_a4 = jnp.where(a4 == 0, 1, a4)
                bad = (jnp.abs(da) < -a4) & (q + 0.25 * da * da / safe_a4 + a4 / 12 < 0)
                old_bl, old_br = bl, br
                bl = jnp.where(bad & (~mask | (da <= 0)), jnp.where(mask, -2 * old_br, 0), old_bl)
                br = jnp.where(bad & (~mask | (da > 0)), jnp.where(mask, -2 * old_bl, 0), old_br)
                b0 = bl + br
        else:
            mask = 3 * jnp.abs(b0) < jnp.abs(bl - br)
            if cube:
                mask = _put(mask, 0, _v(bl, 0) * _v(br, 0) < 0)
                mask = _put(mask, 1, _v(bl, 1) * _v(br, 1) < 0)
                mask = _put(mask, n, _v(bl, n) * _v(br, n) < 0)
                mask = _put(mask, n + 1, _v(bl, n + 1) * _v(br, n + 1) < 0)
        left_q, right_q = q[2:n + 3], q[3:n + 4]
        left_bl, right_bl = bl[2:n + 3], bl[3:n + 4]
        left_br, right_br = br[2:n + 3], br[3:n + 4]
        left_b0, right_b0 = b0[2:n + 3], b0[3:n + 4]
        if mord == 2:
            pos = left_q + (1 - c) * (left_br - c * left_b0)
            neg = right_q + (1 + c) * (right_bl + c * right_b0)
            return jnp.where(c > 0, pos, neg)
        correction = jnp.where(c > 0, (1 - c) * (left_br - c * left_b0), (1 + c) * (right_bl + c * right_b0))
        base = jnp.where(c > 0, left_q, right_q)
        if mord == 3:
            use = jnp.where(c > 0, mask[0][3:n + 4], mask[1][3:n + 4])
        else:
            use = mask[2:n + 3] | mask[3:n + 4]
            if mord == 4:
                use = mask[3:n + 4]
        return base + jnp.where(use, correction, 0)

    xt = 0.25 * (qp - qm)
    dm = jnp.copysign(jnp.minimum(jnp.abs(xt), jnp.minimum(jnp.maximum(jnp.maximum(qm, q), qp) - q, q - jnp.minimum(jnp.minimum(qm, q), qp))), xt)
    al = 0.5 * (qm + q) + (dm - _roll(dm, 1)) / 3
    bl = al - q
    br = _roll(al, -1) - q
    if order == 8 or order == 11:
        slope = (2 if order == 8 else 1.5) * dm
        bl = -jnp.copysign(jnp.minimum(jnp.abs(slope), jnp.abs(bl)), slope)
        br = jnp.copysign(jnp.minimum(jnp.abs(slope), jnp.abs(br)), slope)
    elif order == 10:
        dq = 2 * (qp - q)
        flat = jnp.abs(_roll(dm, 1)) + jnp.abs(dm) + jnp.abs(_roll(dm, -1)) < 1e-25
        steep = jnp.abs(3 * (bl + br)) > jnp.abs(bl - br)
        pmp2 = _roll(dq, 1)
        lac2 = pmp2 - 0.75 * _roll(dq, 2)
        pmp1 = -dq
        lac1 = pmp1 + 0.75 * _roll(dq, -1)
        bound_br = jnp.minimum(jnp.maximum(jnp.maximum(0, pmp2), lac2), jnp.maximum(br, jnp.minimum(jnp.minimum(0, pmp2), lac2)))
        bound_bl = jnp.minimum(jnp.maximum(jnp.maximum(0, pmp1), lac1), jnp.maximum(bl, jnp.minimum(jnp.minimum(0, pmp1), lac1)))
        bl = jnp.where(flat, 0, jnp.where(steep, bound_bl, bl))
        br = jnp.where(flat, 0, jnp.where(steep, bound_br, br))
    elif order == 7 or order == 12:
        bl, br = _positive(q, bl, br, False)
    elif order == 9 or order == 13:
        bl, br = _positive(q, bl, br, True)
    if cube:
        bl = _put(bl, 0, (4 / 7) * _v(dm, -1) + (11 / 14) * (_v(q, -1) - _v(q, 0)))
        edge = _edge(q, d, 0, -1, 1, 2)
        edge = jnp.maximum(edge, jnp.minimum(jnp.minimum(_v(q, -1), _v(q, 0)), jnp.minimum(_v(q, 1), _v(q, 2))))
        edge = jnp.minimum(edge, jnp.maximum(jnp.maximum(_v(q, -1), _v(q, 0)), jnp.maximum(_v(q, 1), _v(q, 2))))
        br = _put(br, 0, edge - _v(q, 0))
        bl = _put(bl, 1, edge - _v(q, 1))
        x = (3 / 14) * _v(q, 1) + (11 / 14) * _v(q, 2) - (4 / 7) * _v(dm, 2)
        br = _put(br, 1, x - _v(q, 1))
        bl = _put(bl, 2, x - _v(q, 2))
        br = _put(br, 2, _v(al, 3) - _v(q, 2))
        bl = _put(bl, n - 1, _v(al, n - 1) - _v(q, n - 1))
        x = (3 / 14) * _v(q, n) + (11 / 14) * _v(q, n - 1) + (4 / 7) * _v(dm, n - 1)
        br = _put(br, n - 1, x - _v(q, n - 1))
        bl = _put(bl, n, x - _v(q, n))
        edge = _edge(q, d, n, n - 1, n + 1, n + 2)
        edge = jnp.maximum(edge, jnp.minimum(jnp.minimum(_v(q, n - 1), _v(q, n)), jnp.minimum(_v(q, n + 1), _v(q, n + 2))))
        edge = jnp.minimum(edge, jnp.maximum(jnp.maximum(_v(q, n - 1), _v(q, n)), jnp.maximum(_v(q, n + 1), _v(q, n + 2))))
        br = _put(br, n, edge - _v(q, n))
        bl = _put(bl, n + 1, edge - _v(q, n + 1))
        br = _put(br, n + 1, (11 / 14) * (_v(q, n + 2) - _v(q, n + 1)) - (4 / 7) * _v(dm, n + 2))
        std_bl, std_br = _standard(bl, br)
        bl = bl.at[2:5].set(std_bl[2:5]).at[n + 1:n + 4].set(std_bl[n + 1:n + 4])
        br = br.at[2:5].set(std_br[2:5]).at[n + 1:n + 4].set(std_br[n + 1:n + 4])
    left_q, right_q = q[2:n + 3], q[3:n + 4]
    left_bl, right_bl = bl[2:n + 3], bl[3:n + 4]
    left_br, right_br = br[2:n + 3], br[3:n + 4]
    correction = jnp.where(c > 0, (1 - c) * (left_br - c * (left_bl + left_br)), (1 + c) * (right_bl + c * (right_bl + right_br)))
    base = jnp.where(c > 0, left_q, right_q)
    if order == 7:
        mask = bl * br < 0
        correction = jnp.where(mask[2:n + 3] | mask[3:n + 4], correction, 0)
    return base + correction


def checked_compute(q, c, spacing, *, axis, order, nested, grid_type, lim_fac):
    if axis not in (0, 1) or order not in tuple(range(1, 14)) + tuple(range(-6, 0)):
        raise ValueError('unsupported axis or order')
    if type(nested) is not bool or grid_type not in (0, 3) or lim_fac != 1.5:
        raise ValueError('unsupported grid configuration or limiter')
    q, c, spacing = jnp.asarray(q), jnp.asarray(c), jnp.asarray(spacing)
    if q.ndim != 2 or c.ndim != 2 or spacing.shape != q.shape:
        raise ValueError('q and spacing must have equal two-dimensional shapes')
    if axis == 1:
        q, c, spacing = q.T, c.T, spacing.T
    n = c.shape[0] - 1
    if n < 6 or q.shape != (n + 6, c.shape[1]):
        raise ValueError('expected a full normalized tile with n >= 6')
    if any(x.dtype.kind != 'f' or x.dtype.itemsize not in (4, 8) for x in (q, c, spacing)):
        raise TypeError('q, c, and spacing must be float32 or float64')
    if not bool(jnp.all(jnp.isfinite(q)) & jnp.all(jnp.isfinite(c)) & jnp.all(jnp.isfinite(spacing)) & jnp.all(spacing > 0) & jnp.all(jnp.abs(c) <= 1)):
        raise ValueError('nonfinite input, nonpositive spacing, or Courant magnitude above one')
    dtype = jnp.result_type(q, c, spacing)
    result = _compute(q.astype(dtype), c.astype(dtype), spacing.astype(dtype), order, nested, grid_type, lim_fac)
    return result if axis == 0 else result.T
