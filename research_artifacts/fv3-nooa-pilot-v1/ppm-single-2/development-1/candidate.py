# Translated from FV3 tp_core_mod (GNU Lesser General Public License, version 3 or later).
# The source supplies xppm, yppm and pert_ppm; this module adapts their
# reconstruction to a normalized full tile.
import jax
import jax.numpy as jnp


def _get(a, i):
    return a[i + 2]


def _set(a, i, value):
    return a.at[i + 2].set(value)


def _sign(magnitude, sign):
    return jnp.where(sign < 0, -jnp.abs(magnitude), jnp.abs(magnitude))


def _pert(a0, al, ar, iv):
    if iv == 0:
        a4 = -3 * (ar + al)
        da1 = ar - al
        active = jnp.abs(da1) < -a4
        safe_a4 = jnp.where(active, a4, 1)
        fmin = a0 + 0.25 / safe_a4 * da1 ** 2 + a4 / 12
        change = active & (fmin < 0)
        flat = (ar > 0) & (al > 0)
        new_ar = jnp.where(flat, 0, jnp.where(da1 > 0, -2 * al, ar))
        new_al = jnp.where(flat, 0, jnp.where(da1 > 0, al, -2 * ar))
        return (jnp.where(a0 <= 0, 0, jnp.where(change, new_al, al)),
                jnp.where(a0 <= 0, 0, jnp.where(change, new_ar, ar)))
    opposite = al * ar < 0
    da1 = al - ar
    da2 = da1 ** 2
    a6da = 3 * (al + ar) * da1
    new_ar = jnp.where(a6da < -da2, -2 * al, ar)
    new_al = jnp.where(a6da > da2, -2 * ar, al)
    return jnp.where(opposite, new_al, 0), jnp.where(opposite, new_ar, 0)


def _ppm(q, c, spacing, order, nested, grid_type, lim_fac):
    n = c.shape[0] - 1
    cube = (not nested) and grid_type < 3
    first = 3 if cube else 0
    last = n - 2 if cube else n + 1
    al = jnp.zeros_like(q)
    bl = jnp.zeros_like(q)
    br = jnp.zeros_like(q)
    dm = jnp.zeros_like(q)
    r3 = jnp.asarray(1 / 3, dtype=q.dtype)
    r12 = jnp.asarray(1 / 12, dtype=q.dtype)
    p1 = jnp.asarray(7 / 12, dtype=q.dtype)
    p2 = jnp.asarray(-1 / 12, dtype=q.dtype)
    c1 = jnp.asarray(-2 / 14, dtype=q.dtype)
    c2 = jnp.asarray(11 / 14, dtype=q.dtype)
    c3 = jnp.asarray(5 / 14, dtype=q.dtype)
    s11 = jnp.asarray(11 / 14, dtype=q.dtype)
    s14 = jnp.asarray(4 / 7, dtype=q.dtype)
    s15 = jnp.asarray(3 / 14, dtype=q.dtype)
    near_zero = jnp.asarray(1e-25, dtype=q.dtype)

    def edge_mean(left):
        if left:
            a, b, d, e = -1, 0, 1, 2
        else:
            a, b, d, e = n - 1, n, n + 1, n + 2
        lhs = ((2 * _get(spacing, b) + _get(spacing, a)) * _get(q, b)
               - _get(spacing, b) * _get(q, a)) / (_get(spacing, a) + _get(spacing, b))
        rhs = ((2 * _get(spacing, d) + _get(spacing, e)) * _get(q, d)
               - _get(spacing, d) * _get(q, e)) / (_get(spacing, d) + _get(spacing, e))
        return 0.5 * (lhs + rhs)

    if order < 7:
        for i in range(first, (n - 1 if cube else n + 2) + 1):
            al = _set(al, i, p1 * (_get(q, i - 1) + _get(q, i))
                      + p2 * (_get(q, i - 2) + _get(q, i + 1)))
        if cube:
            al = _set(al, 0, c1 * _get(q, -2) + c2 * _get(q, -1) + c3 * _get(q, 0))
            al = _set(al, 1, edge_mean(True))
            al = _set(al, 2, c3 * _get(q, 1) + c2 * _get(q, 2) + c1 * _get(q, 3))
            al = _set(al, n, c1 * _get(q, n - 2) + c2 * _get(q, n - 1) + c3 * _get(q, n))
            al = _set(al, n + 1, edge_mean(False))
            al = _set(al, n + 2, c3 * _get(q, n + 1) + c2 * _get(q, n + 2) + c1 * _get(q, n + 3))
        if order < 0:
            for i in range(0, n + 3):
                al = _set(al, i, jnp.maximum(0, _get(al, i)))
        if abs(order) != 2:
            for i in range(0, n + 2):
                bl = _set(bl, i, _get(al, i) - _get(q, i))
                br = _set(br, i, _get(al, i + 1) - _get(q, i))
        if order == -5:
            for i in range(0, n + 2):
                left = _get(bl, i)
                right = _get(br, i)
                b0 = left + right
                da1 = right - left
                a4 = -3 * b0
                active = jnp.abs(da1) < -a4
                safe_a4 = jnp.where(active, a4, 1)
                change = active & (_get(q, i) + 0.25 / safe_a4 * da1 ** 2 + a4 * r12 < 0)
                smooth = left * right < 0
                br = _set(br, i, jnp.where(change, jnp.where(~smooth, 0, jnp.where(da1 > 0, -2 * left, right)), right))
                bl = _set(bl, i, jnp.where(change, jnp.where(~smooth, 0, jnp.where(da1 > 0, left, -2 * right)), left))
    else:
        for i in range(-1, n + 3):
            xt = 0.25 * (_get(q, i + 1) - _get(q, i - 1))
            upper = jnp.maximum(jnp.maximum(_get(q, i - 1), _get(q, i)), _get(q, i + 1)) - _get(q, i)
            lower = _get(q, i) - jnp.minimum(jnp.minimum(_get(q, i - 1), _get(q, i)), _get(q, i + 1))
            dm = _set(dm, i, _sign(jnp.minimum(jnp.minimum(jnp.abs(xt), upper), lower), xt))
        for i in range(first, last + 2):
            al = _set(al, i, 0.5 * (_get(q, i - 1) + _get(q, i)) + r3 * (_get(dm, i - 1) - _get(dm, i)))
        for i in range(first, last + 1):
            left = _get(al, i) - _get(q, i)
            right = _get(al, i + 1) - _get(q, i)
            if order in (8, 11):
                xt = (2 if order == 8 else 1.5) * _get(dm, i)
                left = -_sign(jnp.minimum(jnp.abs(xt), jnp.abs(left)), xt)
                right = _sign(jnp.minimum(jnp.abs(xt), jnp.abs(right)), xt)
            elif order == 10:
                zero = (jnp.abs(_get(dm, i - 1)) + jnp.abs(_get(dm, i))
                        + jnp.abs(_get(dm, i + 1))) < near_zero
                steep = jnp.abs(3 * (left + right)) > jnp.abs(left - right)
                pmp2 = 2 * (_get(q, i) - _get(q, i - 1))
                lac2 = pmp2 - 0.75 * 2 * (_get(q, i - 1) - _get(q, i - 2))
                pmp1 = -2 * (_get(q, i + 1) - _get(q, i))
                lac1 = pmp1 + 0.75 * 2 * (_get(q, i + 2) - _get(q, i + 1))
                right_lim = jnp.minimum(jnp.maximum(jnp.maximum(0, pmp2), lac2), jnp.maximum(right, jnp.minimum(jnp.minimum(0, pmp2), lac2)))
                left_lim = jnp.minimum(jnp.maximum(jnp.maximum(0, pmp1), lac1), jnp.maximum(left, jnp.minimum(jnp.minimum(0, pmp1), lac1)))
                left = jnp.where(zero, 0, jnp.where(steep, left_lim, left))
                right = jnp.where(zero, 0, jnp.where(steep, right_lim, right))
            elif order in (7, 12):
                a4 = -3 * (left + right)
                da1 = right - left
                active = jnp.abs(da1) < -a4
                safe_a4 = jnp.where(active, a4, 1)
                change = active & (_get(q, i) + 0.25 / safe_a4 * da1 ** 2 + a4 * r12 < 0)
                flat = left * right > 0
                new_right = jnp.where(flat, 0, jnp.where(da1 > 0, -2 * left, right))
                new_left = jnp.where(flat, 0, jnp.where(da1 > 0, left, -2 * right))
                left = jnp.where(change, new_left, left)
                right = jnp.where(change, new_right, right)
            bl = _set(bl, i, left)
            br = _set(br, i, right)
        if order in (9, 13):
            for i in range(first, last + 1):
                left, right = _pert(_get(q, i), _get(bl, i), _get(br, i), 0)
                bl = _set(bl, i, left)
                br = _set(br, i, right)
        if cube:
            xt = edge_mean(True)
            xt = jnp.maximum(xt, jnp.minimum(jnp.minimum(_get(q, -1), _get(q, 0)), jnp.minimum(_get(q, 1), _get(q, 2))))
            xt = jnp.minimum(xt, jnp.maximum(jnp.maximum(_get(q, -1), _get(q, 0)), jnp.maximum(_get(q, 1), _get(q, 2))))
            bl = _set(bl, 0, s14 * _get(dm, -1) + s11 * (_get(q, -1) - _get(q, 0)))
            br = _set(br, 0, xt - _get(q, 0))
            bl = _set(bl, 1, xt - _get(q, 1))
            xt = s15 * _get(q, 1) + s11 * _get(q, 2) - s14 * _get(dm, 2)
            br = _set(br, 1, xt - _get(q, 1))
            bl = _set(bl, 2, xt - _get(q, 2))
            br = _set(br, 2, _get(al, 3) - _get(q, 2))
            for i in range(0, 3):
                left, right = _pert(_get(q, i), _get(bl, i), _get(br, i), 1)
                bl = _set(bl, i, left)
                br = _set(br, i, right)
            bl = _set(bl, n - 1, _get(al, n - 1) - _get(q, n - 1))
            xt = s15 * _get(q, n) + s11 * _get(q, n - 1) + s14 * _get(dm, n - 1)
            br = _set(br, n - 1, xt - _get(q, n - 1))
            bl = _set(bl, n, xt - _get(q, n))
            xt = edge_mean(False)
            xt = jnp.maximum(xt, jnp.minimum(jnp.minimum(_get(q, n - 1), _get(q, n)), jnp.minimum(_get(q, n + 1), _get(q, n + 2))))
            xt = jnp.minimum(xt, jnp.maximum(jnp.maximum(_get(q, n - 1), _get(q, n)), jnp.maximum(_get(q, n + 1), _get(q, n + 2))))
            br = _set(br, n, xt - _get(q, n))
            bl = _set(bl, n + 1, xt - _get(q, n + 1))
            br = _set(br, n + 1, s11 * (_get(q, n + 2) - _get(q, n + 1)) - s14 * _get(dm, n + 2))
            for i in range(n - 1, n + 2):
                left, right = _pert(_get(q, i), _get(bl, i), _get(br, i), 1)
                bl = _set(bl, i, left)
                br = _set(br, i, right)

    output = []
    for i in range(1, n + 2):
        courant = c[i - 1]
        positive = courant > 0
        left = _get(bl, i - 1)
        right = _get(br, i - 1)
        left_next = _get(bl, i)
        right_next = _get(br, i)
        correction_pos = (1 - courant) * (right - courant * (left + right))
        correction_neg = (1 + courant) * (left_next + courant * (left_next + right_next))
        base = jnp.where(positive, _get(q, i - 1), _get(q, i))
        correction = jnp.where(positive, correction_pos, correction_neg)
        if abs(order) == 2 and order < 7:
            if_positive = _get(q, i - 1) + (1 - courant) * (_get(al, i) - _get(q, i - 1) - courant * (_get(al, i - 1) + _get(al, i) - 2 * _get(q, i - 1)))
            if_negative = _get(q, i) + (1 + courant) * (_get(al, i) - _get(q, i) + courant * (_get(al, i) + _get(al, i + 1) - 2 * _get(q, i)))
            value = jnp.where(positive, if_positive, if_negative)
        elif order < 7 or order == 7:
            if order < 7 and abs(order) == 1:
                flag_left = jnp.abs(lim_fac * (left + right)) < jnp.abs(left - right)
                flag_right = jnp.abs(lim_fac * (left_next + right_next)) < jnp.abs(left_next - right_next)
                use = flag_left | flag_right
            elif order < 7 and abs(order) in (3, 4):
                sm5_left = jnp.abs(left + right) < jnp.abs(left - right)
                sm5_right = jnp.abs(left_next + right_next) < jnp.abs(left_next - right_next)
                sm6_left = 3 * jnp.abs(left + right) < jnp.abs(left - right)
                sm6_right = 3 * jnp.abs(left_next + right_next) < jnp.abs(left_next - right_next)
                if abs(order) == 3:
                    use = jnp.where(positive, sm5_left | sm6_right, sm6_left | sm5_right)
                else:
                    use = (sm5_left & sm5_right) | sm6_left | sm6_right
            elif order == 7 or order in (5, -5):
                use = (left * right < 0) | (left_next * right_next < 0)
            else:
                flag_left = 3 * jnp.abs(left + right) < jnp.abs(left - right)
                flag_right = 3 * jnp.abs(left_next + right_next) < jnp.abs(left_next - right_next)
                if cube:
                    if i - 1 in (0, 1, n, n + 1):
                        flag_left = left * right < 0
                    if i in (0, 1, n, n + 1):
                        flag_right = left_next * right_next < 0
                use = flag_left | flag_right
            value = base + jnp.where(use, correction, 0)
        else:
            value = base + correction
        output.append(value)
    return jnp.stack(output, axis=0)


def checked_compute(q, c, spacing, *, axis, order, nested, grid_type, lim_fac):
    q = jnp.asarray(q)
    c = jnp.asarray(c)
    spacing = jnp.asarray(spacing)
    if axis not in (0, 1):
        raise ValueError('axis must be 0 or 1')
    if order not in tuple(range(1, 14)) + tuple(range(-6, 0)):
        raise ValueError('unsupported order')
    if grid_type not in (0, 3):
        raise ValueError('grid_type must be 0 or 3')
    if q.ndim != 2 or c.ndim != 2 or spacing.ndim != 2:
        raise ValueError('inputs must be rank two')
    if q.shape != spacing.shape or q.shape[axis] != c.shape[axis] + 5 or q.shape[1 - axis] != c.shape[1 - axis]:
        raise ValueError('incompatible full tile shapes')
    if c.shape[axis] - 1 < 6:
        raise ValueError('n must be at least 6')
    if q.dtype not in (jnp.dtype('float32'), jnp.dtype('float64')) or c.dtype != q.dtype or spacing.dtype != q.dtype:
        raise TypeError('q, c and spacing must have the same float32 or float64 dtype')
    if not bool(jnp.all(jnp.isfinite(q))) or not bool(jnp.all(jnp.isfinite(c))) or not bool(jnp.all(jnp.isfinite(spacing))):
        raise ValueError('inputs must be finite')
    if not bool(jnp.all(jnp.abs(c) <= 1)) or not bool(jnp.all(spacing > 0)):
        raise ValueError('Courant numbers or spacing out of range')
    lf = jnp.asarray(lim_fac, dtype=q.dtype)
    if lf.ndim != 0 or not bool(jnp.isfinite(lf)):
        raise ValueError('lim_fac must be a finite scalar')
    cpu = jax.devices('cpu')[0]
    with jax.default_device(cpu):
        q = jax.device_put(q, cpu)
        c = jax.device_put(c, cpu)
        spacing = jax.device_put(spacing, cpu)
        if axis == 1:
            q, c, spacing = q.T, c.T, spacing.T
        result = _ppm(q, c, spacing, order, bool(nested), grid_type, lf)
        return result if axis == 0 else result.T
