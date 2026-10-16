# Derived from FV3 tp_core_mod, GNU LGPL version 3 or later.
# The original FV3 copyright and license terms apply to this derived module.
import jax
import jax.numpy as jnp


def _v(a, i):
    return a[i + 2]


def _put(a, i, value):
    return a.at[i + 2].set(value)


def _r(q, value):
    # Fortran parameters in the supplied source are default real.
    return jnp.asarray(value, dtype=jnp.float32).astype(q.dtype)


def _pert(q, bl, br, positive):
    if positive:
        a4 = -3.0 * (br + bl)
        da = br - bl
        inside = jnp.abs(da) < -a4
        safe = jnp.where(inside, a4, 1.0)
        fmin = q + 0.25 / safe * da**2 + a4 * _r(q, 1.0 / 12.0)
        change = inside & (fmin < 0.0)
        both = (br > 0.0) & (bl > 0.0)
        new_br = jnp.where(both, 0.0, jnp.where(da > 0.0, -2.0 * bl, br))
        new_bl = jnp.where(both, 0.0, jnp.where(da > 0.0, bl, -2.0 * br))
        return (jnp.where(q <= 0.0, 0.0, jnp.where(change, new_bl, bl)),
                jnp.where(q <= 0.0, 0.0, jnp.where(change, new_br, br)))
    opposite = bl * br < 0.0
    da = bl - br
    square = da**2
    a6da = 3.0 * (bl + br) * da
    new_br = jnp.where(a6da < -square, -2.0 * bl, br)
    new_bl = jnp.where(a6da > square, -2.0 * br, bl)
    return jnp.where(opposite, new_bl, 0.0), jnp.where(opposite, new_br, 0.0)


def _boundary_mean(q, spacing, left, n):
    if left:
        a = ((2.0 * _v(spacing, 0) + _v(spacing, -1)) * _v(q, 0) - _v(spacing, 0) * _v(q, -1)) / (_v(spacing, -1) + _v(spacing, 0))
        b = ((2.0 * _v(spacing, 1) + _v(spacing, 2)) * _v(q, 1) - _v(spacing, 1) * _v(q, 2)) / (_v(spacing, 1) + _v(spacing, 2))
    else:
        a = ((2.0 * _v(spacing, n) + _v(spacing, n - 1)) * _v(q, n) - _v(spacing, n) * _v(q, n - 1)) / (_v(spacing, n - 1) + _v(spacing, n))
        b = ((2.0 * _v(spacing, n + 1) + _v(spacing, n + 2)) * _v(q, n + 1) - _v(spacing, n + 1) * _v(q, n + 2)) / (_v(spacing, n + 1) + _v(spacing, n + 2))
    return 0.5 * (a + b)


def _advect(q, c, spacing, order, nested, grid_type, lim_fac):
    n = c.shape[0] - 1
    edge = not nested and grid_type < 3
    if order < 7:
        al = jnp.zeros_like(q)
        first = 3 if edge else 0
        last = n - 1 if edge else n + 2
        p1, p2 = _r(q, 7.0 / 12.0), _r(q, -1.0 / 12.0)
        for i in range(first, last + 1):
            al = _put(al, i, p1 * (_v(q, i - 1) + _v(q, i)) + p2 * (_v(q, i - 2) + _v(q, i + 1)))
        if edge:
            c1, c2, c3 = _r(q, -2.0 / 14.0), _r(q, 11.0 / 14.0), _r(q, 5.0 / 14.0)
            al = _put(al, 0, c1 * _v(q, -2) + c2 * _v(q, -1) + c3 * _v(q, 0))
            al = _put(al, 1, _boundary_mean(q, spacing, True, n))
            al = _put(al, 2, c3 * _v(q, 1) + c2 * _v(q, 2) + c1 * _v(q, 3))
            al = _put(al, n, c1 * _v(q, n - 2) + c2 * _v(q, n - 1) + c3 * _v(q, n))
            al = _put(al, n + 1, _boundary_mean(q, spacing, False, n))
            al = _put(al, n + 2, c3 * _v(q, n + 1) + c2 * _v(q, n + 2) + c1 * _v(q, n + 3))
        if order < 0:
            al = al.at[2:n + 5].set(jnp.maximum(0.0, al[2:n + 5]))
        if abs(order) == 2:
            qp, qm = q[2:n + 3], q[3:n + 4]
            fp = qp + (1.0 - c) * (al[3:n + 4] - qp - c * (al[2:n + 3] + al[3:n + 4] - (qp + qp)))
            fm = qm + (1.0 + c) * (al[3:n + 4] - qm + c * (al[3:n + 4] + al[4:n + 5] - (qm + qm)))
            return jnp.where(c > 0.0, fp, fm)
        bl = al[2:n + 4] - q[2:n + 4]
        br = al[3:n + 5] - q[2:n + 4]
        b0 = bl + br
        diff = bl - br
        magnitude = abs(order)
        if magnitude == 1:
            smooth = jnp.abs(lim_fac * b0) < jnp.abs(diff)
        elif magnitude in (3, 4):
            sm5 = jnp.abs(b0) < jnp.abs(diff)
            sm6 = 3.0 * jnp.abs(b0) < jnp.abs(diff)
        elif order in (5, -5):
            smooth = bl * br < 0.0
            if order == -5:
                da = br - bl
                a4 = -3.0 * b0
                inside = jnp.abs(da) < -a4
                safe = jnp.where(inside, a4, 1.0)
                fmin = q[2:n + 4] + 0.25 / safe * da**2 + a4 * _r(q, 1.0 / 12.0)
                change = inside & (fmin < 0.0)
                new_br = jnp.where(smooth, jnp.where(da > 0.0, -2.0 * bl, br), 0.0)
                new_bl = jnp.where(smooth, jnp.where(da > 0.0, bl, -2.0 * br), 0.0)
                new_b0 = jnp.where(smooth, jnp.where(da > 0.0, -bl, -br), 0.0)
                bl = jnp.where(change, new_bl, bl)
                br = jnp.where(change, new_br, br)
                b0 = jnp.where(change, new_b0, b0)
        else:
            smooth = 3.0 * jnp.abs(b0) < jnp.abs(diff)
            if edge:
                extrema = bl * br < 0.0
                smooth = smooth.at[0:2].set(extrema[0:2])
                smooth = smooth.at[n:n + 2].set(extrema[n:n + 2])
        positive = c > 0.0
        base = jnp.where(positive, q[2:n + 3], q[3:n + 4])
        correction = jnp.where(positive, (1.0 - c) * (br[:-1] - c * b0[:-1]), (1.0 + c) * (bl[1:] + c * b0[1:]))
        if magnitude == 3:
            selected = jnp.where(positive, sm5[:-1] | sm6[1:], sm6[:-1] | sm5[1:])
        elif magnitude == 4:
            selected = (sm5[:-1] & sm5[1:]) | sm6[:-1] | sm6[1:]
        else:
            selected = smooth[:-1] | smooth[1:]
        return jnp.where(selected, base + correction, base)

    dm = jnp.zeros_like(q)
    for i in range(-1, n + 3):
        x = 0.25 * (_v(q, i + 1) - _v(q, i - 1))
        lo = jnp.minimum(jnp.minimum(_v(q, i - 1), _v(q, i)), _v(q, i + 1))
        hi = jnp.maximum(jnp.maximum(_v(q, i - 1), _v(q, i)), _v(q, i + 1))
        value = jnp.copysign(jnp.minimum(jnp.minimum(jnp.abs(x), hi - _v(q, i)), _v(q, i) - lo), x)
        dm = _put(dm, i, value)
    first = 3 if edge else 0
    last = n - 2 if edge else n + 1
    al = jnp.zeros_like(q)
    r3 = _r(q, 1.0 / 3.0)
    for i in range(first, last + 2):
        al = _put(al, i, 0.5 * (_v(q, i - 1) + _v(q, i)) + r3 * (_v(dm, i - 1) - _v(dm, i)))
    bl, br, dq = jnp.zeros_like(q), jnp.zeros_like(q), jnp.zeros_like(q)
    if order == 10:
        for i in range(first - 2, last + 2):
            dq = _put(dq, i, 2.0 * (_v(q, i + 1) - _v(q, i)))
    for i in range(first, last + 1):
        left = _v(al, i) - _v(q, i)
        right = _v(al, i + 1) - _v(q, i)
        if order in (8, 11):
            x = (2.0 if order == 8 else _r(q, 1.5)) * _v(dm, i)
            left = -jnp.copysign(jnp.minimum(jnp.abs(x), jnp.abs(left)), x)
            right = jnp.copysign(jnp.minimum(jnp.abs(x), jnp.abs(right)), x)
        elif order == 10:
            quiet = jnp.abs(_v(dm, i - 1)) + jnp.abs(_v(dm, i)) + jnp.abs(_v(dm, i + 1)) < _r(q, 1.0e-25)
            active = jnp.abs(3.0 * (left + right)) > jnp.abs(left - right)
            p2 = _v(dq, i - 1)
            l2 = p2 - 0.75 * _v(dq, i - 2)
            p1 = -_v(dq, i)
            l1 = p1 + 0.75 * _v(dq, i + 1)
            clipped_right = jnp.minimum(jnp.maximum(jnp.maximum(0.0, p2), l2), jnp.maximum(right, jnp.minimum(jnp.minimum(0.0, p2), l2)))
            clipped_left = jnp.minimum(jnp.maximum(jnp.maximum(0.0, p1), l1), jnp.maximum(left, jnp.minimum(jnp.minimum(0.0, p1), l1)))
            left = jnp.where(quiet, 0.0, jnp.where(active, clipped_left, left))
            right = jnp.where(quiet, 0.0, jnp.where(active, clipped_right, right))
        elif order in (7, 12):
            a4 = -3.0 * (left + right)
            da = right - left
            inside = jnp.abs(da) < -a4
            safe = jnp.where(inside, a4, 1.0)
            change = inside & (_v(q, i) + 0.25 / safe * da**2 + a4 * _r(q, 1.0 / 12.0) < 0.0)
            both = right * left > 0.0
            new_right = jnp.where(both, 0.0, jnp.where(da > 0.0, -2.0 * left, right))
            new_left = jnp.where(both, 0.0, jnp.where(da > 0.0, left, -2.0 * right))
            left = jnp.where(change, new_left, left)
            right = jnp.where(change, new_right, right)
        bl = _put(bl, i, left)
        br = _put(br, i, right)
    if order in (9, 13):
        sl = slice(first + 2, last + 3)
        new_bl, new_br = _pert(q[sl], bl[sl], br[sl], True)
        bl, br = bl.at[sl].set(new_bl), br.at[sl].set(new_br)
    if edge:
        s11, s14, s15 = _r(q, 11.0 / 14.0), _r(q, 4.0 / 7.0), _r(q, 3.0 / 14.0)
        mean = _boundary_mean(q, spacing, True, n)
        mean = jnp.maximum(mean, jnp.minimum(jnp.minimum(_v(q, -1), _v(q, 0)), jnp.minimum(_v(q, 1), _v(q, 2))))
        mean = jnp.minimum(mean, jnp.maximum(jnp.maximum(_v(q, -1), _v(q, 0)), jnp.maximum(_v(q, 1), _v(q, 2))))
        x = s15 * _v(q, 1) + s11 * _v(q, 2) - s14 * _v(dm, 2)
        bl = _put(bl, 0, s14 * _v(dm, -1) + s11 * (_v(q, -1) - _v(q, 0)))
        br = _put(br, 0, mean - _v(q, 0))
        bl = _put(bl, 1, mean - _v(q, 1))
        br = _put(br, 1, x - _v(q, 1))
        bl = _put(bl, 2, x - _v(q, 2))
        br = _put(br, 2, _v(al, 3) - _v(q, 2))
        new_bl, new_br = _pert(q[2:5], bl[2:5], br[2:5], False)
        bl, br = bl.at[2:5].set(new_bl), br.at[2:5].set(new_br)
        x = s15 * _v(q, n) + s11 * _v(q, n - 1) + s14 * _v(dm, n - 1)
        bl = _put(bl, n - 1, _v(al, n - 1) - _v(q, n - 1))
        br = _put(br, n - 1, x - _v(q, n - 1))
        bl = _put(bl, n, x - _v(q, n))
        mean = _boundary_mean(q, spacing, False, n)
        mean = jnp.maximum(mean, jnp.minimum(jnp.minimum(_v(q, n - 1), _v(q, n)), jnp.minimum(_v(q, n + 1), _v(q, n + 2))))
        mean = jnp.minimum(mean, jnp.maximum(jnp.maximum(_v(q, n - 1), _v(q, n)), jnp.maximum(_v(q, n + 1), _v(q, n + 2))))
        br = _put(br, n, mean - _v(q, n))
        bl = _put(bl, n + 1, mean - _v(q, n + 1))
        br = _put(br, n + 1, s11 * (_v(q, n + 2) - _v(q, n + 1)) - s14 * _v(dm, n + 2))
        sl = slice(n + 1, n + 4)
        new_bl, new_br = _pert(q[sl], bl[sl], br[sl], False)
        bl, br = bl.at[sl].set(new_bl), br.at[sl].set(new_br)
    left_bl, left_br = bl[2:n + 3], br[2:n + 3]
    right_bl, right_br = bl[3:n + 4], br[3:n + 4]
    positive = c > 0.0
    base = jnp.where(positive, q[2:n + 3], q[3:n + 4])
    correction = jnp.where(positive, (1.0 - c) * (left_br - c * (left_bl + left_br)), (1.0 + c) * (right_bl + c * (right_bl + right_br)))
    if order == 7:
        smooth = bl[2:n + 4] * br[2:n + 4] < 0.0
        return jnp.where(smooth[:-1] | smooth[1:], base + correction, base)
    return base + correction


def checked_compute(q, c, spacing, *, axis, order, nested, grid_type, lim_fac):
    if axis not in (0, 1):
        raise ValueError('axis must be 0 or 1')
    if order not in tuple(range(1, 14)) + tuple(range(-6, 0)):
        raise ValueError('unsupported order')
    if grid_type not in (0, 3):
        raise ValueError('grid_type must be 0 or 3')
    cpu = jax.devices('cpu')[0]
    with jax.default_device(cpu):
        q = jax.device_put(jnp.asarray(q), cpu)
        c = jax.device_put(jnp.asarray(c), cpu)
        spacing = jax.device_put(jnp.asarray(spacing), cpu)
        if q.ndim != 2 or c.ndim != 2 or spacing.ndim != 2:
            raise ValueError('inputs must be two-dimensional')
        if q.dtype not in (jnp.float32, jnp.float64) or c.dtype != q.dtype or spacing.dtype != q.dtype:
            raise TypeError('inputs must share float32 or float64 dtype')
        if axis == 1:
            q, c, spacing = q.T, c.T, spacing.T
        if q.shape != spacing.shape or q.shape[0] != c.shape[0] + 5 or q.shape[1] != c.shape[1] or c.shape[0] < 7:
            raise ValueError('expected normalized full tile with n >= 6')
        if bool(jnp.any(~jnp.isfinite(c))) or bool(jnp.any(~jnp.isfinite(spacing))):
            raise ValueError('Courant numbers and spacing must be finite')
        if bool(jnp.any(jnp.abs(c) > 1.0)) or bool(jnp.any(spacing <= 0.0)):
            raise ValueError('Courant numbers and spacing out of range')
        result = _advect(q, c, spacing, order, bool(nested), grid_type, jnp.asarray(lim_fac, dtype=q.dtype))
        return result if axis == 0 else result.T
