# FV3 tp_core_mod translation. Original FV3 source is distributed under LGPL-3.0-or-later.
import jax
import jax.numpy as jnp


def _sign(a, b):
    return jnp.where(b < 0, -jnp.abs(a), jnp.abs(a))


def _min3(a, b, c):
    return jnp.minimum(a, jnp.minimum(b, c))


def _max3(a, b, c):
    return jnp.maximum(a, jnp.maximum(b, c))


def _pert(q, left, right, positive):
    if positive:
        a4 = -3 * (right + left)
        delta = right - left
        interior = jnp.abs(delta) < -a4
        safe_a4 = jnp.where(interior, a4, 1)
        fmin = q + 0.25 / safe_a4 * delta**2 + a4 / 12
        change = interior & (fmin < 0)
        both = (right > 0) & (left > 0)
        new_right = jnp.where(both, 0, jnp.where(delta > 0, -2 * left, right))
        new_left = jnp.where(both, 0, jnp.where(delta > 0, left, -2 * right))
        return (jnp.where(q <= 0, 0, jnp.where(change, new_left, left)),
                jnp.where(q <= 0, 0, jnp.where(change, new_right, right)))
    delta = left - right
    a6delta = 3 * (left + right) * delta
    opposing = left * right < 0
    return (jnp.where(opposing, jnp.where(a6delta > delta**2, -2 * right, left), 0),
            jnp.where(opposing, jnp.where(a6delta < -delta**2, -2 * left, right), 0))


def _compute(qarr, carr, spacing, order, nested, grid_type, lim_fac):
    n = carr.shape[0] - 1
    m = carr.shape[1]
    zero = jnp.zeros((m,), dtype=qarr.dtype)
    q = [qarr[k] for k in range(n + 6)]
    d = [spacing[k] for k in range(n + 6)]
    def Q(i):
        return q[i + 2]
    def D(i):
        return d[i + 2]
    al = [zero] * (n + 6)
    bl = [zero] * (n + 6)
    br = [zero] * (n + 6)
    dm = [zero] * (n + 6)
    regular = not nested and grid_type < 3
    first = 3 if regular else 0
    last = n - 3 if regular else n + 1
    if order < 7:
        end = n - 2 if regular else n + 2
        for i in range(first, end + 1):
            al[i + 2] = (7 / 12) * (Q(i - 1) + Q(i)) - (1 / 12) * (Q(i - 2) + Q(i + 1))
        if regular:
            al[2] = (-2 / 14) * Q(-2) + (11 / 14) * Q(-1) + (5 / 14) * Q(0)
            al[3] = 0.5 * (((2 * D(0) + D(-1)) * Q(0) - D(0) * Q(-1)) / (D(-1) + D(0)) + ((2 * D(1) + D(2)) * Q(1) - D(1) * Q(2)) / (D(1) + D(2)))
            al[4] = (5 / 14) * Q(1) + (11 / 14) * Q(2) - (2 / 14) * Q(3)
            al[n + 1] = (-2 / 14) * Q(n - 3) + (11 / 14) * Q(n - 2) + (5 / 14) * Q(n - 1)
            al[n + 2] = 0.5 * (((2 * D(n - 1) + D(n - 2)) * Q(n - 1) - D(n - 1) * Q(n - 2)) / (D(n - 2) + D(n - 1)) + ((2 * D(n) + D(n + 1)) * Q(n) - D(n) * Q(n + 1)) / (D(n) + D(n + 1)))
            al[n + 3] = (5 / 14) * Q(n) + (11 / 14) * Q(n + 1) - (2 / 14) * Q(n + 2)
        if order < 0:
            for i in range(0, n + 3):
                al[i + 2] = jnp.maximum(0, al[i + 2])
        if abs(order) == 2:
            out = []
            for i in range(1, n + 2):
                c = carr[i - 1]
                qp = Q(i - 1)
                qn = Q(i)
                pos = qp + (1 - c) * (al[i + 2] - qp - c * (al[i + 1] + al[i + 2] - 2 * qp))
                neg = qn + (1 + c) * (al[i + 2] - qn + c * (al[i + 2] + al[i + 3] - 2 * qn))
                out.append(jnp.where(c > 0, pos, neg))
            return jnp.stack(out)
        b0 = [zero] * (n + 6)
        smt5 = [jnp.zeros((m,), dtype=bool)] * (n + 6)
        smt6 = [jnp.zeros((m,), dtype=bool)] * (n + 6)
        for i in range(0, n + 2):
            left = al[i + 2] - Q(i)
            right = al[i + 3] - Q(i)
            total = left + right
            if order == -5:
                delta = right - left
                a4 = -3 * total
                interior = jnp.abs(delta) < -a4
                safe = jnp.where(interior, a4, 1)
                change = interior & (Q(i) + 0.25 / safe * delta**2 + a4 / 12 < 0)
                opposing = left * right < 0
                right_new = jnp.where(opposing, jnp.where(delta > 0, -2 * left, right), 0)
                left_new = jnp.where(opposing, jnp.where(delta > 0, left, -2 * right), 0)
                left = jnp.where(change, left_new, left)
                right = jnp.where(change, right_new, right)
                total = left + right
            bl[i + 2], br[i + 2], b0[i + 2] = left, right, total
            if abs(order) == 1:
                smt5[i + 2] = jnp.abs(lim_fac * total) < jnp.abs(left - right)
            elif abs(order) in (3, 4):
                smt5[i + 2] = jnp.abs(total) < jnp.abs(left - right)
                smt6[i + 2] = 3 * jnp.abs(total) < jnp.abs(left - right)
            elif order in (5, -5):
                smt5[i + 2] = left * right < 0
            else:
                smt5[i + 2] = 3 * jnp.abs(total) < jnp.abs(left - right)
        if regular and abs(order) == 6:
            for i in (0, 1, n - 1, n):
                smt5[i + 2] = bl[i + 2] * br[i + 2] < 0
        out = []
        for i in range(1, n + 2):
            c = carr[i - 1]
            pos = (1 - c) * (br[i + 1] - c * b0[i + 1])
            neg = (1 + c) * (bl[i + 2] + c * b0[i + 2])
            upstream = jnp.where(c > 0, Q(i - 1), Q(i))
            correction = jnp.where(c > 0, pos, neg)
            if abs(order) == 3:
                use = jnp.where(c > 0, smt5[i + 1] | smt6[i + 2], smt6[i + 1] | smt5[i + 2])
            elif abs(order) == 4:
                use = (smt5[i + 1] & smt5[i + 2]) | smt6[i + 1] | smt6[i + 2]
            else:
                use = smt5[i + 1] | smt5[i + 2]
            out.append(upstream + jnp.where(use, correction, 0))
        return jnp.stack(out)
    for i in range(-1, n + 3):
        slope = 0.25 * (Q(i + 1) - Q(i - 1))
        upper = _max3(Q(i - 1), Q(i), Q(i + 1)) - Q(i)
        lower = Q(i) - _min3(Q(i - 1), Q(i), Q(i + 1))
        dm[i + 2] = _sign(_min3(jnp.abs(slope), upper, lower), slope)
    for i in range(first, last + 2):
        al[i + 2] = 0.5 * (Q(i - 1) + Q(i)) + (dm[i + 1] - dm[i + 2]) / 3
    if order == 10:
        dq = [zero] * (n + 6)
        for i in range(first - 2, last + 2):
            dq[i + 2] = 2 * (Q(i + 1) - Q(i))
    for i in range(first, last + 1):
        left = al[i + 2] - Q(i)
        right = al[i + 3] - Q(i)
        if order in (8, 11):
            factor = 2 if order == 8 else 1.5
            slope = factor * dm[i + 2]
            left = -_sign(jnp.minimum(jnp.abs(slope), jnp.abs(left)), slope)
            right = _sign(jnp.minimum(jnp.abs(slope), jnp.abs(right)), slope)
        elif order == 10:
            flat = jnp.abs(dm[i + 1]) + jnp.abs(dm[i + 2]) + jnp.abs(dm[i + 3]) < 1e-25
            curved = jnp.abs(3 * (left + right)) > jnp.abs(left - right)
            pmp2 = dq[i + 1]
            lac2 = pmp2 - 0.75 * dq[i]
            new_right = jnp.minimum(_max3(0, pmp2, lac2), jnp.maximum(right, _min3(0, pmp2, lac2)))
            pmp1 = -dq[i + 2]
            lac1 = pmp1 + 0.75 * dq[i + 3]
            new_left = jnp.minimum(_max3(0, pmp1, lac1), jnp.maximum(left, _min3(0, pmp1, lac1)))
            left = jnp.where(flat, 0, jnp.where(curved, new_left, left))
            right = jnp.where(flat, 0, jnp.where(curved, new_right, right))
        elif order in (7, 12):
            a4 = -3 * (left + right)
            delta = right - left
            interior = jnp.abs(delta) < -a4
            safe = jnp.where(interior, a4, 1)
            change = interior & (Q(i) + 0.25 / safe * delta**2 + a4 / 12 < 0)
            both = left * right > 0
            new_right = jnp.where(both, 0, jnp.where(delta > 0, -2 * left, right))
            new_left = jnp.where(both, 0, jnp.where(delta > 0, left, -2 * right))
            left = jnp.where(change, new_left, left)
            right = jnp.where(change, new_right, right)
        if order in (9, 13):
            left, right = _pert(Q(i), left, right, True)
        bl[i + 2], br[i + 2] = left, right
    if regular:
        bl[2] = (4 / 7) * dm[1] + (11 / 14) * (Q(-1) - Q(0))
        xt = 0.5 * (((2 * D(0) + D(-1)) * Q(0) - D(0) * Q(-1)) / (D(-1) + D(0)) + ((2 * D(1) + D(2)) * Q(1) - D(1) * Q(2)) / (D(1) + D(2)))
        xt = jnp.maximum(xt, jnp.minimum(jnp.minimum(Q(-1), Q(0)), jnp.minimum(Q(1), Q(2))))
        xt = jnp.minimum(xt, jnp.maximum(jnp.maximum(Q(-1), Q(0)), jnp.maximum(Q(1), Q(2))))
        br[2], bl[3] = xt - Q(0), xt - Q(1)
        xt = (3 / 14) * Q(1) + (11 / 14) * Q(2) - (4 / 7) * dm[4]
        br[3], bl[4] = xt - Q(1), xt - Q(2)
        br[4] = al[5] - Q(2)
        for i in (0, 1, 2):
            bl[i + 2], br[i + 2] = _pert(Q(i), bl[i + 2], br[i + 2], False)
        bl[n] = al[n] - Q(n - 2)
        xt = (3 / 14) * Q(n - 1) + (11 / 14) * Q(n - 2) + (4 / 7) * dm[n]
        br[n], bl[n + 1] = xt - Q(n - 2), xt - Q(n - 1)
        xt = 0.5 * (((2 * D(n - 1) + D(n - 2)) * Q(n - 1) - D(n - 1) * Q(n - 2)) / (D(n - 2) + D(n - 1)) + ((2 * D(n) + D(n + 1)) * Q(n) - D(n) * Q(n + 1)) / (D(n) + D(n + 1)))
        xt = jnp.maximum(xt, jnp.minimum(jnp.minimum(Q(n - 2), Q(n - 1)), jnp.minimum(Q(n), Q(n + 1))))
        xt = jnp.minimum(xt, jnp.maximum(jnp.maximum(Q(n - 2), Q(n - 1)), jnp.maximum(Q(n), Q(n + 1))))
        br[n + 1], bl[n + 2] = xt - Q(n - 1), xt - Q(n)
        br[n + 2] = (11 / 14) * (Q(n + 1) - Q(n)) - (4 / 7) * dm[n + 3]
        for i in (n - 2, n - 1, n):
            bl[i + 2], br[i + 2] = _pert(Q(i), bl[i + 2], br[i + 2], False)
    out = []
    for i in range(1, n + 2):
        c = carr[i - 1]
        left = bl[i + 1]
        right = br[i + 1]
        pos = Q(i - 1) + (1 - c) * (right - c * (left + right))
        left = bl[i + 2]
        right = br[i + 2]
        neg = Q(i) + (1 + c) * (left + c * (left + right))
        if order == 7:
            use = (bl[i + 1] * br[i + 1] < 0) | (bl[i + 2] * br[i + 2] < 0)
            base = jnp.where(c > 0, Q(i - 1), Q(i))
            correction = jnp.where(c > 0, pos - Q(i - 1), neg - Q(i))
            out.append(base + jnp.where(use, correction, 0))
        else:
            out.append(jnp.where(c > 0, pos, neg))
    return jnp.stack(out)


def checked_compute(q, c, spacing, *, axis, order, nested, grid_type, lim_fac):
    if axis not in (0, 1):
        raise ValueError('axis must be 0 or 1')
    if order not in tuple(range(1, 14)) + tuple(range(-6, 0)):
        raise ValueError('unsupported order')
    if grid_type not in (0, 3):
        raise ValueError('grid_type must be 0 or 3')
    cpu = jax.devices('cpu')[0]
    q = jax.device_put(jnp.asarray(q), cpu)
    c = jax.device_put(jnp.asarray(c), cpu)
    spacing = jax.device_put(jnp.asarray(spacing), cpu)
    if q.ndim != 2 or c.ndim != 2 or spacing.shape != q.shape:
        raise ValueError('q, c, and spacing must be two-dimensional with matching q and spacing shapes')
    if q.dtype not in (jnp.float32, jnp.float64) or c.dtype != q.dtype or spacing.dtype != q.dtype:
        raise TypeError('q, c, and spacing must share float32 or float64 dtype')
    if axis == 1:
        q, c, spacing = q.T, c.T, spacing.T
    if c.shape[0] < 7 or q.shape[0] != c.shape[0] + 5 or q.shape[1] != c.shape[1]:
        raise ValueError('expected n >= 6, q axis length n+6, and c axis length n+1')
    if bool(jnp.any(jnp.abs(c) > 1)) or bool(jnp.any(spacing <= 0)):
        raise ValueError('require |c| <= 1 and positive spacing')
    result = _compute(q, c, spacing, int(order), bool(nested), int(grid_type), lim_fac)
    return result if axis == 0 else result.T
