# SPDX-License-Identifier: LGPL-3.0-or-later
# Derived from FV3 tp_core_mod (FV3 dynamical core). Original copyright and
# LGPL notice are retained in the supplied source provenance.
"""JAX translation of the xppm and yppm reconstruction kernels in FV3 tp_core_mod.

The public interface uses a full normalized tile. Coordinates along the
reconstruction axis are q[-2:n+3], spacing[-2:n+3], and c[1:n+1].
"""

import numpy as np
import jax.numpy as jnp


def _pert_ppm(a0, al, ar, iv, R):
    """The two constraints of the Fortran pert_ppm routine, elementwise."""
    zero = R(0)
    two = R(2)
    three = R(3)
    if iv == 0:
        a4 = -three * (ar + al)
        da1 = ar - al
        interior = jnp.abs(da1) < -a4
        fmin = a0 + (R(0.25) / a4) * (da1 ** 2) + a4 * (R(1) / R(12))
        repair = (a0 > zero) & interior & (fmin < zero)
        both = (ar > zero) & (al > zero)
        new_ar = jnp.where(both, zero, jnp.where(da1 > zero, -two * al, ar))
        new_al = jnp.where(both, zero, jnp.where(da1 > zero, al, -two * ar))
        return (jnp.where(a0 <= zero, zero, jnp.where(repair, new_al, al)),
                jnp.where(a0 <= zero, zero, jnp.where(repair, new_ar, ar)))
    opposite = al * ar < zero
    da1 = al - ar
    da2 = da1 ** 2
    a6da = three * (al + ar) * da1
    new_ar = jnp.where(a6da < -da2, -two * al, ar)
    new_al = jnp.where(a6da > da2, -two * ar, al)
    return jnp.where(opposite, new_al, zero), jnp.where(opposite, new_ar, zero)


def _axis0(q, c, spacing, order, nested, grid_type, lim_fac):
    """Reconstruct with the Fortran reconstruction coordinate in axis zero."""
    n = c.shape[0] - 1
    m = c.shape[1]
    dtype = q.dtype

    def R(x):
        return jnp.asarray(x, dtype=dtype)

    def S(a, b):
        return slice(a + 2, b + 3)

    def G(a, b):
        return q[S(a, b)]

    def D(a, b):
        return spacing[S(a, b)]

    def get(a, k):
        return a[k + 2]

    def put(a, k, value):
        return a.at[k + 2].set(value)

    def span(a, first, last, value):
        return a.at[S(first, last)].set(value)

    zero, one, two, three = R(0), R(1), R(2), R(3)
    half = R(0.5)
    quarter = R(0.25)
    r3 = one / three
    r12 = one / R(12)
    p1, p2 = R(7) / R(12), -one / R(12)
    c1, c2, c3 = -two / R(14), R(11) / R(14), R(5) / R(14)
    s11, s14, s15 = R(11) / R(14), R(4) / R(7), R(3) / R(14)
    edge = (not nested) and grid_type < 3
    is1 = 3 if edge else 0
    ie3 = n - 1 if edge else n + 2
    ie1 = n - 2 if edge else n + 1
    al = jnp.zeros_like(q)
    bl = jnp.zeros_like(q)
    br = jnp.zeros_like(q)

    if order < 7:
        al = span(al, is1, ie3,
                  p1 * (G(is1 - 1, ie3 - 1) + G(is1, ie3))
                  + p2 * (G(is1 - 2, ie3 - 2) + G(is1 + 1, ie3 + 1)))
        if edge:
            al = put(al, 0, c1 * G(-2, -2)[0] + c2 * G(-1, -1)[0] + c3 * G(0, 0)[0])
            left = ((two * D(0, 0)[0] + D(-1, -1)[0]) * G(0, 0)[0]
                    - D(0, 0)[0] * G(-1, -1)[0]) / (D(-1, -1)[0] + D(0, 0)[0])
            right = ((two * D(1, 1)[0] + D(2, 2)[0]) * G(1, 1)[0]
                     - D(1, 1)[0] * G(2, 2)[0]) / (D(1, 1)[0] + D(2, 2)[0])
            al = put(al, 1, half * (left + right))
            al = put(al, 2, c3 * G(1, 1)[0] + c2 * G(2, 2)[0] + c1 * G(3, 3)[0])
            al = put(al, n, c1 * G(n - 2, n - 2)[0]
                     + c2 * G(n - 1, n - 1)[0] + c3 * G(n, n)[0])
            left = ((two * D(n, n)[0] + D(n - 1, n - 1)[0]) * G(n, n)[0]
                    - D(n, n)[0] * G(n - 1, n - 1)[0]) / (D(n - 1, n - 1)[0] + D(n, n)[0])
            right = ((two * D(n + 1, n + 1)[0] + D(n + 2, n + 2)[0]) * G(n + 1, n + 1)[0]
                     - D(n + 1, n + 1)[0] * G(n + 2, n + 2)[0]) / (D(n + 1, n + 1)[0] + D(n + 2, n + 2)[0])
            al = put(al, n + 1, half * (left + right))
            al = put(al, n + 2, c3 * G(n + 1, n + 1)[0]
                     + c2 * G(n + 2, n + 2)[0] + c1 * G(n + 3, n + 3)[0])
        if order < 0:
            al = span(al, 0, n + 2, jnp.maximum(zero, al[S(0, n + 2)]))

        mord = abs(order)
        if mord == 2:
            left_q = G(0, n)
            right_q = G(1, n + 1)
            pos = left_q + (one - c) * (al[S(1, n + 1)] - left_q
                  - c * (al[S(0, n)] + al[S(1, n + 1)] - (left_q + left_q)))
            neg = right_q + (one + c) * (al[S(1, n + 1)] - right_q
                  + c * (al[S(1, n + 1)] + al[S(2, n + 2)] - (right_q + right_q)))
            return jnp.where(c > zero, pos, neg)

        bl = span(bl, 0, n + 1, al[S(0, n + 1)] - G(0, n + 1))
        br = span(br, 0, n + 1, al[S(1, n + 2)] - G(0, n + 1))
        b = bl[S(0, n + 1)]
        r = br[S(0, n + 1)]
        b0 = jnp.zeros_like(q)
        b0 = span(b0, 0, n + 1, b + r)
        smt = jnp.zeros(q.shape, dtype=bool)

        if mord == 1:
            smt = span(smt, 0, n + 1,
                       jnp.abs(R(lim_fac) * (b + r)) < jnp.abs(b - r))
        elif mord in (3, 4):
            smt = span(smt, 0, n + 1, jnp.abs(b + r) < jnp.abs(b - r))
            smt6 = jnp.zeros(q.shape, dtype=bool)
            smt6 = span(smt6, 0, n + 1,
                        three * jnp.abs(b + r) < jnp.abs(b - r))
        elif order == 5:
            smt = span(smt, 0, n + 1, b * r < zero)
        elif order == -5:
            smt = span(smt, 0, n + 1, b * r < zero)
            da1 = r - b
            a4 = -three * (b + r)
            fmin = G(0, n + 1) + (quarter / a4) * (da1 ** 2) + a4 * r12
            repair = (jnp.abs(da1) < -a4) & (fmin < zero)
            new_br = jnp.where(~smt[S(0, n + 1)], zero,
                               jnp.where(da1 > zero, -two * b, r))
            new_bl = jnp.where(~smt[S(0, n + 1)], zero,
                               jnp.where(da1 > zero, b, -two * r))
            b = jnp.where(repair, new_bl, b)
            r = jnp.where(repair, new_br, r)
            bl = span(bl, 0, n + 1, b)
            br = span(br, 0, n + 1, r)
            b0 = span(b0, 0, n + 1, b + r)
        else:
            smt = span(smt, 0, n + 1,
                       three * jnp.abs(b + r) < jnp.abs(b - r))
            if edge:
                for k in (0, 1, n, n + 1):
                    smt = put(smt, k, get(bl, k) * get(br, k) < zero)

        correction_pos = (one - c) * (br[S(0, n)] - c * b0[S(0, n)])
        correction_neg = (one + c) * (bl[S(1, n + 1)] + c * b0[S(1, n + 1)])
        base = jnp.where(c > zero, G(0, n), G(1, n + 1))
        correction = jnp.where(c > zero, correction_pos, correction_neg)
        if mord == 3:
            gate = jnp.where(c > zero,
                             smt[S(0, n)] | smt6[S(1, n + 1)],
                             smt6[S(0, n)] | smt[S(1, n + 1)])
        elif mord == 4:
            gate = ((smt[S(0, n)] & smt[S(1, n + 1)])
                    | smt6[S(0, n)] | smt6[S(1, n + 1)])
        else:
            gate = smt[S(0, n)] | smt[S(1, n + 1)]
        return jnp.where(gate, base + correction, base)

    dm = jnp.zeros_like(q)
    x = quarter * (G(0, n + 3) - G(-2, n + 1))
    qmid = G(-1, n + 2)
    qprev = G(-2, n + 1)
    qnext = G(0, n + 3)
    upper = jnp.maximum(jnp.maximum(qprev, qmid), qnext) - qmid
    lower = qmid - jnp.minimum(jnp.minimum(qprev, qmid), qnext)
    dm = span(dm, -1, n + 2,
              jnp.copysign(jnp.minimum(jnp.minimum(jnp.abs(x), upper), lower), x))
    al = span(al, is1, ie1 + 1,
              half * (G(is1 - 1, ie1) + G(is1, ie1 + 1))
              + r3 * (dm[S(is1 - 1, ie1)] - dm[S(is1, ie1 + 1)]))
    qcenter = G(is1, ie1)
    if order in (8, 11):
        fac = two if order == 8 else R(1.5)
        xt = fac * dm[S(is1, ie1)]
        bl = span(bl, is1, ie1,
                  -jnp.copysign(jnp.minimum(jnp.abs(xt),
                                              jnp.abs(al[S(is1, ie1)] - qcenter)), xt))
        br = span(br, is1, ie1,
                  jnp.copysign(jnp.minimum(jnp.abs(xt),
                                             jnp.abs(al[S(is1 + 1, ie1 + 1)] - qcenter)), xt))
    elif order == 10:
        dq = jnp.zeros_like(q)
        dq = span(dq, is1 - 2, ie1 + 1,
                  two * (G(is1 - 1, ie1 + 2) - G(is1 - 2, ie1 + 1)))
        b = al[S(is1, ie1)] - qcenter
        r = al[S(is1 + 1, ie1 + 1)] - qcenter
        flat = (jnp.abs(dm[S(is1 - 1, ie1 - 1)])
                + jnp.abs(dm[S(is1, ie1)])
                + jnp.abs(dm[S(is1 + 1, ie1 + 1)])) < R(1e-25)
        curved = jnp.abs(three * (b + r)) > jnp.abs(b - r)
        pmp2 = dq[S(is1 - 1, ie1 - 1)]
        lac2 = pmp2 - R(0.75) * dq[S(is1 - 2, ie1 - 2)]
        rlim = jnp.minimum(jnp.maximum(jnp.maximum(zero, pmp2), lac2),
                           jnp.maximum(r, jnp.minimum(jnp.minimum(zero, pmp2), lac2)))
        pmp1 = -dq[S(is1, ie1)]
        lac1 = pmp1 + R(0.75) * dq[S(is1 + 1, ie1 + 1)]
        blim = jnp.minimum(jnp.maximum(jnp.maximum(zero, pmp1), lac1),
                           jnp.maximum(b, jnp.minimum(jnp.minimum(zero, pmp1), lac1)))
        bl = span(bl, is1, ie1,
                  jnp.where(flat, zero, jnp.where(curved, blim, b)))
        br = span(br, is1, ie1,
                  jnp.where(flat, zero, jnp.where(curved, rlim, r)))
    else:
        b = al[S(is1, ie1)] - qcenter
        r = al[S(is1 + 1, ie1 + 1)] - qcenter
        if order in (7, 12):
            a4 = -three * (b + r)
            da1 = r - b
            ext5 = r * b > zero
            ext6 = jnp.abs(da1) < -a4
            fmin = qcenter + (quarter / a4) * (da1 ** 2) + a4 * r12
            repair = ext6 & (fmin < zero)
            new_r = jnp.where(ext5, zero,
                              jnp.where(da1 > zero, -two * b, r))
            new_b = jnp.where(ext5, zero,
                              jnp.where(da1 > zero, b, -two * r))
            b = jnp.where(repair, new_b, b)
            r = jnp.where(repair, new_r, r)
        bl = span(bl, is1, ie1, b)
        br = span(br, is1, ie1, r)
    if order in (9, 13):
        b, r = _pert_ppm(qcenter, bl[S(is1, ie1)], br[S(is1, ie1)], 0, R)
        bl = span(bl, is1, ie1, b)
        br = span(br, is1, ie1, r)

    if edge:
        bl = put(bl, 0, s14 * get(dm, -1) + s11 * (G(-1, -1)[0] - G(0, 0)[0]))
        left = ((two * D(0, 0)[0] + D(-1, -1)[0]) * G(0, 0)[0]
                - D(0, 0)[0] * G(-1, -1)[0]) / (D(-1, -1)[0] + D(0, 0)[0])
        right = ((two * D(1, 1)[0] + D(2, 2)[0]) * G(1, 1)[0]
                 - D(1, 1)[0] * G(2, 2)[0]) / (D(1, 1)[0] + D(2, 2)[0])
        xt = half * (left + right)
        xt = jnp.maximum(xt, jnp.min(G(-1, 2), axis=0))
        xt = jnp.minimum(xt, jnp.max(G(-1, 2), axis=0))
        br = put(br, 0, xt - G(0, 0)[0])
        bl = put(bl, 1, xt - G(1, 1)[0])
        xt = s15 * G(1, 1)[0] + s11 * G(2, 2)[0] - s14 * get(dm, 2)
        br = put(br, 1, xt - G(1, 1)[0])
        bl = put(bl, 2, xt - G(2, 2)[0])
        br = put(br, 2, get(al, 3) - G(2, 2)[0])
        b, r = _pert_ppm(G(0, 2), bl[S(0, 2)], br[S(0, 2)], 1, R)
        bl = span(bl, 0, 2, b)
        br = span(br, 0, 2, r)

        bl = put(bl, n - 1, get(al, n - 1) - G(n - 1, n - 1)[0])
        xt = s15 * G(n, n)[0] + s11 * G(n - 1, n - 1)[0] + s14 * get(dm, n - 1)
        br = put(br, n - 1, xt - G(n - 1, n - 1)[0])
        bl = put(bl, n, xt - G(n, n)[0])
        left = ((two * D(n, n)[0] + D(n - 1, n - 1)[0]) * G(n, n)[0]
                - D(n, n)[0] * G(n - 1, n - 1)[0]) / (D(n - 1, n - 1)[0] + D(n, n)[0])
        right = ((two * D(n + 1, n + 1)[0] + D(n + 2, n + 2)[0]) * G(n + 1, n + 1)[0]
                 - D(n + 1, n + 1)[0] * G(n + 2, n + 2)[0]) / (D(n + 1, n + 1)[0] + D(n + 2, n + 2)[0])
        xt = half * (left + right)
        xt = jnp.maximum(xt, jnp.min(G(n - 1, n + 2), axis=0))
        xt = jnp.minimum(xt, jnp.max(G(n - 1, n + 2), axis=0))
        br = put(br, n, xt - G(n, n)[0])
        bl = put(bl, n + 1, xt - G(n + 1, n + 1)[0])
        br = put(br, n + 1,
                 s11 * (G(n + 2, n + 2)[0] - G(n + 1, n + 1)[0])
                 - s14 * get(dm, n + 2))
        b, r = _pert_ppm(G(n - 1, n + 1), bl[S(n - 1, n + 1)],
                         br[S(n - 1, n + 1)], 1, R)
        bl = span(bl, n - 1, n + 1, b)
        br = span(br, n - 1, n + 1, r)

    if order == 7:
        b0 = bl + br
        gate = ((bl[S(0, n)] * br[S(0, n)] < zero)
                | (bl[S(1, n + 1)] * br[S(1, n + 1)] < zero))
        pos = G(0, n) + (one - c) * (br[S(0, n)] - c * b0[S(0, n)])
        neg = G(1, n + 1) + (one + c) * (bl[S(1, n + 1)] + c * b0[S(1, n + 1)])
        base = jnp.where(c > zero, G(0, n), G(1, n + 1))
        return jnp.where(gate, jnp.where(c > zero, pos, neg), base)
    pos = G(0, n) + (one - c) * (br[S(0, n)]
          - c * (bl[S(0, n)] + br[S(0, n)]))
    neg = G(1, n + 1) + (one + c) * (bl[S(1, n + 1)]
          + c * (bl[S(1, n + 1)] + br[S(1, n + 1)]))
    return jnp.where(c > zero, pos, neg)


def checked_compute(q, c, spacing, *, axis, order, nested, grid_type, lim_fac):
    """Return reconstructed face values as a JAX CPU array shaped like c.

    axis=0 selects xppm layout; axis=1 selects the transposed yppm layout.
    The other axis has m independent rows. The normalized tile represents
    physical cells 1:n, with three halo cells on each side.
    """
    qa = np.asarray(q)
    ca = np.asarray(c)
    da = np.asarray(spacing)
    if axis not in (0, 1):
        raise ValueError('axis must be 0 or 1')
    if order not in tuple(range(1, 14)) + tuple(range(-6, 0)):
        raise ValueError('unsupported order')
    if grid_type not in (0, 3):
        raise ValueError('grid_type must be 0 or 3')
    if qa.ndim != 2 or ca.ndim != 2 or da.shape != qa.shape:
        raise ValueError('q, c, and spacing must be two-dimensional; spacing must match q')
    if qa.dtype not in (np.dtype('float32'), np.dtype('float64')) or ca.dtype != qa.dtype or da.dtype != qa.dtype:
        raise TypeError('q, c, and spacing must share float32 or float64 dtype')
    if qa.shape[axis] != ca.shape[axis] + 5 or qa.shape[1 - axis] != ca.shape[1 - axis]:
        raise ValueError('expected n+6 q entries and n+1 c entries along axis')
    if ca.shape[axis] - 1 < 6:
        raise ValueError('n must be at least 6')
    if np.any(np.abs(ca) > 1) or np.any(da <= 0):
        raise ValueError('require |c| <= 1 and spacing > 0')
    qj, cj, dj = jnp.asarray(qa), jnp.asarray(ca), jnp.asarray(da)
    if axis == 1:
        qj, cj, dj = jnp.swapaxes(qj, 0, 1), jnp.swapaxes(cj, 0, 1), jnp.swapaxes(dj, 0, 1)
    result = _axis0(qj, cj, dj, order, bool(nested), int(grid_type), lim_fac)
    if axis == 1:
        result = jnp.swapaxes(result, 0, 1)
    return result