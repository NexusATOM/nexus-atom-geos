# Translated from FV3 tp_core_mod xppm/yppm and pert_ppm.
# Original source is part of the FV3 dynamical core and is distributed under
# the GNU Lesser General Public License, version 3 or later.

import jax.numpy as jnp


def _coef(value, dtype):
    return jnp.asarray(value, dtype=dtype)


def _sign(magnitude, direction):
    # Fortran SIGN uses the sign of its second argument, including zero.
    return jnp.where(direction < 0, -jnp.abs(magnitude), jnp.abs(magnitude))


def _pert(q, left, right, standard):
    if standard:
        opposite = left * right < 0
        difference = left - right
        square = difference * difference
        curvature = 3 * (left + right) * difference
        new_right = jnp.where(curvature < -square, -2 * left, right)
        new_left = jnp.where(curvature > square, -2 * right, left)
        return jnp.where(opposite, new_left, 0), jnp.where(opposite, new_right, 0)
    a4 = -3 * (right + left)
    difference = right - left
    interior = jnp.abs(difference) < -a4
    safe_a4 = jnp.where(interior, a4, 1)
    minimum = q + (0.25 / safe_a4) * difference**2 + a4 * (1.0 / 12.0)
    change = (q > 0) & interior & (minimum < 0)
    both_positive = (right > 0) & (left > 0)
    new_right = jnp.where(both_positive, 0, jnp.where(difference > 0, -2 * left, right))
    new_left = jnp.where(both_positive, 0, jnp.where(difference > 0, left, -2 * right))
    return jnp.where(q <= 0, 0, jnp.where(change, new_left, left)), jnp.where(q <= 0, 0, jnp.where(change, new_right, right))


def _reconstruct(q, c, spacing, order, nested, grid_type, lim_fac):
    # Axis zero is the Fortran reconstruction index. Physical cell k is at k+2.
    n = c.shape[0] - 1
    dtype = q.dtype
    z = jnp.zeros_like(q)
    al, bl, br, b0 = z, z, z, z
    smt5 = jnp.zeros(q.shape, dtype=bool)
    smt6 = smt5

    def Q(k):
        return q[k + 2]

    def D(k):
        return spacing[k + 2]

    def A(k):
        return al[k + 2]

    def L(k):
        return bl[k + 2]

    def R(k):
        return br[k + 2]

    def put(a, k, value):
        return a.at[k + 2].set(value)

    sphere_edge = (not nested) and grid_type < 3
    first = 3 if sphere_edge else 0
    last = n - 2 if sphere_edge else n + 1
    modulus = abs(order)
    p1 = _coef(7.0 / 12.0, dtype)
    p2 = _coef(-1.0 / 12.0, dtype)
    c1 = _coef(-2.0 / 14.0, dtype)
    c2 = _coef(11.0 / 14.0, dtype)
    c3 = _coef(5.0 / 14.0, dtype)
    s11 = _coef(11.0 / 14.0, dtype)
    s14 = _coef(4.0 / 7.0, dtype)
    s15 = _coef(3.0 / 14.0, dtype)
    r3 = _coef(1.0 / 3.0, dtype)
    r12 = _coef(1.0 / 12.0, dtype)

    def edge_mean(k):
        west = ((2 * D(k - 1) + D(k - 2)) * Q(k - 1) - D(k - 1) * Q(k - 2)) / (D(k - 2) + D(k - 1))
        east = ((2 * D(k) + D(k + 1)) * Q(k) - D(k) * Q(k + 1)) / (D(k) + D(k + 1))
        return 0.5 * (west + east)

    if order < 7:
        generic_last = n - 1 if sphere_edge else n + 2
        for k in range(first, generic_last + 1):
            al = put(al, k, p1 * (Q(k - 1) + Q(k)) + p2 * (Q(k - 2) + Q(k + 1)))
        if sphere_edge:
            al = put(al, 0, c1 * Q(-2) + c2 * Q(-1) + c3 * Q(0))
            al = put(al, 1, edge_mean(1))
            al = put(al, 2, c3 * Q(1) + c2 * Q(2) + c1 * Q(3))
            al = put(al, n, c1 * Q(n - 2) + c2 * Q(n - 1) + c3 * Q(n))
            al = put(al, n + 1, edge_mean(n + 1))
            al = put(al, n + 2, c3 * Q(n + 1) + c2 * Q(n + 2) + c1 * Q(n + 3))
        if order < 0:
            for k in range(0, n + 3):
                al = put(al, k, jnp.maximum(0, A(k)))

        if modulus == 2:
            faces = []
            for face in range(1, n + 2):
                x = c[face - 1]
                positive = Q(face - 1) + (1 - x) * (A(face) - Q(face - 1) - x * (A(face - 1) + A(face) - (Q(face - 1) + Q(face - 1))))
                negative = Q(face) + (1 + x) * (A(face) - Q(face) + x * (A(face) + A(face + 1) - (Q(face) + Q(face))))
                faces.append(jnp.where(x > 0, positive, negative))
            return jnp.stack(faces, axis=0)

        for k in range(0, n + 2):
            left = A(k) - Q(k)
            right = A(k + 1) - Q(k)
            total = left + right
            bl, br, b0 = put(bl, k, left), put(br, k, right), put(b0, k, total)
            if modulus == 1:
                test = jnp.abs(lim_fac * total) < jnp.abs(left - right)
            elif modulus in (3, 4):
                test = jnp.abs(total) < jnp.abs(left - right)
                smt6 = put(smt6, k, 3 * jnp.abs(total) < jnp.abs(left - right))
            elif order in (5, -5):
                test = left * right < 0
            else:
                test = 3 * jnp.abs(total) < jnp.abs(left - right)
            smt5 = put(smt5, k, test)

        if order == -5:
            for k in range(0, n + 2):
                difference = R(k) - L(k)
                a4 = -3 * b0[k + 2]
                interior = jnp.abs(difference) < -a4
                safe_a4 = jnp.where(interior, a4, 1)
                minimum = Q(k) + (0.25 / safe_a4) * difference**2 + a4 * r12
                change = interior & (minimum < 0)
                left = jnp.where(~smt5[k + 2], 0, jnp.where(difference > 0, L(k), -2 * R(k)))
                right = jnp.where(~smt5[k + 2], 0, jnp.where(difference > 0, -2 * L(k), R(k)))
                bl = put(bl, k, jnp.where(change, left, L(k)))
                br = put(br, k, jnp.where(change, right, R(k)))
                b0 = put(b0, k, jnp.where(change, left + right, b0[k + 2]))
        elif modulus not in (1, 3, 4) and order not in (5, -5) and sphere_edge:
            for k in (0, 1, n, n + 1):
                smt5 = put(smt5, k, L(k) * R(k) < 0)

        faces = []
        for face in range(1, n + 2):
            x = c[face - 1]
            correction_pos = (1 - x) * (R(face - 1) - x * b0[face + 1])
            correction_neg = (1 + x) * (L(face) + x * b0[face + 2])
            base = jnp.where(x > 0, Q(face - 1), Q(face))
            correction = jnp.where(x > 0, correction_pos, correction_neg)
            if modulus == 3:
                use_pos = smt5[face + 1] | smt6[face + 2]
                use_neg = smt6[face + 1] | smt5[face + 2]
                use = jnp.where(x > 0, use_pos, use_neg)
            elif modulus == 4:
                use = (smt5[face + 1] & smt5[face + 2]) | smt6[face + 1] | smt6[face + 2]
            else:
                use = smt5[face + 1] | smt5[face + 2]
            faces.append(jnp.where(use, base + correction, base))
        return jnp.stack(faces, axis=0)

    dm = z
    for k in range(-1, n + 3):
        slope = 0.25 * (Q(k + 1) - Q(k - 1))
        maximum = jnp.maximum(jnp.maximum(Q(k - 1), Q(k)), Q(k + 1))
        minimum = jnp.minimum(jnp.minimum(Q(k - 1), Q(k)), Q(k + 1))
        limited = jnp.minimum(jnp.minimum(jnp.abs(slope), maximum - Q(k)), Q(k) - minimum)
        dm = put(dm, k, _sign(limited, slope))
    for k in range(first, last + 2):
        al = put(al, k, 0.5 * (Q(k - 1) + Q(k)) + r3 * (dm[k + 1] - dm[k + 2]))

    dq = z
    if order == 10:
        for k in range(first - 2, last + 2):
            dq = put(dq, k, 2 * (Q(k + 1) - Q(k)))

    for k in range(first, last + 1):
        left = A(k) - Q(k)
        right = A(k + 1) - Q(k)
        if order in (8, 11):
            x = (2 if order == 8 else _coef(1.5, dtype)) * dm[k + 2]
            left = -_sign(jnp.minimum(jnp.abs(x), jnp.abs(left)), x)
            right = _sign(jnp.minimum(jnp.abs(x), jnp.abs(right)), x)
        elif order == 10:
            flat = jnp.abs(dm[k + 1]) + jnp.abs(dm[k + 2]) + jnp.abs(dm[k + 3]) < _coef(1.0e-25, dtype)
            steep = jnp.abs(3 * (left + right)) > jnp.abs(left - right)
            pmp2 = dq[k + 1]
            lac2 = pmp2 - 0.75 * dq[k]
            right_limit = jnp.minimum(jnp.maximum(jnp.maximum(0, pmp2), lac2), jnp.maximum(right, jnp.minimum(jnp.minimum(0, pmp2), lac2)))
            pmp1 = -dq[k + 2]
            lac1 = pmp1 + 0.75 * dq[k + 3]
            left_limit = jnp.minimum(jnp.maximum(jnp.maximum(0, pmp1), lac1), jnp.maximum(left, jnp.minimum(jnp.minimum(0, pmp1), lac1)))
            left = jnp.where(flat, 0, jnp.where(steep, left_limit, left))
            right = jnp.where(flat, 0, jnp.where(steep, right_limit, right))
        elif order in (7, 12):
            a4 = -3 * (left + right)
            difference = right - left
            interior = jnp.abs(difference) < -a4
            safe_a4 = jnp.where(interior, a4, 1)
            minimum = Q(k) + (0.25 / safe_a4) * difference**2 + a4 * r12
            change = interior & (minimum < 0)
            same = right * left > 0
            new_right = jnp.where(same, 0, jnp.where(difference > 0, -2 * left, right))
            new_left = jnp.where(same, 0, jnp.where(difference > 0, left, -2 * right))
            left = jnp.where(change, new_left, left)
            right = jnp.where(change, new_right, right)
        if order in (9, 13):
            left, right = _pert(Q(k), left, right, False)
        bl, br = put(bl, k, left), put(br, k, right)

    if sphere_edge:
        # Three cells at each physical edge use the cubed-sphere stencils.
        bl = put(bl, 0, s14 * dm[1] + s11 * (Q(-1) - Q(0)))
        x = edge_mean(1)
        x = jnp.maximum(x, jnp.minimum(jnp.minimum(Q(-1), Q(0)), jnp.minimum(Q(1), Q(2))))
        x = jnp.minimum(x, jnp.maximum(jnp.maximum(Q(-1), Q(0)), jnp.maximum(Q(1), Q(2))))
        br = put(br, 0, x - Q(0))
        bl = put(bl, 1, x - Q(1))
        x = s15 * Q(1) + s11 * Q(2) - s14 * dm[4]
        br = put(br, 1, x - Q(1))
        bl = put(bl, 2, x - Q(2))
        br = put(br, 2, A(3) - Q(2))

        bl = put(bl, n - 1, A(n - 1) - Q(n - 1))
        x = s15 * Q(n) + s11 * Q(n - 1) + s14 * dm[n + 1]
        br = put(br, n - 1, x - Q(n - 1))
        bl = put(bl, n, x - Q(n))
        x = edge_mean(n + 1)
        x = jnp.maximum(x, jnp.minimum(jnp.minimum(Q(n - 1), Q(n)), jnp.minimum(Q(n + 1), Q(n + 2))))
        x = jnp.minimum(x, jnp.maximum(jnp.maximum(Q(n - 1), Q(n)), jnp.maximum(Q(n + 1), Q(n + 2))))
        br = put(br, n, x - Q(n))
        bl = put(bl, n + 1, x - Q(n + 1))
        br = put(br, n + 1, s11 * (Q(n + 2) - Q(n + 1)) - s14 * dm[n + 3])
        for k in (0, 1, 2, n - 1, n, n + 1):
            left, right = _pert(Q(k), L(k), R(k), True)
            bl, br = put(bl, k, left), put(br, k, right)

    faces = []
    for face in range(1, n + 2):
        x = c[face - 1]
        left_total = L(face - 1) + R(face - 1)
        right_total = L(face) + R(face)
        positive = Q(face - 1) + (1 - x) * (R(face - 1) - x * left_total)
        negative = Q(face) + (1 + x) * (L(face) + x * right_total)
        if order == 7:
            active = (L(face - 1) * R(face - 1) < 0) | (L(face) * R(face) < 0)
            base = jnp.where(x > 0, Q(face - 1), Q(face))
            faces.append(jnp.where(active, jnp.where(x > 0, positive, negative), base))
        else:
            faces.append(jnp.where(x > 0, positive, negative))
    return jnp.stack(faces, axis=0)


def checked_compute(q, c, spacing, *, axis, order, nested, grid_type, lim_fac):
    """Return the xppm or yppm face values on a full normalized tile.

    For axis 0, q and spacing have shape (n+6, m) and c has shape
    (n+1, m). For axis 1 these dimensions are transposed. Array index zero
    along the reconstruction axis corresponds to Fortran cell -2.
    """
    q = jnp.asarray(q)
    c = jnp.asarray(c)
    spacing = jnp.asarray(spacing)
    if axis not in (0, 1):
        raise ValueError('axis must be 0 or 1')
    if order not in tuple(range(1, 14)) + tuple(range(-6, 0)):
        raise ValueError('unsupported order')
    if grid_type not in (0, 3):
        raise ValueError('grid_type must be 0 or 3')
    if q.ndim != 2 or c.ndim != 2 or spacing.shape != q.shape:
        raise ValueError('expected two-dimensional q, c, and spacing')
    if q.dtype not in (jnp.dtype('float32'), jnp.dtype('float64')) or c.dtype != q.dtype or spacing.dtype != q.dtype:
        raise TypeError('q, c, and spacing must have the same float32 or float64 dtype')
    if axis == 1:
        q, c, spacing = q.T, c.T, spacing.T
    n = q.shape[0] - 6
    if n < 6 or c.shape != (n + 1, q.shape[1]):
        raise ValueError('inconsistent normalized tile dimensions')
    if not bool(jnp.all(jnp.abs(c) <= 1)):
        raise ValueError('Courant magnitudes must not exceed one')
    if not bool(jnp.all(spacing > 0)):
        raise ValueError('spacing must be positive')
    result = _reconstruct(q, c, spacing, int(order), bool(nested), int(grid_type), _coef(lim_fac, q.dtype))
    return result if axis == 0 else result.T
