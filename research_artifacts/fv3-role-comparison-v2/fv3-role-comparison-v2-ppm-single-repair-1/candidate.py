"""JAX translation of the xppm and yppm reconstruction in FV3 tp_core_mod.

The source is part of the FV3 dynamical core and is distributed under the
GNU Lesser General Public License, version 3 or any later version.
"""

import numpy as np
import jax
import jax.numpy as jnp


def _get(a, k):
    # Fortran reconstruction indices -2:n+3 map to Python indices 0:n+5.
    return a[k + 2]


def _set(a, k, value):
    return a.at[k + 2].set(value)


def _ppm_constraint(q, bl, br, k, positive):
    """Apply pert_ppm to one reconstruction cell and all its columns."""
    a0 = _get(q, k)
    left = _get(bl, k)
    right = _get(br, k)
    if positive:
        a4 = -3.0 * (right + left)
        da1 = right - left
        interior = jnp.abs(da1) < -a4
        safe_a4 = jnp.where(interior, a4, 1.0)
        fmin = a0 + (0.25 / safe_a4) * da1**2 + a4 * (1.0 / 12.0)
        change = (a0 > 0.0) & interior & (fmin < 0.0)
        flatten = change & (right > 0.0) & (left > 0.0)
        right_new = jnp.where(flatten, 0.0,
                              jnp.where(change & (da1 > 0.0), -2.0 * left, right))
        left_new = jnp.where(flatten, 0.0,
                             jnp.where(change & (da1 <= 0.0), -2.0 * right, left))
        left_new = jnp.where(a0 <= 0.0, 0.0, left_new)
        right_new = jnp.where(a0 <= 0.0, 0.0, right_new)
    else:
        opposite = left * right < 0.0
        da1 = left - right
        da2 = da1**2
        a6da = 3.0 * (left + right) * da1
        right_new = jnp.where(opposite,
                              jnp.where(a6da < -da2, -2.0 * left, right), 0.0)
        left_new = jnp.where(opposite,
                             jnp.where(a6da > da2, -2.0 * right, left), 0.0)
    return _set(bl, k, left_new), _set(br, k, right_new)


def _edge_interpolation(q, spacing, face):
    """Metric-weighted interface value used at faces 1 and n+1."""
    a = face - 1
    b = face
    left = (((2.0 * _get(spacing, a) + _get(spacing, a - 1)) * _get(q, a)
             - _get(spacing, a) * _get(q, a - 1))
            / (_get(spacing, a - 1) + _get(spacing, a)))
    right = (((2.0 * _get(spacing, b) + _get(spacing, b + 1)) * _get(q, b)
              - _get(spacing, b) * _get(q, b + 1))
             / (_get(spacing, b) + _get(spacing, b + 1)))
    return 0.5 * (left + right)


def _reconstruct(q, c, spacing, order, nested, grid_type, lim_fac):
    """Reconstruct along axis zero; all other columns are independent."""
    n = c.shape[0] - 1
    zeros = jnp.zeros_like(q)
    al = zeros
    bl = zeros
    br = zeros
    b0 = zeros
    dm = zeros
    dq = zeros
    smt5 = jnp.zeros(q.shape, dtype=jnp.bool_)
    smt6 = jnp.zeros(q.shape, dtype=jnp.bool_)
    flux = jnp.zeros_like(c)
    cube = (not nested) and grid_type < 3
    first = 3 if cube else 0
    last_low = n - 1 if cube else n + 2
    last_core = n - 2 if cube else n + 1
    mord = abs(order)

    # These are real parameters in the original module. Construct the
    # rational values in the input precision, including for float64.
    def real(value):
        return jnp.asarray(value, dtype=q.dtype)

    p1 = real(7) / real(12)
    p2 = -real(1) / real(12)
    c1 = -real(2) / real(14)
    c2 = real(11) / real(14)
    c3 = real(5) / real(14)
    r3 = real(1) / real(3)
    r12 = real(1) / real(12)
    s11 = real(11) / real(14)
    s14 = real(4) / real(7)
    s15 = real(3) / real(14)
    near_zero = real(1.0e-25)
    ppm_fac = real(1.5)

    if order < 7:
        for k in range(first, last_low + 1):
            value = p1 * (_get(q, k - 1) + _get(q, k)) \
                    + p2 * (_get(q, k - 2) + _get(q, k + 1))
            al = _set(al, k, value)

        if cube:
            al = _set(al, 0, c1 * _get(q, -2) + c2 * _get(q, -1)
                      + c3 * _get(q, 0))
            al = _set(al, 1, _edge_interpolation(q, spacing, 1))
            al = _set(al, 2, c3 * _get(q, 1) + c2 * _get(q, 2)
                      + c1 * _get(q, 3))
            al = _set(al, n, c1 * _get(q, n - 2) + c2 * _get(q, n - 1)
                      + c3 * _get(q, n))
            al = _set(al, n + 1, _edge_interpolation(q, spacing, n + 1))
            al = _set(al, n + 2, c3 * _get(q, n + 1)
                      + c2 * _get(q, n + 2) + c1 * _get(q, n + 3))

        if order < 0:
            for k in range(0, n + 3):
                al = _set(al, k, jnp.maximum(0.0, _get(al, k)))

        if mord == 2:
            for face in range(1, n + 2):
                courant = c[face - 1]
                positive = courant > 0.0
                upwind = jnp.where(positive, _get(q, face - 1), _get(q, face))
                pos = upwind + (1.0 - courant) * (
                    _get(al, face) - upwind - courant * (
                        _get(al, face - 1) + _get(al, face) - (upwind + upwind)))
                neg = upwind + (1.0 + courant) * (
                    _get(al, face) - upwind + courant * (
                        _get(al, face) + _get(al, face + 1) - (upwind + upwind)))
                flux = flux.at[face - 1].set(jnp.where(positive, pos, neg))
            return flux

        for k in range(0, n + 2):
            left = _get(al, k) - _get(q, k)
            right = _get(al, k + 1) - _get(q, k)
            total = left + right
            bl = _set(bl, k, left)
            br = _set(br, k, right)
            b0 = _set(b0, k, total)
            if mord == 1:
                test5 = jnp.abs(lim_fac * total) < jnp.abs(left - right)
            elif mord == 3 or mord == 4:
                test5 = jnp.abs(total) < jnp.abs(left - right)
                smt6 = _set(smt6, k, 3.0 * jnp.abs(total) < jnp.abs(left - right))
            elif order == 5 or order == -5:
                test5 = left * right < 0.0
            else:
                test5 = 3.0 * jnp.abs(total) < jnp.abs(left - right)
            smt5 = _set(smt5, k, test5)

        if order == -5:
            for k in range(0, n + 2):
                left = _get(bl, k)
                right = _get(br, k)
                da1 = right - left
                a4 = -3.0 * _get(b0, k)
                interior = jnp.abs(da1) < -a4
                safe_a4 = jnp.where(interior, a4, 1.0)
                fmin = _get(q, k) + (0.25 / safe_a4) * da1**2 + a4 * r12
                change = interior & (fmin < 0.0)
                flatten = change & ~_get(smt5, k)
                new_right = jnp.where(flatten, 0.0,
                                      jnp.where(change & (da1 > 0.0), -2.0 * left, right))
                new_left = jnp.where(flatten, 0.0,
                                     jnp.where(change & (da1 <= 0.0), -2.0 * right, left))
                new_total = jnp.where(flatten, 0.0,
                                      jnp.where(change & (da1 > 0.0), -left,
                                                jnp.where(change, -right, _get(b0, k))))
                bl = _set(bl, k, new_left)
                br = _set(br, k, new_right)
                b0 = _set(b0, k, new_total)
        elif mord >= 5 and order != 5 and cube:
            for k in (0, 1, n, n + 1):
                smt5 = _set(smt5, k, _get(bl, k) * _get(br, k) < 0.0)

        for face in range(1, n + 2):
            courant = c[face - 1]
            positive = courant > 0.0
            pos_increment = (1.0 - courant) * (
                _get(br, face - 1) - courant * _get(b0, face - 1))
            neg_increment = (1.0 + courant) * (
                _get(bl, face) + courant * _get(b0, face))
            if mord == 3:
                pos_use = _get(smt5, face - 1) | _get(smt6, face)
                neg_use = _get(smt6, face - 1) | _get(smt5, face)
                use = jnp.where(positive, pos_use, neg_use)
            elif mord == 4:
                use = ((_get(smt5, face - 1) & _get(smt5, face))
                       | _get(smt6, face - 1) | _get(smt6, face))
            else:
                use = _get(smt5, face - 1) | _get(smt5, face)
            upwind = jnp.where(positive, _get(q, face - 1), _get(q, face))
            increment = jnp.where(positive, pos_increment, neg_increment)
            flux = flux.at[face - 1].set(jnp.where(use, upwind + increment, upwind))
        return flux

    # Monotonic reconstruction.
    for k in range(-1, n + 3):
        slope = 0.25 * (_get(q, k + 1) - _get(q, k - 1))
        upper = jnp.maximum(jnp.maximum(_get(q, k - 1), _get(q, k)), _get(q, k + 1))
        lower = jnp.minimum(jnp.minimum(_get(q, k - 1), _get(q, k)), _get(q, k + 1))
        magnitude = jnp.minimum(jnp.abs(slope),
                                jnp.minimum(upper - _get(q, k), _get(q, k) - lower))
        dm = _set(dm, k, jnp.copysign(magnitude, slope))

    for k in range(first, last_core + 2):
        al = _set(al, k, 0.5 * (_get(q, k - 1) + _get(q, k))
                  + r3 * (_get(dm, k - 1) - _get(dm, k)))

    if order == 10:
        for k in range(first - 2, last_core + 2):
            dq = _set(dq, k, 2.0 * (_get(q, k + 1) - _get(q, k)))

    for k in range(first, last_core + 1):
        center = _get(q, k)
        left = _get(al, k) - center
        right = _get(al, k + 1) - center
        if order == 8 or order == 11:
            factor = 2.0 if order == 8 else ppm_fac
            slope = factor * _get(dm, k)
            left = -jnp.copysign(jnp.minimum(jnp.abs(slope), jnp.abs(left)), slope)
            right = jnp.copysign(jnp.minimum(jnp.abs(slope), jnp.abs(right)), slope)
        elif order == 10:
            flat = (jnp.abs(_get(dm, k - 1)) + jnp.abs(_get(dm, k))
                    + jnp.abs(_get(dm, k + 1))) < near_zero
            excessive = jnp.abs(3.0 * (left + right)) > jnp.abs(left - right)
            pmp2 = _get(dq, k - 1)
            lac2 = pmp2 - 0.75 * _get(dq, k - 2)
            right_clipped = jnp.minimum(jnp.maximum(jnp.maximum(0.0, pmp2), lac2),
                                        jnp.maximum(right, jnp.minimum(jnp.minimum(0.0, pmp2), lac2)))
            pmp1 = -_get(dq, k)
            lac1 = pmp1 + 0.75 * _get(dq, k + 1)
            left_clipped = jnp.minimum(jnp.maximum(jnp.maximum(0.0, pmp1), lac1),
                                       jnp.maximum(left, jnp.minimum(jnp.minimum(0.0, pmp1), lac1)))
            right = jnp.where(flat, 0.0, jnp.where(excessive, right_clipped, right))
            left = jnp.where(flat, 0.0, jnp.where(excessive, left_clipped, left))
        elif order == 7 or order == 12:
            a4 = -3.0 * (left + right)
            da1 = right - left
            interior = jnp.abs(da1) < -a4
            safe_a4 = jnp.where(interior, a4, 1.0)
            fmin = center + (0.25 / safe_a4) * da1**2 + a4 * r12
            change = interior & (fmin < 0.0)
            flatten = change & (right * left > 0.0)
            original_left = left
            original_right = right
            right = jnp.where(flatten, 0.0,
                              jnp.where(change & (da1 > 0.0), -2.0 * original_left, original_right))
            left = jnp.where(flatten, 0.0,
                             jnp.where(change & (da1 <= 0.0), -2.0 * original_right, original_left))
        bl = _set(bl, k, left)
        br = _set(br, k, right)

    if order == 9 or order == 13:
        for k in range(first, last_core + 1):
            bl, br = _ppm_constraint(q, bl, br, k, True)

    if cube:
        # Lower cubed-sphere edge: cells 0, 1, 2.
        bl = _set(bl, 0, s14 * _get(dm, -1)
                  + s11 * (_get(q, -1) - _get(q, 0)))
        edge = _edge_interpolation(q, spacing, 1)
        edge = jnp.maximum(edge, jnp.minimum(jnp.minimum(_get(q, -1), _get(q, 0)),
                                             jnp.minimum(_get(q, 1), _get(q, 2))))
        edge = jnp.minimum(edge, jnp.maximum(jnp.maximum(_get(q, -1), _get(q, 0)),
                                             jnp.maximum(_get(q, 1), _get(q, 2))))
        br = _set(br, 0, edge - _get(q, 0))
        bl = _set(bl, 1, edge - _get(q, 1))
        edge2 = s15 * _get(q, 1) + s11 * _get(q, 2) - s14 * _get(dm, 2)
        br = _set(br, 1, edge2 - _get(q, 1))
        bl = _set(bl, 2, edge2 - _get(q, 2))
        br = _set(br, 2, _get(al, 3) - _get(q, 2))
        for k in (0, 1, 2):
            bl, br = _ppm_constraint(q, bl, br, k, False)

        # Upper cubed-sphere edge: cells n-1, n, n+1.
        bl = _set(bl, n - 1, _get(al, n - 1) - _get(q, n - 1))
        edge = s15 * _get(q, n) + s11 * _get(q, n - 1) + s14 * _get(dm, n - 1)
        br = _set(br, n - 1, edge - _get(q, n - 1))
        bl = _set(bl, n, edge - _get(q, n))
        edge = _edge_interpolation(q, spacing, n + 1)
        edge = jnp.maximum(edge, jnp.minimum(jnp.minimum(_get(q, n - 1), _get(q, n)),
                                             jnp.minimum(_get(q, n + 1), _get(q, n + 2))))
        edge = jnp.minimum(edge, jnp.maximum(jnp.maximum(_get(q, n - 1), _get(q, n)),
                                             jnp.maximum(_get(q, n + 1), _get(q, n + 2))))
        br = _set(br, n, edge - _get(q, n))
        bl = _set(bl, n + 1, edge - _get(q, n + 1))
        br = _set(br, n + 1, s11 * (_get(q, n + 2) - _get(q, n + 1))
                  - s14 * _get(dm, n + 2))
        for k in (n - 1, n, n + 1):
            bl, br = _ppm_constraint(q, bl, br, k, False)

    for face in range(1, n + 2):
        courant = c[face - 1]
        positive = courant > 0.0
        left_cell = face - 1
        right_cell = face
        left_total = _get(bl, left_cell) + _get(br, left_cell)
        right_total = _get(bl, right_cell) + _get(br, right_cell)
        pos_increment = (1.0 - courant) * (
            _get(br, left_cell) - courant * left_total)
        neg_increment = (1.0 + courant) * (
            _get(bl, right_cell) + courant * right_total)
        upwind = jnp.where(positive, _get(q, left_cell), _get(q, right_cell))
        increment = jnp.where(positive, pos_increment, neg_increment)
        if order == 7:
            use = ((_get(bl, left_cell) * _get(br, left_cell) < 0.0)
                   | (_get(bl, right_cell) * _get(br, right_cell) < 0.0))
            value = jnp.where(use, upwind + increment, upwind)
        else:
            value = upwind + increment
        flux = flux.at[face - 1].set(value)
    return flux


def checked_compute(q, c, spacing, *, axis, order, nested, grid_type, lim_fac):
    """Return FV3 PPM face values for a normalized tile on a JAX CPU device.

    The reconstruction axis of q and spacing has n+6 entries corresponding to
    Fortran indices -2:n+3; that axis of c has n+1 faces, indices 1:n+1.
    """
    if not all(isinstance(a, np.ndarray) for a in (q, c, spacing)):
        raise TypeError("q, c and spacing must be NumPy arrays")
    if axis not in (0, 1):
        raise ValueError("axis must be 0 or 1")
    if order not in tuple(range(1, 14)) + tuple(range(-6, 0)):
        raise ValueError("unsupported order")
    if grid_type not in (0, 3):
        raise ValueError("grid_type must be 0 or 3")
    if q.ndim != 2 or c.ndim != 2 or spacing.ndim != 2:
        raise ValueError("inputs must be two-dimensional")
    if q.dtype not in (np.dtype('float32'), np.dtype('float64')):
        raise TypeError("inputs must have float32 or float64 dtype")
    if c.dtype != q.dtype or spacing.dtype != q.dtype:
        raise TypeError("input dtypes must match")
    if q.shape != spacing.shape or q.shape[1 - axis] != c.shape[1 - axis]:
        raise ValueError("incompatible input shapes")
    n = c.shape[axis] - 1
    if n < 6 or q.shape[axis] != n + 6:
        raise ValueError("expected n >= 6 and n+6 reconstruction entries")
    if not np.all(np.isfinite(c)) or np.any(np.abs(c) > 1):
        raise ValueError("Courant numbers must be finite with magnitude <= 1")
    if not np.all(np.isfinite(spacing)) or np.any(spacing <= 0):
        raise ValueError("spacing must be finite and positive")
    cpu = jax.devices('cpu')[0]
    jq = jax.device_put(q, cpu)
    jc = jax.device_put(c, cpu)
    js = jax.device_put(spacing, cpu)
    if axis == 1:
        jq = jnp.moveaxis(jq, 1, 0)
        jc = jnp.moveaxis(jc, 1, 0)
        js = jnp.moveaxis(js, 1, 0)
    result = _reconstruct(jq, jc, js, order, bool(nested), grid_type, lim_fac)
    return jnp.moveaxis(result, 0, 1) if axis == 1 else result
