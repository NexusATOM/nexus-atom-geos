# Derived from FV3 tp_core_mod (FV3 dynamical core).
# SPDX-License-Identifier: LGPL-3.0-or-later
# The original source is distributed under the GNU Lesser General Public License.
"""JAX translation of the xppm and yppm reconstruction kernels."""

import jax
import jax.numpy as jnp


def checked_compute(q, c, spacing, *, axis, order, nested, grid_type, lim_fac):
    """Return face values on a normalized tile, with the layout of c.

    Along the reconstruction axis, element zero of q and spacing represents
    Fortran index -2; element zero of c represents Fortran face index 1.
    """
    if axis not in (0, 1):
        raise ValueError("axis must be 0 or 1")
    if order not in tuple(range(1, 14)) + tuple(range(-6, 0)):
        raise ValueError("unsupported reconstruction order")
    if grid_type not in (0, 3):
        raise ValueError("grid_type must be 0 or 3")

    cpu = jax.devices("cpu")[0]
    q = jax.device_put(jnp.asarray(q), cpu)
    c = jax.device_put(jnp.asarray(c), cpu)
    spacing = jax.device_put(jnp.asarray(spacing), cpu)
    if q.ndim != 2 or c.ndim != 2 or spacing.shape != q.shape:
        raise ValueError("q, c and spacing must be two-dimensional tile arrays")
    if q.dtype not in (jnp.dtype("float32"), jnp.dtype("float64")):
        raise TypeError("q must have float32 or float64 precision")
    if c.dtype != q.dtype or spacing.dtype != q.dtype:
        raise TypeError("q, c and spacing must use the same precision")
    if axis == 1:
        q, c, spacing = q.T, c.T, spacing.T
    n = c.shape[0] - 1
    if n < 6 or q.shape != (n + 6, c.shape[1]):
        raise ValueError("expected n >= 6 and q/spacing shape (n+6, m)")
    if not bool(jnp.all(jnp.abs(c) <= 1)):
        raise ValueError("Courant numbers must satisfy |c| <= 1")
    if not bool(jnp.all(spacing > 0)):
        raise ValueError("spacing must be positive")

    dtype = q.dtype

    def K(value):
        return jnp.asarray(value, dtype=dtype)

    zero, one, two, three = K(0), K(1), K(2), K(3)
    half, quarter, r3, r12 = K(0.5), K(0.25), K(1.0 / 3.0), K(1.0 / 12.0)
    p1, p2 = K(7.0 / 12.0), K(-1.0 / 12.0)
    c1, c2, c3 = K(-2.0 / 14.0), K(11.0 / 14.0), K(5.0 / 14.0)
    s11, s14, s15 = K(11.0 / 14.0), K(4.0 / 7.0), K(3.0 / 14.0)
    ppm_fac, near_zero = K(1.5), K(1.0e-25)
    lim_fac = K(lim_fac)

    def Q(i):
        return q[i + 2]

    def D(i):
        return spacing[i + 2]

    def edge(k):
        left = (((two * D(k - 1) + D(k - 2)) * Q(k - 1)
                 - D(k - 1) * Q(k - 2)) / (D(k - 2) + D(k - 1)))
        right = (((two * D(k) + D(k + 1)) * Q(k)
                  - D(k) * Q(k + 1)) / (D(k) + D(k + 1)))
        return half * (left + right)

    def sign(a, b):
        return jnp.where(jnp.signbit(b), -jnp.abs(a), jnp.abs(a))

    def clamp(value, pmp, lac):
        return jnp.minimum(jnp.maximum(jnp.maximum(zero, pmp), lac),
                           jnp.maximum(value, jnp.minimum(jnp.minimum(zero, pmp), lac)))

    def positive_shape(q0, left, right, separate_positive=False):
        a4 = -three * (right + left)
        da = right - left
        inside = jnp.abs(da) < -a4
        safe_a4 = jnp.where(inside, a4, one)
        fmin = q0 + quarter / safe_a4 * da**2 + a4 * r12
        change = inside & (fmin < zero)
        if separate_positive:
            both = (right > zero) & (left > zero)
        else:
            both = right * left > zero
        new_right = jnp.where(both, zero, jnp.where(da > zero, -two * left, right))
        new_left = jnp.where(both, zero, jnp.where(da > zero, left, -two * right))
        return jnp.where(change, new_left, left), jnp.where(change, new_right, right)

    def perturb_positive(q0, left, right):
        left, right = positive_shape(q0, left, right, separate_positive=True)
        return jnp.where(q0 <= zero, zero, left), jnp.where(q0 <= zero, zero, right)

    def perturb_standard(left, right):
        opposite = left * right < zero
        da = left - right
        da2 = da**2
        a6da = three * (left + right) * da
        new_right = jnp.where(a6da < -da2, -two * left, right)
        new_left = jnp.where(a6da > da2, -two * right, left)
        return jnp.where(opposite, new_left, zero), jnp.where(opposite, new_right, zero)

    cubed = (not nested) and grid_type < 3
    lo = 3 if cubed else 0
    hi = n - 2 if cubed else n + 1
    al, bl, br, dm = {}, {}, {}, {}
    mord = abs(order)
    smt_before = {}

    if order < 7:
        first = 3 if cubed else 0
        last = n - 1 if cubed else n + 2
        for i in range(first, last + 1):
            al[i] = p1 * (Q(i - 1) + Q(i)) + p2 * (Q(i - 2) + Q(i + 1))
        if cubed:
            al[0] = c1 * Q(-2) + c2 * Q(-1) + c3 * Q(0)
            al[1] = edge(1)
            al[2] = c3 * Q(1) + c2 * Q(2) + c1 * Q(3)
            al[n] = c1 * Q(n - 2) + c2 * Q(n - 1) + c3 * Q(n)
            al[n + 1] = edge(n + 1)
            al[n + 2] = c3 * Q(n + 1) + c2 * Q(n + 2) + c1 * Q(n + 3)
        if order < 0:
            for i in range(0, n + 3):
                al[i] = jnp.maximum(zero, al[i])

        if mord != 2:
            for i in range(0, n + 2):
                bl[i] = al[i] - Q(i)
                br[i] = al[i + 1] - Q(i)
        if order == -5:
            for i in range(0, n + 2):
                left, right = bl[i], br[i]
                smt_before[i] = left * right < zero
                a4 = -three * (left + right)
                da = right - left
                inside = jnp.abs(da) < -a4
                safe_a4 = jnp.where(inside, a4, one)
                fmin = Q(i) + quarter / safe_a4 * da**2 + a4 * r12
                change = inside & (fmin < zero)
                br[i] = jnp.where(change,
                                  jnp.where(~smt_before[i], zero,
                                            jnp.where(da > zero, -two * left, right)), right)
                bl[i] = jnp.where(change,
                                  jnp.where(~smt_before[i], zero,
                                            jnp.where(da > zero, left, -two * right)), left)

    else:
        for i in range(-1, n + 3):
            xt = quarter * (Q(i + 1) - Q(i - 1))
            maximum = jnp.maximum(jnp.maximum(Q(i - 1), Q(i)), Q(i + 1))
            minimum = jnp.minimum(jnp.minimum(Q(i - 1), Q(i)), Q(i + 1))
            magnitude = jnp.minimum(jnp.minimum(jnp.abs(xt), maximum - Q(i)), Q(i) - minimum)
            dm[i] = sign(magnitude, xt)
        for i in range(lo, hi + 2):
            al[i] = half * (Q(i - 1) + Q(i)) + r3 * (dm[i - 1] - dm[i])

        if order == 10:
            dq = {i: two * (Q(i + 1) - Q(i)) for i in range(lo - 2, hi + 2)}
        for i in range(lo, hi + 1):
            if order in (8, 11):
                xt = (two if order == 8 else ppm_fac) * dm[i]
                left = -sign(jnp.minimum(jnp.abs(xt), jnp.abs(al[i] - Q(i))), xt)
                right = sign(jnp.minimum(jnp.abs(xt), jnp.abs(al[i + 1] - Q(i))), xt)
            else:
                left = al[i] - Q(i)
                right = al[i + 1] - Q(i)
                if order == 10:
                    quiet = jnp.abs(dm[i - 1]) + jnp.abs(dm[i]) + jnp.abs(dm[i + 1]) < near_zero
                    steep = jnp.abs(three * (left + right)) > jnp.abs(left - right)
                    pmp2 = dq[i - 1]
                    lac2 = pmp2 - K(0.75) * dq[i - 2]
                    pmp1 = -dq[i]
                    lac1 = pmp1 + K(0.75) * dq[i + 1]
                    right = jnp.where(quiet, zero,
                                      jnp.where(steep, clamp(right, pmp2, lac2), right))
                    left = jnp.where(quiet, zero,
                                     jnp.where(steep, clamp(left, pmp1, lac1), left))
                elif order in (7, 12):
                    left, right = positive_shape(Q(i), left, right)
                elif order in (9, 13):
                    left, right = perturb_positive(Q(i), left, right)
            bl[i], br[i] = left, right

        if cubed:
            bl[0] = s14 * dm[-1] + s11 * (Q(-1) - Q(0))
            xt = edge(1)
            low = jnp.minimum(jnp.minimum(Q(-1), Q(0)), jnp.minimum(Q(1), Q(2)))
            high = jnp.maximum(jnp.maximum(Q(-1), Q(0)), jnp.maximum(Q(1), Q(2)))
            xt = jnp.minimum(jnp.maximum(xt, low), high)
            br[0] = xt - Q(0)
            bl[1] = xt - Q(1)
            xt = s15 * Q(1) + s11 * Q(2) - s14 * dm[2]
            br[1] = xt - Q(1)
            bl[2] = xt - Q(2)
            br[2] = al[3] - Q(2)
            for i in (0, 1, 2):
                bl[i], br[i] = perturb_standard(bl[i], br[i])

            bl[n - 1] = al[n - 1] - Q(n - 1)
            xt = s15 * Q(n) + s11 * Q(n - 1) + s14 * dm[n - 1]
            br[n - 1] = xt - Q(n - 1)
            bl[n] = xt - Q(n)
            xt = edge(n + 1)
            low = jnp.minimum(jnp.minimum(Q(n - 1), Q(n)),
                              jnp.minimum(Q(n + 1), Q(n + 2)))
            high = jnp.maximum(jnp.maximum(Q(n - 1), Q(n)),
                               jnp.maximum(Q(n + 1), Q(n + 2)))
            xt = jnp.minimum(jnp.maximum(xt, low), high)
            br[n] = xt - Q(n)
            bl[n + 1] = xt - Q(n + 1)
            br[n + 1] = s11 * (Q(n + 2) - Q(n + 1)) - s14 * dm[n + 2]
            for i in (n - 1, n, n + 1):
                bl[i], br[i] = perturb_standard(bl[i], br[i])

    flux = []
    for face in range(1, n + 2):
        courant = c[face - 1]
        positive = courant > zero
        left_cell, right_cell = face - 1, face
        donor = jnp.where(positive, Q(left_cell), Q(right_cell))

        if mord == 2 and order < 7:
            from_left = Q(left_cell) + (one - courant) * (
                al[face] - Q(left_cell) - courant *
                (al[face - 1] + al[face] - (Q(left_cell) + Q(left_cell))))
            from_right = Q(right_cell) + (one + courant) * (
                al[face] - Q(right_cell) + courant *
                (al[face] + al[face + 1] - (Q(right_cell) + Q(right_cell))))
            value = jnp.where(positive, from_left, from_right)
        else:
            left_b0 = bl[left_cell] + br[left_cell]
            right_b0 = bl[right_cell] + br[right_cell]
            correction = jnp.where(
                positive,
                (one - courant) * (br[left_cell] - courant * left_b0),
                (one + courant) * (bl[right_cell] + courant * right_b0))
            if order < 7:
                if mord == 1:
                    def smooth(i):
                        return jnp.abs(lim_fac * (bl[i] + br[i])) < jnp.abs(bl[i] - br[i])
                    use = smooth(left_cell) | smooth(right_cell)
                elif mord in (3, 4):
                    def smooth5(i):
                        return jnp.abs(bl[i] + br[i]) < jnp.abs(bl[i] - br[i])
                    def smooth6(i):
                        return three * jnp.abs(bl[i] + br[i]) < jnp.abs(bl[i] - br[i])
                    if mord == 3:
                        use = jnp.where(positive,
                                        smooth5(left_cell) | smooth6(right_cell),
                                        smooth6(left_cell) | smooth5(right_cell))
                    else:
                        use = ((smooth5(left_cell) & smooth5(right_cell)) |
                               smooth6(left_cell) | smooth6(right_cell))
                else:
                    def smooth(i):
                        if order == -5:
                            return smt_before[i]
                        if order == 5 or (cubed and i in (0, 1, n, n + 1)):
                            return bl[i] * br[i] < zero
                        return three * jnp.abs(bl[i] + br[i]) < jnp.abs(bl[i] - br[i])
                    use = smooth(left_cell) | smooth(right_cell)
                value = jnp.where(use, donor + correction, donor)
            elif order == 7:
                use = ((bl[left_cell] * br[left_cell] < zero) |
                       (bl[right_cell] * br[right_cell] < zero))
                value = jnp.where(use, donor + correction, donor)
            else:
                value = donor + correction
        flux.append(value)

    result = jnp.stack(flux, axis=0)
    return result.T if axis == 1 else result
