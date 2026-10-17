# Translation of xppm/yppm reconstruction in GEOS FV3 tp_core.F90.
# The supplied FV3 source is distributed under the GNU Lesser General Public
# License, version 3 or (at your option) any later version.
# Its original copyright and license notices remain applicable.

from functools import partial

import jax
import jax.numpy as jnp
import numpy as np


def _positive(q, bl, br):
    """Elementwise pert_ppm with iv=0."""
    a4 = -3.0 * (br + bl)
    da = br - bl
    interior = jnp.abs(da) < -a4
    safe_a4 = jnp.where(interior, a4, 1.0)
    fmin = q + (0.25 / safe_a4) * da**2 + a4 * (1.0 / 12.0)
    change = (q > 0.0) & interior & (fmin < 0.0)
    flatten = change & (br > 0.0) & (bl > 0.0)
    old_bl, old_br = bl, br
    br = jnp.where(flatten | (q <= 0.0), 0.0,
                   jnp.where(change & (da > 0.0), -2.0 * old_bl, old_br))
    bl = jnp.where(flatten | (q <= 0.0), 0.0,
                   jnp.where(change & (da <= 0.0), -2.0 * old_br, old_bl))
    return bl, br


def _standard(bl, br):
    """Elementwise pert_ppm with iv=1."""
    opposite = bl * br < 0.0
    da = bl - br
    da2 = da**2
    a6da = 3.0 * (bl + br) * da
    new_br = jnp.where(opposite & (a6da < -da2), -2.0 * bl, br)
    new_bl = jnp.where(opposite & (a6da > da2), -2.0 * br, bl)
    return jnp.where(opposite, new_bl, 0.0), jnp.where(opposite, new_br, 0.0)


def _edge_mean(q, spacing, k):
    """Spacing-weighted Fortran face al(i), with k=i+2."""
    left = ((2.0 * spacing[k - 1] + spacing[k - 2]) * q[k - 1]
            - spacing[k - 1] * q[k - 2]) / (spacing[k - 2] + spacing[k - 1])
    right = ((2.0 * spacing[k] + spacing[k + 1]) * q[k]
             - spacing[k] * q[k + 1]) / (spacing[k] + spacing[k + 1])
    return 0.5 * (left + right)


def _order9(q, c, spacing, nested, grid_type):
    """Compact reconstruction for the measured order-9 path.

    Cell index i is stored at q[i+2]. The temporary face array starts at
    Fortran face 0, and each cell perturbation array starts at cell 0.
    """
    n = c.shape[0] - 1
    xt = 0.25 * (q[2:n + 6] - q[0:n + 4])
    center = q[1:n + 5]
    lo = jnp.minimum(jnp.minimum(q[0:n + 4], center), q[2:n + 6])
    hi = jnp.maximum(jnp.maximum(q[0:n + 4], center), q[2:n + 6])
    dm = jnp.copysign(
        jnp.minimum(jnp.minimum(jnp.abs(xt), hi - center), center - lo), xt)
    al = (0.5 * (q[1:n + 4] + q[2:n + 5])
          + (1.0 / 3.0) * (dm[:-1] - dm[1:]))
    cells = q[2:n + 4]
    bl = al[:-1] - cells
    br = al[1:] - cells

    if (not nested) and grid_type < 3:
        # The source applies iv=0 only to interior cells, then constructs
        # three endpoint cells on each side and applies iv=1 there.
        mid_bl, mid_br = _positive(cells[3:n - 1], bl[3:n - 1], br[3:n - 1])
        s11, s14, s15 = 11.0 / 14.0, 4.0 / 7.0, 3.0 / 14.0
        edge = _edge_mean(q, spacing, 3)
        edge = jnp.maximum(edge, jnp.minimum(jnp.minimum(q[1], q[2]),
                                               jnp.minimum(q[3], q[4])))
        edge = jnp.minimum(edge, jnp.maximum(jnp.maximum(q[1], q[2]),
                                               jnp.maximum(q[3], q[4])))
        edge2 = s15 * q[3] + s11 * q[4] - s14 * dm[3]
        low_bl = jnp.stack((s14 * dm[0] + s11 * (q[1] - q[2]),
                            edge - q[3], edge2 - q[4]))
        low_br = jnp.stack((edge - q[2], edge2 - q[3], al[3] - q[4]))
        low_bl, low_br = _standard(low_bl, low_br)

        edge2 = s15 * q[n + 2] + s11 * q[n + 1] + s14 * dm[n]
        edge = _edge_mean(q, spacing, n + 3)
        edge = jnp.maximum(edge, jnp.minimum(jnp.minimum(q[n + 1], q[n + 2]),
                                               jnp.minimum(q[n + 3], q[n + 4])))
        edge = jnp.minimum(edge, jnp.maximum(jnp.maximum(q[n + 1], q[n + 2]),
                                               jnp.maximum(q[n + 3], q[n + 4])))
        high_bl = jnp.stack((al[n - 1] - q[n + 1], edge2 - q[n + 2],
                             edge - q[n + 3]))
        high_br = jnp.stack((edge2 - q[n + 1], edge - q[n + 2],
                             s11 * (q[n + 4] - q[n + 3]) - s14 * dm[n + 3]))
        high_bl, high_br = _standard(high_bl, high_br)
        bl = jnp.concatenate((low_bl, mid_bl, high_bl), axis=0)
        br = jnp.concatenate((low_br, mid_br, high_br), axis=0)
    else:
        bl, br = _positive(cells, bl, br)

    positive = c > 0.0
    left = q[2:n + 3] + (1.0 - c) * (br[:-1] - c * (bl[:-1] + br[:-1]))
    right = q[3:n + 4] + (1.0 + c) * (bl[1:] + c * (bl[1:] + br[1:]))
    return jnp.where(positive, left, right)


def _kernel(q, c, spacing, order, nested, grid_type, lim_fac):
    """Reconstruct along axis zero; Fortran cell i is at Python index i+2."""
    n = c.shape[0] - 1
    if order == 9:
        return _order9(q, c, spacing, nested, grid_type)
    zero = jnp.zeros_like(q)
    boundary = (not nested) and grid_type < 3
    magnitude = abs(order)

    if order < 7:
        al = zero.at[2:n + 5].set(
            (7.0 / 12.0) * (q[1:n + 4] + q[2:n + 5])
            + (-1.0 / 12.0) * (q[0:n + 3] + q[3:n + 6]))
        if boundary:
            al = al.at[2].set((-2.0 / 14.0) * q[0]
                                + (11.0 / 14.0) * q[1]
                                + (5.0 / 14.0) * q[2])
            al = al.at[3].set(_edge_mean(q, spacing, 3))
            al = al.at[4].set((5.0 / 14.0) * q[3]
                                + (11.0 / 14.0) * q[4]
                                + (-2.0 / 14.0) * q[5])
            al = al.at[n + 2].set((-2.0 / 14.0) * q[n]
                                    + (11.0 / 14.0) * q[n + 1]
                                    + (5.0 / 14.0) * q[n + 2])
            al = al.at[n + 3].set(_edge_mean(q, spacing, n + 3))
            al = al.at[n + 4].set((5.0 / 14.0) * q[n + 3]
                                    + (11.0 / 14.0) * q[n + 4]
                                    + (-2.0 / 14.0) * q[n + 5])
        if order < 0:
            al = al.at[2:n + 5].set(jnp.maximum(0.0, al[2:n + 5]))
        bl = zero.at[2:n + 4].set(al[2:n + 4] - q[2:n + 4])
        br = zero.at[2:n + 4].set(al[3:n + 5] - q[2:n + 4])
    else:
        xt = 0.25 * (q[2:n + 6] - q[0:n + 4])
        centered = q[1:n + 5]
        lo = jnp.minimum(jnp.minimum(q[0:n + 4], centered), q[2:n + 6])
        hi = jnp.maximum(jnp.maximum(q[0:n + 4], centered), q[2:n + 6])
        dm = zero.at[1:n + 5].set(jnp.copysign(
            jnp.minimum(jnp.minimum(jnp.abs(xt), hi - centered), centered - lo), xt))
        al = zero.at[2:n + 5].set(
            0.5 * (q[1:n + 4] + q[2:n + 5])
            + (1.0 / 3.0) * (dm[1:n + 4] - dm[2:n + 5]))
        bl = zero.at[2:n + 4].set(al[2:n + 4] - q[2:n + 4])
        br = zero.at[2:n + 4].set(al[3:n + 5] - q[2:n + 4])
        first, last = (5, n + 1) if boundary else (2, n + 4)
        qc = q[first:last]
        bc = bl[first:last]
        rc = br[first:last]

        if order == 8 or order == 11:
            scale = 2.0 if order == 8 else 1.5
            slope = scale * dm[first:last]
            bc = -jnp.copysign(jnp.minimum(jnp.abs(slope), jnp.abs(bc)), slope)
            rc = jnp.copysign(jnp.minimum(jnp.abs(slope), jnp.abs(rc)), slope)
        elif order == 10:
            dq = zero.at[0:n + 5].set(2.0 * (q[1:n + 6] - q[0:n + 5]))
            quiet = (jnp.abs(dm[first - 1:last - 1])
                     + jnp.abs(dm[first:last])
                     + jnp.abs(dm[first + 1:last + 1])) < 1.0e-25
            adjust = jnp.abs(3.0 * (bc + rc)) > jnp.abs(bc - rc)
            p2 = dq[first - 1:last - 1]
            lac2 = p2 - 0.75 * dq[first - 2:last - 2]
            rc2 = jnp.minimum(jnp.maximum(jnp.maximum(0.0, p2), lac2),
                              jnp.maximum(rc, jnp.minimum(jnp.minimum(0.0, p2), lac2)))
            p1 = -dq[first:last]
            lac1 = p1 + 0.75 * dq[first + 1:last + 1]
            bc2 = jnp.minimum(jnp.maximum(jnp.maximum(0.0, p1), lac1),
                              jnp.maximum(bc, jnp.minimum(jnp.minimum(0.0, p1), lac1)))
            bc = jnp.where(quiet, 0.0, jnp.where(adjust, bc2, bc))
            rc = jnp.where(quiet, 0.0, jnp.where(adjust, rc2, rc))
        elif order == 7 or order == 12:
            a4 = -3.0 * (bc + rc)
            da = rc - bc
            interior = jnp.abs(da) < -a4
            safe_a4 = jnp.where(interior, a4, 1.0)
            fmin = qc + (0.25 / safe_a4) * da**2 + a4 * (1.0 / 12.0)
            change = interior & (fmin < 0.0)
            flatten = change & (bc * rc > 0.0)
            old_bc, old_rc = bc, rc
            rc = jnp.where(flatten, 0.0,
                           jnp.where(change & (da > 0.0), -2.0 * old_bc, old_rc))
            bc = jnp.where(flatten, 0.0,
                           jnp.where(change & (da <= 0.0), -2.0 * old_rc, old_bc))
        if order == 13:
            bc, rc = _positive(qc, bc, rc)
        bl = bl.at[first:last].set(bc)
        br = br.at[first:last].set(rc)

        if boundary:
            s11, s14, s15 = 11.0 / 14.0, 4.0 / 7.0, 3.0 / 14.0
            bl = bl.at[2].set(s14 * dm[1] + s11 * (q[1] - q[2]))
            edge = _edge_mean(q, spacing, 3)
            edge = jnp.maximum(edge, jnp.minimum(jnp.minimum(q[1], q[2]),
                                                   jnp.minimum(q[3], q[4])))
            edge = jnp.minimum(edge, jnp.maximum(jnp.maximum(q[1], q[2]),
                                                   jnp.maximum(q[3], q[4])))
            br = br.at[2].set(edge - q[2])
            bl = bl.at[3].set(edge - q[3])
            edge2 = s15 * q[3] + s11 * q[4] - s14 * dm[4]
            br = br.at[3].set(edge2 - q[3])
            bl = bl.at[4].set(edge2 - q[4])
            br = br.at[4].set(al[5] - q[4])
            lb, rb = _standard(bl[2:5], br[2:5])
            bl = bl.at[2:5].set(lb)
            br = br.at[2:5].set(rb)

            bl = bl.at[n + 1].set(al[n + 1] - q[n + 1])
            edge2 = s15 * q[n + 2] + s11 * q[n + 1] + s14 * dm[n + 1]
            br = br.at[n + 1].set(edge2 - q[n + 1])
            bl = bl.at[n + 2].set(edge2 - q[n + 2])
            edge = _edge_mean(q, spacing, n + 3)
            edge = jnp.maximum(edge, jnp.minimum(jnp.minimum(q[n + 1], q[n + 2]),
                                                   jnp.minimum(q[n + 3], q[n + 4])))
            edge = jnp.minimum(edge, jnp.maximum(jnp.maximum(q[n + 1], q[n + 2]),
                                                   jnp.maximum(q[n + 3], q[n + 4])))
            br = br.at[n + 2].set(edge - q[n + 2])
            bl = bl.at[n + 3].set(edge - q[n + 3])
            br = br.at[n + 3].set(s11 * (q[n + 4] - q[n + 3]) - s14 * dm[n + 4])
            lb, rb = _standard(bl[n + 1:n + 4], br[n + 1:n + 4])
            bl = bl.at[n + 1:n + 4].set(lb)
            br = br.at[n + 1:n + 4].set(rb)

    left_q, right_q = q[2:n + 3], q[3:n + 4]
    left_bl, right_bl = bl[2:n + 3], bl[3:n + 4]
    left_br, right_br = br[2:n + 3], br[3:n + 4]
    positive = c > 0.0

    if magnitude == 2 and order < 7:
        face = al[3:n + 4]
        left = left_q + (1.0 - c) * (
            face - left_q - c * (al[2:n + 3] + face - (left_q + left_q)))
        right = right_q + (1.0 + c) * (
            face - right_q + c * (face + al[4:n + 5] - (right_q + right_q)))
        return jnp.where(positive, left, right)

    if order == -5:
        all_bl, all_br = bl[2:n + 4], br[2:n + 4]
        b0 = all_bl + all_br
        da = all_br - all_bl
        a4 = -3.0 * b0
        interior = jnp.abs(da) < -a4
        safe_a4 = jnp.where(interior, a4, 1.0)
        fmin = q[2:n + 4] + (0.25 / safe_a4) * da**2 + a4 * (1.0 / 12.0)
        change = interior & (fmin < 0.0)
        opposite = all_bl * all_br < 0.0
        flat = change & ~opposite
        new_br = jnp.where(flat, 0.0,
                           jnp.where(change & (da > 0.0), -2.0 * all_bl, all_br))
        new_bl = jnp.where(flat, 0.0,
                           jnp.where(change & (da <= 0.0), -2.0 * all_br, all_bl))
        bl = bl.at[2:n + 4].set(new_bl)
        br = br.at[2:n + 4].set(new_br)
        left_bl, right_bl = bl[2:n + 3], bl[3:n + 4]
        left_br, right_br = br[2:n + 3], br[3:n + 4]

    left_b0 = left_bl + left_br
    right_b0 = right_bl + right_br
    left_flux = left_q + (1.0 - c) * (left_br - c * left_b0)
    right_flux = right_q + (1.0 + c) * (right_bl + c * right_b0)
    selected = jnp.where(positive, left_flux, right_flux)
    donor = jnp.where(positive, left_q, right_q)

    if order >= 8:
        return selected
    if order == 7 or order == 5 or order == -5:
        flag = (left_bl * left_br < 0.0) | (right_bl * right_br < 0.0)
    elif magnitude == 1:
        flag = ((jnp.abs(lim_fac * left_b0) < jnp.abs(left_bl - left_br))
                | (jnp.abs(lim_fac * right_b0) < jnp.abs(right_bl - right_br)))
    elif magnitude == 3 or magnitude == 4:
        l5 = jnp.abs(left_b0) < jnp.abs(left_bl - left_br)
        r5 = jnp.abs(right_b0) < jnp.abs(right_bl - right_br)
        l6 = 3.0 * jnp.abs(left_b0) < jnp.abs(left_bl - left_br)
        r6 = 3.0 * jnp.abs(right_b0) < jnp.abs(right_bl - right_br)
        flag = jnp.where(positive, l5 | r6, l6 | r5) if magnitude == 3 else (l5 & r5) | l6 | r6
    else:
        flags = 3.0 * jnp.abs(bl + br) < jnp.abs(bl - br)
        if boundary:
            flags = flags.at[2:4].set(bl[2:4] * br[2:4] < 0.0)
            flags = flags.at[n + 2:n + 4].set(
                bl[n + 2:n + 4] * br[n + 2:n + 4] < 0.0)
        flag = flags[2:n + 3] | flags[3:n + 4]
    return jnp.where(flag, selected, donor)


@partial(jax.jit, static_argnames=('axis', 'order', 'nested', 'grid_type'))
def compute(q, c, spacing, *, axis, order, nested, grid_type, lim_fac):
    """Resident-input JAX path, returning an array shaped like c."""
    if axis == 0:
        return _kernel(q, c, spacing, order, nested, grid_type, lim_fac)
    if axis == 1:
        return jnp.moveaxis(
            _kernel(jnp.moveaxis(q, 1, 0), jnp.moveaxis(c, 1, 0),
                    jnp.moveaxis(spacing, 1, 0), order, nested, grid_type, lim_fac),
            0, 1)
    raise ValueError('axis must be 0 or 1')


def checked_compute(q, c, spacing, *, axis, order, nested, grid_type, lim_fac):
    """Validate a normalized NumPy tile and call the resident-input path."""
    if not all(isinstance(a, np.ndarray) for a in (q, c, spacing)):
        raise TypeError('q, c, and spacing must be NumPy arrays')
    if axis not in (0, 1):
        raise ValueError('axis must be 0 or 1')
    if order not in tuple(range(1, 14)) + tuple(range(-6, 0)):
        raise ValueError('unsupported order')
    if grid_type not in (0, 3):
        raise ValueError('grid_type must be 0 or 3')
    if not isinstance(nested, (bool, np.bool_)):
        raise TypeError('nested must be boolean')
    if not all(a.ndim == 2 for a in (q, c, spacing)):
        raise ValueError('all arrays must be two-dimensional')
    if q.shape != spacing.shape:
        raise ValueError('q and spacing must have the same shape')
    if q.shape[axis] != c.shape[axis] + 5 or c.shape[axis] < 7:
        raise ValueError('expected n+6 cells, n+1 faces, and n>=6')
    if q.shape[1 - axis] != c.shape[1 - axis]:
        raise ValueError('the other dimension must match')
    if q.dtype not in (np.dtype('float32'), np.dtype('float64')):
        raise TypeError('q must be float32 or float64')
    if c.dtype != q.dtype or spacing.dtype != q.dtype:
        raise TypeError('all array dtypes must match')
    if not np.all(np.isfinite(q)) or not np.all(np.isfinite(c)):
        raise ValueError('q and c must be finite')
    if not np.all(np.isfinite(spacing)) or not np.all(spacing > 0):
        raise ValueError('spacing must be finite and positive')
    if np.any(np.abs(c) > 1):
        raise ValueError('Courant numbers must satisfy |c|<=1')
    if not np.isfinite(lim_fac) or lim_fac != 1.5:
        raise ValueError('lim_fac must be 1.5')
    return compute(jnp.asarray(q), jnp.asarray(c), jnp.asarray(spacing),
                   axis=axis, order=order, nested=bool(nested),
                   grid_type=grid_type,
                   lim_fac=jnp.asarray(lim_fac, dtype=q.dtype))
