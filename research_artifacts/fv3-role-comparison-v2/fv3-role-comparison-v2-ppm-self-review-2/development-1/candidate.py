# SPDX-License-Identifier: LGPL-3.0-or-later
# Translation of reconstruction and flux calculation in FV3 tp_core_mod.
# The supplied FV3 source is distributed under the GNU Lesser General Public
# License, version 3 or later.
"""JAX translation of the pinned FV3 xppm/yppm reconstruction kernels."""

import jax
import jax.numpy as jnp


def _put(a, lo, hi, value):
    """Set an inclusive Fortran cell-index interval (q starts at -2)."""
    return a.at[lo + 2:hi + 3].set(value)


def _get(a, lo, hi):
    return a[lo + 2:hi + 3]


def _pert(a0, bl, br, iv, z, two, three, quarter, r12):
    if iv == 0:
        a4 = -three * (br + bl)
        da = br - bl
        interior = jnp.abs(da) < -a4
        safe_a4 = jnp.where(interior, a4, jnp.ones_like(a4))
        fmin = a0 + quarter / safe_a4 * da ** 2 + a4 * r12
        fix = (a0 > z) & interior & (fmin < z)
        flatten = fix & (br > z) & (bl > z)
        new_br = jnp.where(flatten, z, jnp.where(fix & (da > z), -two * bl, br))
        new_bl = jnp.where(flatten, z, jnp.where(fix & (da <= z), -two * br, bl))
        new_br = jnp.where(a0 <= z, z, new_br)
        new_bl = jnp.where(a0 <= z, z, new_bl)
        return new_bl, new_br
    opposite = bl * br < z
    da = bl - br
    da2 = da ** 2
    a6da = three * (bl + br) * da
    new_br = jnp.where(a6da < -da2, -two * bl, br)
    new_bl = jnp.where(a6da > da2, -two * br, bl)
    return jnp.where(opposite, new_bl, z), jnp.where(opposite, new_br, z)


def _kernel(q, c, spacing, order, nested, grid_type, lim_fac):
    # The first dimension is the reconstruction direction. Fortran cell index
    # k maps to Python index k+2. The second dimension contains separate rows.
    n = c.shape[0] - 1
    dtype = q.dtype
    R = lambda value: jnp.asarray(value, dtype=dtype)
    z, one, two, three = R(0), R(1), R(2), R(3)
    half, quarter = R(0.5), R(0.25)
    p1, p2 = R(7) / R(12), -one / R(12)
    c1, c2, c3 = -two / R(14), R(11) / R(14), R(5) / R(14)
    s11, s14, s15 = R(11) / R(14), R(4) / R(7), R(3) / R(14)
    r3, r12 = one / three, one / R(12)
    ppm_fac, near_zero = R(1.5), R(1e-25)
    lim_fac = R(lim_fac)
    al = jnp.zeros_like(q)
    bl = jnp.zeros_like(q)
    br = jnp.zeros_like(q)
    dm = jnp.zeros_like(q)
    edge = (not nested) and grid_type < 3
    start = 3 if edge else 0
    end_low = n - 1 if edge else n + 2
    end_high = n - 2 if edge else n + 1
    magnitude = abs(order)

    def boundary_value(a, b):
        # Interface between cells a and b=a+1, using their outer neighbors.
        left = ((two * _get(spacing, a, a) + _get(spacing, a-1, a-1))
                * _get(q, a, a) - _get(spacing, a, a) * _get(q, a-1, a-1))
        left = left / (_get(spacing, a-1, a-1) + _get(spacing, a, a))
        right = ((two * _get(spacing, b, b) + _get(spacing, b+1, b+1))
                 * _get(q, b, b) - _get(spacing, b, b) * _get(q, b+1, b+1))
        right = right / (_get(spacing, b, b) + _get(spacing, b+1, b+1))
        return half * (left + right)

    if order < 7:
        al = _put(al, start, end_low,
                  p1 * (_get(q, start-1, end_low-1) + _get(q, start, end_low))
                  + p2 * (_get(q, start-2, end_low-2) + _get(q, start+1, end_low+1)))
        if edge:
            al = _put(al, 0, 0, c1*_get(q,-2,-2) + c2*_get(q,-1,-1) + c3*_get(q,0,0))
            al = _put(al, 1, 1, boundary_value(0, 1))
            al = _put(al, 2, 2, c3*_get(q,1,1) + c2*_get(q,2,2) + c1*_get(q,3,3))
            al = _put(al, n, n, c1*_get(q,n-2,n-2) + c2*_get(q,n-1,n-1) + c3*_get(q,n,n))
            al = _put(al, n+1, n+1, boundary_value(n, n+1))
            al = _put(al, n+2, n+2, c3*_get(q,n+1,n+1) + c2*_get(q,n+2,n+2) + c1*_get(q,n+3,n+3))
        if order < 0:
            al = _put(al, 0, n+2, jnp.maximum(z, _get(al,0,n+2)))
        if magnitude == 2:
            qleft, qright = _get(q,0,n), _get(q,1,n+1)
            ac = _get(al,1,n+1)
            positive = qleft + (one-c)*(ac-qleft-c*(_get(al,0,n)+ac-(qleft+qleft)))
            negative = qright + (one+c)*(ac-qright+c*(ac+_get(al,2,n+2)-(qright+qright)))
            return jnp.where(c > z, positive, negative)

        bl = _put(bl, 0, n+1, _get(al,0,n+1)-_get(q,0,n+1))
        br = _put(br, 0, n+1, _get(al,1,n+2)-_get(q,0,n+1))
        b0 = bl + br
        if magnitude == 1:
            mask = jnp.abs(lim_fac*b0) < jnp.abs(bl-br)
        elif magnitude in (3, 4):
            mask = jnp.abs(b0) < jnp.abs(bl-br)
            strict = three*jnp.abs(b0) < jnp.abs(bl-br)
        elif order in (5, -5):
            mask = bl*br < z
            if order == -5:
                da = br-bl
                a4 = -three*b0
                interior = jnp.abs(da) < -a4
                safe_a4 = jnp.where(interior, a4, jnp.ones_like(a4))
                fmin = q + quarter/safe_a4 * da**2 + a4*r12
                fix = interior & (fmin < z)
                flat = fix & ~mask
                new_br = jnp.where(flat, z, jnp.where(fix & (da > z), -two*bl, br))
                new_bl = jnp.where(flat, z, jnp.where(fix & mask & (da <= z), -two*br, bl))
                bl, br = new_bl, new_br
                b0 = bl+br
        else:
            mask = three*jnp.abs(b0) < jnp.abs(bl-br)
            if edge:
                for k in (0, 1, n, n+1):
                    mask = mask.at[k+2:k+3].set(_get(bl,k,k)*_get(br,k,k) < z)
        left = _get(q,0,n)
        right = _get(q,1,n+1)
        pos_corr = (one-c)*(_get(br,0,n)-c*_get(b0,0,n))
        neg_corr = (one+c)*(_get(bl,1,n+1)+c*_get(b0,1,n+1))
        upwind = jnp.where(c > z, left, right)
        correction = jnp.where(c > z, pos_corr, neg_corr)
        if magnitude == 3:
            use_pos = _get(mask,0,n) | _get(strict,1,n+1)
            use_neg = _get(strict,0,n) | _get(mask,1,n+1)
            use = jnp.where(c > z, use_pos, use_neg)
        elif magnitude == 4:
            use = (_get(mask,0,n) & _get(mask,1,n+1)) | _get(strict,0,n) | _get(strict,1,n+1)
        else:
            use = _get(mask,0,n) | _get(mask,1,n+1)
        return jnp.where(use, upwind+correction, upwind)

    xt = quarter*(_get(q,0,n+3)-_get(q,-2,n+1))
    center = _get(q,-1,n+2)
    mag = jnp.minimum(jnp.abs(xt), jnp.maximum(jnp.maximum(_get(q,-2,n+1),center),_get(q,0,n+3))-center)
    mag = jnp.minimum(mag, center-jnp.minimum(jnp.minimum(_get(q,-2,n+1),center),_get(q,0,n+3)))
    dm = _put(dm,-1,n+2,jnp.where(xt < z,-mag,mag))
    al = _put(al,start,end_high+1,
              half*(_get(q,start-1,end_high)+_get(q,start,end_high+1))
              + r3*(_get(dm,start-1,end_high)-_get(dm,start,end_high+1)))
    base_bl = _get(al,start,end_high)-_get(q,start,end_high)
    base_br = _get(al,start+1,end_high+1)-_get(q,start,end_high)
    dmc = _get(dm,start,end_high)
    if order in (8, 11):
        scale = two if order == 8 else ppm_fac
        slope = scale*dmc
        left_mag = jnp.minimum(jnp.abs(slope),jnp.abs(base_bl))
        right_mag = jnp.minimum(jnp.abs(slope),jnp.abs(base_br))
        value_bl = -jnp.where(slope < z,-left_mag,left_mag)
        value_br = jnp.where(slope < z,-right_mag,right_mag)
    elif order == 10:
        dq = two*(_get(q,start-1,end_high+2)-_get(q,start-2,end_high+1))
        # dq corresponds to indices start-2 through end_high+1.
        def D(lo, hi):
            return dq[lo-(start-2):hi-(start-2)+1]
        quiet = jnp.abs(_get(dm,start-1,end_high-1))+jnp.abs(dmc)+jnp.abs(_get(dm,start+1,end_high+1)) < near_zero
        steep = jnp.abs(three*(base_bl+base_br)) > jnp.abs(base_bl-base_br)
        pmp2 = D(start-1,end_high-1)
        lac2 = pmp2-R(0.75)*D(start-2,end_high-2)
        limited_br = jnp.minimum(jnp.maximum(jnp.maximum(z,pmp2),lac2),
                                 jnp.maximum(base_br,jnp.minimum(jnp.minimum(z,pmp2),lac2)))
        pmp1 = -D(start,end_high)
        lac1 = pmp1+R(0.75)*D(start+1,end_high+1)
        limited_bl = jnp.minimum(jnp.maximum(jnp.maximum(z,pmp1),lac1),
                                 jnp.maximum(base_bl,jnp.minimum(jnp.minimum(z,pmp1),lac1)))
        value_bl = jnp.where(quiet,z,jnp.where(steep,limited_bl,base_bl))
        value_br = jnp.where(quiet,z,jnp.where(steep,limited_br,base_br))
    elif order in (7,12):
        da = base_br-base_bl
        a4 = -three*(base_bl+base_br)
        interior = jnp.abs(da) < -a4
        safe_a4 = jnp.where(interior,a4,jnp.ones_like(a4))
        fmin = _get(q,start,end_high)+quarter/safe_a4*da**2+a4*r12
        fix = interior & (fmin < z)
        flat = fix & (base_bl*base_br > z)
        value_br = jnp.where(flat,z,jnp.where(fix & (da > z),-two*base_bl,base_br))
        value_bl = jnp.where(flat,z,jnp.where(fix & (da <= z),-two*base_br,base_bl))
    else:
        value_bl, value_br = base_bl, base_br
    if order in (9,13):
        value_bl,value_br = _pert(_get(q,start,end_high),value_bl,value_br,0,z,two,three,quarter,r12)
    bl = _put(bl,start,end_high,value_bl)
    br = _put(br,start,end_high,value_br)

    if edge:
        bl = _put(bl,0,0,s14*_get(dm,-1,-1)+s11*(_get(q,-1,-1)-_get(q,0,0)))
        bound = boundary_value(0,1)
        bound = jnp.maximum(bound,jnp.minimum(jnp.minimum(_get(q,-1,-1),_get(q,0,0)),jnp.minimum(_get(q,1,1),_get(q,2,2))))
        bound = jnp.minimum(bound,jnp.maximum(jnp.maximum(_get(q,-1,-1),_get(q,0,0)),jnp.maximum(_get(q,1,1),_get(q,2,2))))
        br = _put(br,0,0,bound-_get(q,0,0))
        bl = _put(bl,1,1,bound-_get(q,1,1))
        bound = s15*_get(q,1,1)+s11*_get(q,2,2)-s14*_get(dm,2,2)
        br = _put(br,1,1,bound-_get(q,1,1))
        bl = _put(bl,2,2,bound-_get(q,2,2))
        br = _put(br,2,2,_get(al,3,3)-_get(q,2,2))
        west_bl,west_br = _pert(_get(q,0,2),_get(bl,0,2),_get(br,0,2),1,z,two,three,quarter,r12)
        bl,br = _put(bl,0,2,west_bl),_put(br,0,2,west_br)

        bl = _put(bl,n-1,n-1,_get(al,n-1,n-1)-_get(q,n-1,n-1))
        bound = s15*_get(q,n,n)+s11*_get(q,n-1,n-1)+s14*_get(dm,n-1,n-1)
        br = _put(br,n-1,n-1,bound-_get(q,n-1,n-1))
        bl = _put(bl,n,n,bound-_get(q,n,n))
        bound = boundary_value(n,n+1)
        bound = jnp.maximum(bound,jnp.minimum(jnp.minimum(_get(q,n-1,n-1),_get(q,n,n)),jnp.minimum(_get(q,n+1,n+1),_get(q,n+2,n+2))))
        bound = jnp.minimum(bound,jnp.maximum(jnp.maximum(_get(q,n-1,n-1),_get(q,n,n)),jnp.maximum(_get(q,n+1,n+1),_get(q,n+2,n+2))))
        br = _put(br,n,n,bound-_get(q,n,n))
        bl = _put(bl,n+1,n+1,bound-_get(q,n+1,n+1))
        br = _put(br,n+1,n+1,s11*(_get(q,n+2,n+2)-_get(q,n+1,n+1))-s14*_get(dm,n+2,n+2))
        east_bl,east_br = _pert(_get(q,n-1,n+1),_get(bl,n-1,n+1),_get(br,n-1,n+1),1,z,two,three,quarter,r12)
        bl,br = _put(bl,n-1,n+1,east_bl),_put(br,n-1,n+1,east_br)

    qleft,qright = _get(q,0,n),_get(q,1,n+1)
    pos_corr = (one-c)*(_get(br,0,n)-c*(_get(bl,0,n)+_get(br,0,n)))
    neg_corr = (one+c)*(_get(bl,1,n+1)+c*(_get(bl,1,n+1)+_get(br,1,n+1)))
    upwind = jnp.where(c > z,qleft,qright)
    correction = jnp.where(c > z,pos_corr,neg_corr)
    if order == 7:
        mask = bl*br < z
        use = _get(mask,0,n) | _get(mask,1,n+1)
        return jnp.where(use,upwind+correction,upwind)
    return upwind+correction


def checked_compute(q, c, spacing, *, axis, order, nested, grid_type, lim_fac):
    """Compute normalized FV3 PPM face values along axis 0 or 1.

    q and spacing have n+6 entries along axis; c has n+1. The other
    dimension is shared. The returned JAX array has the shape of c.
    This wrapper checks concrete inputs before calling the JAX kernel.
    """
    cpu = jax.devices('cpu')[0]
    q = jax.device_put(q, cpu)
    c = jax.device_put(c, cpu)
    spacing = jax.device_put(spacing, cpu)
    if q.dtype not in (jnp.dtype('float32'),jnp.dtype('float64')):
        raise TypeError('q must be float32 or float64')
    if c.dtype != q.dtype or spacing.dtype != q.dtype:
        raise TypeError('q, c, and spacing must have the same dtype')
    if axis not in (0,1) or q.ndim != 2 or c.ndim != 2 or spacing.ndim != 2:
        raise ValueError('axis must be 0 or 1 and inputs must be two dimensional')
    if order not in tuple(range(1,14))+tuple(range(-6,0)):
        raise ValueError('unsupported order')
    if grid_type not in (0,3):
        raise ValueError('grid_type must be 0 or 3')
    if not isinstance(nested,bool):
        raise TypeError('nested must be bool')
    if axis == 1:
        q,c,spacing = jnp.swapaxes(q,0,1),jnp.swapaxes(c,0,1),jnp.swapaxes(spacing,0,1)
    n = c.shape[0]-1
    if n < 6 or q.shape != spacing.shape or q.shape[0] != n+6 or q.shape[1] != c.shape[1]:
        raise ValueError('incompatible normalized tile shapes')
    if not bool(jnp.all(spacing > 0)) or not bool(jnp.all(jnp.abs(c) <= 1)):
        raise ValueError('spacing must be positive and abs(c) must not exceed one')
    result = _kernel(q,c,spacing,order,nested,grid_type,lim_fac)
    result = jnp.swapaxes(result,0,1) if axis == 1 else result
    return jax.device_put(result, cpu)
