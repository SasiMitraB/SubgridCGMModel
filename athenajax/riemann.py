"""HLLC Riemann solver for ideal hydro: hydro/rsolvers/hllc_hyd.hpp."""
from __future__ import annotations

import jax.numpy as jnp

from .config import IDN, IEN, IVX, Consts
from .eos import ideal_gas_pressure, sound_speed
from .xla import keep


def hllc(wl, wr, c: Consts):
    """HLLC<ivx> in face-normal components.

    wl, wr = (d, vn, vt1, vt2, e) with vn the face-normal velocity, vt1 = v[ivy] and
    vt2 = v[ivz] (ivy, ivz the cyclic successors of ivx) and e the internal energy density.
    Returns the fluxes (f_d, f_mn, f_mt1, f_mt2, f_e)."""
    wl_idn, wl_ivx, wl_ivy, wl_ivz, wl_e = wl
    wr_idn, wr_ivx, wr_ivy, wr_ivz, wr_e = wr
    igm1 = 1.0 / (c.gamma - 1.0)
    alpha = (c.gamma + 1.0) / (2.0 * c.gamma)

    wl_ipr = ideal_gas_pressure(wl_e, c)
    wr_ipr = ideal_gas_pressure(wr_e, c)

    # PVRS middle-state estimates (Toro 10.5.2)
    qa = sound_speed(wl_idn, wl_ipr, c)
    qb = sound_speed(wr_idn, wr_ipr, c)
    el = wl_ipr * igm1 + 0.5 * wl_idn * (wl_ivx * wl_ivx + wl_ivy * wl_ivy + wl_ivz * wl_ivz)
    er = wr_ipr * igm1 + 0.5 * wr_idn * (wr_ivx * wr_ivx + wr_ivy * wr_ivy + wr_ivz * wr_ivz)
    qc = 0.25 * (wl_idn + wr_idn) * (qa + qb)
    qd = 0.5 * (wl_ipr + wr_ipr + (wl_ivx - wr_ivx) * qc)  # P_mid

    # sqrt arguments made safe in the unused branch (keeps NaN out of gradients)
    shl, shr = qd <= wl_ipr, qd <= wr_ipr
    qe = jnp.where(shl, 1.0, jnp.sqrt(jnp.where(shl, 1.0, 1.0 + alpha * ((qd / wl_ipr) - 1.0))))
    qf = jnp.where(shr, 1.0, jnp.sqrt(jnp.where(shr, 1.0, 1.0 + alpha * ((qd / wr_ipr) - 1.0))))

    # max/min wave speeds
    al = wl_ivx - qa * qe
    ar = wr_ivx + qb * qf
    bp = jnp.where(ar > 0.0, ar, 1.0e-20)
    bm = jnp.where(al < 0.0, al, -1.0e-20)

    # contact wave speed and pressure
    vxl = wl_ivx - al
    vxr = wr_ivx - ar
    tl = wl_ipr + vxl * wl_idn * wl_ivx
    tr = wr_ipr + vxr * wr_idn * wr_ivx
    ml = wl_idn * vxl
    mr = -(wr_idn * vxr)
    # keep(): am is divided again below; XLA would fold (A/B)/C into A/(B*C)
    am = keep((tl - tr) / (ml + mr))
    cp = (ml * tr + mr * tl) / (ml + mr)
    cp = jnp.where(cp > 0.0, cp, 0.0)

    # L/R fluxes along bm and bp
    ql = wl_idn * (wl_ivx - bm)
    qr = wr_idn * (wr_ivx - bp)
    fl_d, fr_d = ql, qr
    fl_mx = ql * wl_ivx + wl_ipr
    fr_mx = qr * wr_ivx + wr_ipr
    fl_my, fr_my = ql * wl_ivy, qr * wr_ivy
    fl_mz, fr_mz = ql * wl_ivz, qr * wr_ivz
    fl_e = el * (wl_ivx - bm) + wl_ipr * wl_ivx
    fr_e = er * (wr_ivx - bp) + wr_ipr * wr_ivx

    # flux weights
    pos = am >= 0.0
    wc = jnp.where(pos, am / (am - bm), 0.0)
    wd = jnp.where(pos, 0.0, -am / (bp - am))
    we = jnp.where(pos, -bm / (am - bm), bp / (bp - am))

    return (wc * fl_d + wd * fr_d,
            wc * fl_mx + wd * fr_mx + we * cp,
            wc * fl_my + wd * fr_my,
            wc * fl_mz + wd * fr_mz,
            wc * fl_e + wd * fr_e + we * cp * am)


def hllc_dir(wl, wr, ivx: int, c: Consts):
    """HLLC<ivx> on primitive tuples in AthenaK order wl = (d, vx, vy, vz, e).
    Returns the flux tuple in AthenaK order (IDN, IM1, IM2, IM3, IEN)."""
    ivy = IVX + ((ivx - IVX) + 1) % 3
    ivz = IVX + ((ivx - IVX) + 2) % 3
    perm = (IDN, ivx, ivy, ivz, IEN)
    f = hllc(tuple(wl[k] for k in perm), tuple(wr[k] for k in perm), c)
    out = [None] * 5
    for k, v in zip(perm, f):
        out[k] = v
    return tuple(out)


def scalar_flux(flx_d, wl_s, wr_s):
    """Upwind passive-scalar flux of Hydro::CalculateFluxes: flx_d*wl_s if flx_d >= 0,
    else flx_d*wr_s."""
    return jnp.where(flx_d >= 0.0, flx_d * wl_s, flx_d * wr_s)
