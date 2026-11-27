"""Ideal-gas EOS: eos/eos.hpp, eos/ideal_c2p_hyd.hpp and eos/ideal_hyd.cpp."""
from __future__ import annotations

import jax.numpy as jnp

from .config import IDN, IEN, IM1, IM2, IM3, Consts
from .xla import keep


def ideal_gas_pressure(eint, c: Consts):
    """EOS_Data::IdealGasPressure: (gamma - 1) eint."""
    return (c.gamma - 1.0) * eint


def sound_speed(d, p, c: Consts):
    """EOS_Data::IdealHydroSoundSpeed: sqrt(gamma p / d)."""
    return jnp.sqrt(c.gamma * p / d)


def single_c2p(u, c: Consts):
    """SingleC2P_IdealHyd. u = (d, mx, my, mz, e) arrays.

    Returns (u_out, w): u_out is the conserved state after the density/energy/temperature
    floors, w = (d, vx, vy, vz, e) the primitives (e is the internal energy density)."""
    ud, umx, umy, umz, ue = u
    efloor = c.pfloor / (c.gamma - 1.0)
    gm1 = c.gamma - 1.0

    # density floor, without changing momentum or energy
    ud = jnp.where(ud < c.dfloor, c.dfloor, ud)
    wd = ud
    di = 1.0 / ud
    wvx = di * umx
    wvy = di * umy
    wvz = di * umz

    # internal energy with floor; total energy corrected if needed
    e_k = 0.5 * di * (umx * umx + umy * umy + umz * umz)
    we = ue - e_k
    efl = we < efloor
    we = jnp.where(efl, efloor, we)
    ue = jnp.where(efl, efloor + e_k, ue)
    # temperature floor
    tfl = gm1 * we * di < c.tfloor
    we = jnp.where(tfl, wd * c.tfloor / gm1, we)
    ue = jnp.where(tfl, we + e_k, ue)
    # entropy floor (changes w.e only)
    # keep(): XLA rewrites A/pow(B,C) into A*pow(B,-C), and A/(B/C) into (A*C)/B
    spe_over_eps = keep(gm1 / keep(jnp.power(wd, gm1)))
    spe = spe_over_eps * we * di
    we = jnp.where(spe <= c.sfloor, wd * c.sfloor / spe_over_eps, we)
    return (ud, umx, umy, umz, ue), (wd, wvx, wvy, wvz, we)


def single_p2c(w):
    """SingleP2C_IdealHyd. w = (d, vx, vy, vz, e); returns u = (d, mx, my, mz, e)."""
    wd, wvx, wvy, wvz, we = w
    return (wd, wd * wvx, wd * wvy, wd * wvz,
            we + 0.5 * wd * (wvx * wvx + wvy * wvy + wvz * wvz))


def _rows(a, jl, ju):
    return slice(None) if jl is None else slice(jl, ju + 1)


def cons_to_prim(u0, w0, c: Consts, nhydro: int, jl: int | None = None,
                 ju: int | None = None):
    """IdealHydro::ConsToPrim(u0, w0, false, 0, ni-1, jl, ju, ...) on per-MeshBlock arrays
    (nmb, nvar, nj, ni): rows jl..ju (inclusive; default all), all i. Scalars are floored at
    zero in u0 and divided by the (floored) density. Returns (u0, w0)."""
    r = (slice(None), slice(None), _rows(u0, jl, ju))
    u = u0[r]
    (ud, umx, umy, umz, ue), w = single_c2p(
        (u[:, IDN], u[:, IM1], u[:, IM2], u[:, IM3], u[:, IEN]), c)
    s = u[:, nhydro:]
    s = jnp.where(s < 0.0, 0.0, s)                       # scalar floor
    ws = s / ud[:, None]
    u_new = jnp.concatenate([jnp.stack([ud, umx, umy, umz, ue], axis=1), s], axis=1)
    w_new = jnp.concatenate([jnp.stack(w, axis=1), ws], axis=1)
    return u0.at[r].set(u_new), w0.at[r].set(w_new)


def prim_to_cons(w0, u0, nhydro: int, jl: int | None = None, ju: int | None = None):
    """IdealHydro::PrimToCons(w0, u0, 0, ni-1, jl, ju, ...) on rows jl..ju. Returns u0."""
    r = (slice(None), slice(None), _rows(w0, jl, ju))
    w = w0[r]
    u = single_p2c((w[:, IDN], w[:, IM1], w[:, IM2], w[:, IM3], w[:, IEN]))
    us = w[:, IDN][:, None] * w[:, nhydro:]
    return u0.at[r].set(jnp.concatenate([jnp.stack(u, axis=1), us], axis=1))
