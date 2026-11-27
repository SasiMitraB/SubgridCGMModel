"""Hydro::CopyCons and Hydro::RKUpdate (hydro/hydro_tasks.cpp, hydro/hydro_update.cpp)."""
from __future__ import annotations

from .config import Consts


def rk_update(u0, u1, x1f, x2f, gam0, gam1, beta_dt, c: Consts, mesh):
    """u0 = gam0*u0 + gam1*u1 - beta_dt*divF on the active cells, with
    divF = (F1(i+1)-F1(i))/dx1 + (F2(j+1)-F2(j))/dx2 summed in that order. Ghost zones of
    u0 are returned unchanged."""
    dx1 = c.dx1[:, None, None, None]
    dx2 = c.dx2[:, None, None, None]
    divf = (x1f[..., 1:] - x1f[..., :-1]) / dx1
    divf = divf + (x2f[..., 1:, :] - x2f[..., :-1, :]) / dx2
    act = (slice(None), slice(None), slice(mesh.js, mesh.je + 1), slice(mesh.is_, mesh.ie + 1))
    return u0.at[act].set(gam0 * u0[act] + gam1 * u1[act] - beta_dt * divf)
