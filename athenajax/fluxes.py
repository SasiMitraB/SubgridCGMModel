"""Hydro::CalculateFluxes (hydro/hydro_fluxes.cpp) for PLM (or ENO) + HLLC, 2D, no FOFC."""
from __future__ import annotations

import jax.numpy as jnp

from .config import IDN, IEN, IM1, IM2, IM3, IVX, IVY, Consts
from .reconstruct import recon_x1, recon_x2
from .riemann import hllc_dir, scalar_flux
from .update import rk_update


def _sweep(wl, wr, ivx, c, nhydro):
    f = hllc_dir(tuple(wl[:, n] for n in range(nhydro)),
                 tuple(wr[:, n] for n in range(nhydro)), ivx, c)
    s = [scalar_flux(f[IDN], wl[:, n], wr[:, n]) for n in range(nhydro, wl.shape[1])]
    return jnp.stack(list(f) + s, axis=1)


def calculate_fluxes(w0, c: Consts, mesh, nhydro: int, recon: str = "plm"):
    """Fluxes of all conserved variables (hydro + passive scalars).

    Returns (x1f, x2f): x1f (nmb, nvar, nb2, nb1+1) at faces i = is..ie+1, rows js..je;
    x2f (nmb, nvar, nb2+1, nb1) at faces j = js..je+1, columns is..ie."""
    wl, wr = recon_x1(w0, mesh, recon)
    x1f = _sweep(wl, wr, IVX, c, nhydro)
    wl, wr = recon_x2(w0, mesh, recon)
    x2f = _sweep(wl, wr, IVY, c, nhydro)
    return x1f, x2f


def fofc(w0, u0, u1, x1f, x2f, gam0, gam1, beta_dt, c: Consts, mesh, nhydro: int):
    """First-order flux correction (Hydro::FOFC, hydro/hydro_fofc.cpp), one pass: predict
    the stage update with the high-order fluxes; in active cells where it would trigger the
    density or pressure floor of ConsToPrim (rho <= dfloor, e <= pfloor / (gamma - 1)),
    replace the fluxes on all faces of the cell by first-order ones (HLLC of the cell-centred
    states, where AthenaK uses LLF). Returns (x1f, x2f, flagged (nmb, nb2, nb1))."""
    js, je, is_, ie = mesh.js, mesh.je, mesh.is_, mesh.ie
    ut = rk_update(u0, u1, x1f, x2f, gam0, gam1, beta_dt, c, mesh)[:, :, js:je + 1, is_:ie + 1]
    d = ut[:, IDN]
    e = ut[:, IEN] - 0.5 * (ut[:, IM1] ** 2 + ut[:, IM2] ** 2 + ut[:, IM3] ** 2) / d
    bad = (d <= c.dfloor) | ~(e > c.pfloor / (c.gamma - 1.0))     # NaN counts as bad
    # flags of the ghost cells filled by exchange (periodic x1, block neighbours), so a face
    # shared across a block boundary is corrected on both sides
    idx = jnp.asarray(mesh.exch_index)
    full = jnp.where(idx >= 0, bad.reshape(-1)[jnp.maximum(idx, 0)], False)
    full = full.at[:, js:je + 1, is_:ie + 1].set(bad)
    b1 = full[:, js:je + 1, is_ - 1:ie + 2]
    f1 = (b1[..., :-1] | b1[..., 1:])[:, None]                   # x1 faces is..ie+1
    b2 = full[:, js - 1:je + 2, is_:ie + 1]
    f2 = (b2[:, :-1] | b2[:, 1:])[:, None]                       # x2 faces js..je+1
    lo1, lo2 = calculate_fluxes(w0, c, mesh, nhydro, "dc")
    return jnp.where(f1, lo1, x1f), jnp.where(f2, lo2, x2f), bad
