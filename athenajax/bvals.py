"""Ghost zones: MeshBlock exchange (SendU/RecvU), physical BCs (bvals/physics/hydro_bcs.cpp)
and the user BC constant_bcs of pgen/kh_radiative_cooling.cpp."""
from __future__ import annotations

import jax.numpy as jnp

from .config import IDN, IEN, IM2, IVX, IVY, IVZ, Consts
from .eos import cons_to_prim, prim_to_cons


def exchange(u0, mesh):
    """Fill the ghost zones of every MeshBlock with the active cells of its neighbours
    (faces and corners, periodic in x1). Ghost cells beyond a non-periodic physical
    boundary are left unchanged."""
    act = u0[:, :, mesh.js:mesh.je + 1, mesh.is_:mesh.ie + 1]
    flat = jnp.moveaxis(act, 1, 0).reshape(act.shape[1], -1)      # (nvar, nmb*nb2*nb1)
    idx = mesh.exch_index
    valid = idx >= 0
    g = flat[:, jnp.asarray(idx.clip(0))]                         # (nvar, nmb, nj, ni)
    return jnp.where(jnp.asarray(valid)[:, None], jnp.moveaxis(g, 0, 1), u0)


def _set_rows(a, row, values, mask):
    """a[m, :, row, :] = values[m] for the MeshBlocks where mask[m]."""
    return a.at[:, :, row, :].set(jnp.where(jnp.asarray(mask)[:, None, None], values,
                                            a[:, :, row, :]))


def hydro_bcs(u0, mesh):
    """MeshBoundaryValues::HydroBCs for the x2 boundaries (reflect only; periodic x1 is
    handled by exchange): rows js-1-j <- js+j (IM2 negated) on blocks with a reflecting
    inner x2 face, likewise for the outer face, over all i."""
    js, je, ng = mesh.js, mesh.je, mesh.ng
    sign = jnp.ones(u0.shape[1]).at[IM2].set(-1.0)[None, :, None]

    def reflect(src):
        return jnp.where(sign < 0.0, -src, src)       # exact negation of the 2-momentum
    if mesh.inner_x2_reflect.any():
        for j in range(ng):
            u0 = _set_rows(u0, js - j - 1, reflect(u0[:, :, js + j, :]), mesh.inner_x2_reflect)
    if mesh.outer_x2_reflect.any():
        for j in range(ng):
            u0 = _set_rows(u0, je + j + 1, reflect(u0[:, :, je - j, :]), mesh.outer_x2_reflect)
    return u0


def constant_bcs(u0, w0, c: Consts, mesh, nhydro: int):
    """constant_bcs of pgen/kh_radiative_cooling.cpp, on every MeshBlock:
    ConsToPrim on rows js-ng..js and je..je+ng; set the primitives of the x2 ghost rows of
    blocks whose x2 face is 'user' (cold/hot phase, vy and vz copied from the first/last
    active row); PrimToCons on the x2 ghost rows js-ng..js-1 and je+1..je+ng.
    Returns (u0, w0)."""
    js, je, ng = mesh.js, mesh.je, mesh.ng
    # ConsToPrim over the x2 ghost rows and the first/last active row, on every MeshBlock
    u0, w0 = cons_to_prim(u0, w0, c, nhydro, js - ng, js)
    u0, w0 = cons_to_prim(u0, w0, c, nhydro, je, je + ng)

    gm1 = c.gamma - 1.0
    nvar = w0.shape[1]

    def ghost_row(d, vx, vy, vz, s):
        e = c.pressure / gm1
        n = vy.shape[-1]
        rows = [jnp.broadcast_to(d, vy.shape), jnp.broadcast_to(vx, vy.shape), vy, vz,
                jnp.broadcast_to(e, vy.shape)]
        rows += [jnp.broadcast_to(s, vy.shape)] * (nvar - nhydro)
        del n
        order = [IDN, IVX, IVY, IVZ, IEN] + list(range(nhydro, nvar))
        out = [None] * nvar
        for k, r in zip(order, rows):
            out[k] = r
        return jnp.stack(out, axis=1)

    if mesh.inner_x2_user.any():
        row = ghost_row(c.rho_cold, c.vx_cold, w0[:, IVY, js, :], w0[:, IVZ, js, :],
                        c.scalar_cold)
        for j in range(ng):
            w0 = _set_rows(w0, js - j - 1, row, mesh.inner_x2_user)
    if mesh.outer_x2_user.any():
        row = ghost_row(c.rho_hot, c.vx_hot, w0[:, IVY, je, :], w0[:, IVZ, je, :],
                        c.scalar_hot)
        for j in range(ng):
            w0 = _set_rows(w0, je + j + 1, row, mesh.outer_x2_user)

    # PrimToCons on the x2 ghost rows of every MeshBlock
    u0 = prim_to_cons(w0, u0, nhydro, js - ng, js - 1)
    u0 = prim_to_cons(w0, u0, nhydro, je + 1, je + ng)
    return u0, w0


def apply_physical_bcs(u0, w0, c: Consts, mesh, nhydro: int, user_bcs: bool = True):
    """Hydro::ApplyPhysicalBCs: hydro_bcs, then the user BC function. Returns (u0, w0)."""
    u0 = hydro_bcs(u0, mesh)
    if user_bcs:
        u0, w0 = constant_bcs(u0, w0, c, mesh, nhydro)
    return u0, w0
