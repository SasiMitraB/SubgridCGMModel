"""Time step: Hydro::NewTimeStep (hydro/hydro_newdt.cpp) and Mesh::NewTimeStep
(mesh/mesh.cpp)."""
from __future__ import annotations

import jax.numpy as jnp

from .config import IDN, IEN, IVX, IVY, Consts
from .eos import ideal_gas_pressure, sound_speed


def std_min(a, b):
    """std::min(a, b) = (b < a) ? b : a."""
    return jnp.where(b < a, b, a)


def hydro_newdt(w0, c: Consts, mesh):
    """min over active cells of dx1/(|vx| + cs) and dx2/(|vy| + cs), then the smaller of
    the two (2D). As in cooling_newdt, the Kokkos::Min reductions ignore NaN."""
    w = w0[:, :, mesh.js:mesh.je + 1, mesh.is_:mesh.ie + 1]
    p = ideal_gas_pressure(w[:, IEN], c)
    cs = sound_speed(w[:, IDN], p, c)
    max_dv1 = jnp.abs(w[:, IVX]) + cs
    max_dv2 = jnp.abs(w[:, IVY]) + cs
    dt1 = jnp.nanmin(c.dx1[:, None, None] / max_dv1)
    dt2 = jnp.nanmin(c.dx2[:, None, None] / max_dv2)
    return std_min(dt1, dt2)


def mesh_newdt(dt, dtnew_hydro, dtnew_src, time, c: Consts, ism_cooling: bool = True):
    """Mesh::NewTimeStep: dt = min(2 dt, cfl*dtnew_hydro, cfl*dtnew_src), clipped so that
    time + dt does not pass tlim."""
    dt_cycle = 2.0 * dt
    dt_cycle = std_min(dt_cycle, c.cfl * dtnew_hydro)
    if ism_cooling:
        dt_cycle = std_min(dt_cycle, c.cfl * dtnew_src)
    clip = (time < c.tlim) & ((time + dt_cycle) > c.tlim)
    return jnp.where(clip, c.tlim - time, dt_cycle)
