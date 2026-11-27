"""Time integration: Driver::Initialize / Driver::Execute (driver/driver.cpp) with the
hydro task list of hydro/hydro_tasks.cpp."""
from __future__ import annotations

from typing import NamedTuple

import jax
import jax.numpy as jnp

from .bvals import apply_physical_bcs, exchange
from .config import NHYDRO, Consts, Params, make_consts, parse_parameter_text
from .cooling import cooling_newdt, ism_cooling
from .eos import cons_to_prim
from .fluxes import calculate_fluxes
from .mesh import build_mesh
from .rst import read_rst
from .timestep import hydro_newdt, mesh_newdt
from .update import rk_update


class State(NamedTuple):
    u0: jax.Array      # (nmb, nvar, nj, ni) conserved variables incl. ghost zones
    w0: jax.Array      # (nmb, nvar, nj, ni) primitive variables incl. ghost zones
    time: jax.Array    # float64 scalar
    dt: jax.Array      # float64 scalar: time step of the next cycle
    ncycle: jax.Array  # int scalar


def initialize(u0, w0, time, dt, ncycle, c: Consts, params: Params, mesh) -> State:
    """Driver::Initialize for a run started from a restart file:
    InitBoundaryValuesAndPrimitives (exchange, physical BCs, ConsToPrim), then
    Hydro::NewTimeStep and Mesh::NewTimeStep starting from the stored dt.

    AthenaK writes restart files after time += dt but before Mesh::NewTimeStep, so the
    stored dt is that of the last completed cycle and this recomputation gives exactly the
    dt the uninterrupted run used next (for the file written at t = 0 it reproduces the
    stored value)."""
    u0 = jnp.asarray(u0, dtype=jnp.float64)
    w0 = jnp.asarray(w0, dtype=jnp.float64)
    time = jnp.asarray(time, dtype=jnp.float64)
    dt = jnp.asarray(dt, dtype=jnp.float64)
    u0 = exchange(u0, mesh)
    u0, w0 = apply_physical_bcs(u0, w0, c, mesh, NHYDRO)
    u0, w0 = cons_to_prim(u0, w0, c, NHYDRO)
    dts = cooling_newdt(w0, c, mesh) if params.ism_cooling else 0.0
    dt = mesh_newdt(dt, hydro_newdt(w0, c, mesh), dts, time, c, params.ism_cooling)
    return State(u0, w0, time, dt, jnp.asarray(ncycle, dtype=jnp.int32))


def stage(u0, u1, w0, dt, s: int, c: Consts, params: Params, mesh):
    """One stage (1-based s) of the "stagen" task list: CopyCons, Fluxes, RKUpdate,
    HydroSrcTerms, exchange, ApplyPhysicalBCs, ConToPrim. Returns (u0, u1, w0)."""
    if params.integrator not in ("rk1", "rk2", "rk3"):
        raise NotImplementedError(params.integrator)
    if s == 1:
        u1 = u0                                            # CopyCons
    x1f, x2f = calculate_fluxes(w0, c, mesh, NHYDRO)
    beta_dt = c.beta[s - 1] * dt
    u0 = rk_update(u0, u1, x1f, x2f, c.gam0[s - 1], c.gam1[s - 1], beta_dt, c, mesh)
    if params.ism_cooling:
        u0 = ism_cooling(w0, u0, beta_dt, c, mesh)         # HydroSrcTerms
    u0 = exchange(u0, mesh)
    u0, w0 = apply_physical_bcs(u0, w0, c, mesh, NHYDRO)
    u0, w0 = cons_to_prim(u0, w0, c, NHYDRO)
    return u0, u1, w0


def cycle(state: State, c: Consts, params: Params, mesh) -> State:
    """One cycle of Driver::Execute: all stages, Hydro::NewTimeStep after the last one,
    time += dt, ncycle += 1, Mesh::NewTimeStep."""
    u0, w0 = state.u0, state.w0
    u1 = u0
    for s in range(1, params.nstages + 1):
        u0, u1, w0 = stage(u0, u1, w0, state.dt, s, c, params, mesh)
    dtnew_hydro = hydro_newdt(w0, c, mesh)
    dtnew_src = cooling_newdt(w0, c, mesh) if params.ism_cooling else 0.0
    time = state.time + state.dt
    dt = mesh_newdt(state.dt, dtnew_hydro, dtnew_src, time, c, params.ism_cooling)
    return State(u0, w0, time, dt, state.ncycle + 1)


def run(state: State, ncycles: int, c: Consts, params: Params, mesh) -> State:
    """ncycles cycles (lax.fori_loop)."""
    return jax.lax.fori_loop(0, ncycles, lambda i, st: cycle(st, c, params, mesh), state)


class Solver:
    """Convenience wrapper holding the static setup and jitted entry points."""

    def __init__(self, params: Params, mesh):
        self.params, self.mesh = params, mesh
        self.consts = make_consts(params, mesh)
        self._cycle = jax.jit(lambda st, c: cycle(st, c, params, mesh))
        self._run = jax.jit(lambda st, n, c: run(st, n, c, params, mesh))

    @classmethod
    def from_rst(cls, path, runtime_defaults: str = "exact"):
        """Build the solver and the initial State from a restart file.

        runtime_defaults = "exact": parameters that AthenaK defaulted at run time (e.g. the
        floors, FLT_MIN) take AthenaK's exact defaults, so the run continues exactly like
        the one that wrote the file; "printed": they are re-read as printed in the file
        header (6 digits), as `athena -r` does. Returns (solver, state)."""
        if runtime_defaults not in ("exact", "printed"):
            raise ValueError(f"runtime_defaults = {runtime_defaults!r}")
        rst = read_rst(path)
        blocks = parse_parameter_text(rst.params_text,
                                      drop_runtime_defaults=(runtime_defaults == "exact"))
        params = Params.from_blocks(blocks)
        mesh = build_mesh(params, rst.lloc)
        solver = cls(params, mesh)
        init = jax.jit(lambda u0, t, dt, n, c: initialize(
            u0, jnp.zeros_like(u0), t, dt, n, c, params, mesh))
        state = init(rst.u0, rst.time, rst.dt, rst.ncycle, solver.consts)
        return solver, state

    def cycle(self, state: State) -> State:
        return self._cycle(state, self.consts)

    def run(self, state: State, ncycles: int) -> State:
        return self._run(state, ncycles, self.consts)

    def run_until_cycle(self, state: State, ncycle: int) -> State:
        """Advance until state.ncycle == ncycle."""
        n = int(ncycle) - int(state.ncycle)
        if n < 0:
            raise ValueError("target cycle is in the past")
        return self.run(state, n)
