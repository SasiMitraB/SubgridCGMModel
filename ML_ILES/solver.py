"""
The differentiable coarse solver (codebase_notes/ml_iles_2d_plan.md, section 7.2-7.3), built
from AthenaJAX kernels on one MeshBlock with nghost = 3.  Per RK2 stage:

  1. the cooling rate S from the stage-start state: AthenaK's ISM cooling on w0, or the
     cooling model's L_pred(U) (which replaces the coarse term; its correction C is implicit)
  2. fluxes: AthenaK PLM, third-order ENO (athenajax, with first-order flux correction)
     or the learned PLM (recon.py), then HLLC
  3. RK update, then E -= beta dt S
  4. ghost zones (exchange, reflect / constant_bcs), then ConToPrim, with the k_sg split
     e = (1 - f)(E - m^2 / 2 rho) when the k_sg model is on

With recon = "plm", ksg = False, cooling = "athenak", a stage is exactly athenajax's stage
(test_solver.py checks this bit for bit).

Rollouts advance to given times with AthenaK's adaptive time step through a masked
fixed-length lax.scan (n_max cycles per interval): dt_n = min(2 dt_{n-1}, cfl dt_hydro,
cfl dt_cool) clipped to the target, the dt sequence treated as a fixed schedule
(stop_gradient), each cycle checkpointed.
"""

from dataclasses import dataclass
from typing import NamedTuple

import jax
import jax.numpy as jnp

from athenajax import IDN, IEN, IM1, IM2, IM3, IVX, IVY, NHYDRO
from athenajax.bvals import apply_physical_bcs, exchange
from athenajax.config import FLT_MIN
from athenajax.cooling import _cooling_rate, ism_cooling
from athenajax.eos import cons_to_prim, sound_speed
from athenajax.fluxes import _sweep, calculate_fluxes, fofc
from athenajax.timestep import hydro_newdt, std_min
from athenajax.update import rk_update

from . import recon as rc
from . import subgrid as sg


@dataclass(frozen=True)
class Config:
    """recon: "plm" | "eno" | "learned";  ksg: k_sg split on;  cooling: "athenak" | "model"."""
    recon: str = "learned"
    ksg: bool = True
    cooling: str = "model"

    @property
    def name(self):
        return f"{self.recon}{'+ksg' if self.ksg else ''}+{self.cooling}cool"


class Static:
    """Everything the solver needs that is not trained: params, mesh, consts, the metadata of
    the subgrid networks and the cooling units."""

    def __init__(self, params, mesh, consts, ksg_meta=None, cool_meta=None):
        self.p, self.mesh, self.c = params, mesh, consts
        self.ksg_meta, self.cool_meta = ksg_meta, cool_meta
        self.cu = sg.CoolingUnits(params)


class State(NamedTuple):
    u0: jax.Array   # (1, 5, nj, ni)
    w0: jax.Array
    f: jax.Array    # (nj, ni) k_sg / k_max (0 without the k_sg split)
    t: jax.Array
    dt: jax.Array   # unclipped time step of the next cycle


# ----------------------------------------------------------------------------- pieces

def active(a, mesh):
    return a[..., mesh.js:mesh.je + 1, mesh.is_:mesh.ie + 1]


def u4(u0, mesh):
    """Active coarse conserved state (1, 4, ny, nx): rho, m_x, m_y, E."""
    a = active(u0, mesh)
    return jnp.stack([a[:, IDN], a[:, IM1], a[:, IM2], a[:, IEN]], axis=1)


def place(U4, mesh):
    """(4, ny, nx) -> u0 (1, 5, nj, ni) with zero ghost zones and m_z = 0."""
    u0 = jnp.zeros((1, NHYDRO, mesh.nj, mesh.ni), dtype=jnp.float64)
    vals = jnp.stack([U4[0], U4[1], U4[2], jnp.zeros_like(U4[0]), U4[3]])
    return u0.at[0, :, mesh.js:mesh.je + 1, mesh.is_:mesh.ie + 1].set(vals)


def pad_ghosts(a, mesh, top=None):
    """Active (ny, nx) -> (nj, ni): periodic in x, mirrored at the reflecting bottom, and at
    the top either edge-copied (top=None) or the constant top."""
    ng = mesh.ng
    a = jnp.pad(a, ((0, 0), (ng, ng)), mode="wrap")
    bottom = a[ng - 1::-1]                       # ghost row js-1-j = active row j
    if top is None:
        topr = jnp.repeat(a[-1:], ng, axis=0)
    else:
        topr = jnp.full((ng, a.shape[1]), top, dtype=a.dtype)
    return jnp.concatenate([bottom, a, topr], axis=0)


def ksg_c2p(u0, w0, f, c):
    """ConToPrim with the k_sg split e = (1 - f)(E - m^2 / 2 rho), and AthenaK's density /
    pressure / temperature floors on e (never active in practice)."""
    ud, umx, umy, umz, ue = (u0[:, n] for n in range(NHYDRO))
    ud = jnp.where(ud < c.dfloor, c.dfloor, ud)
    di = 1.0 / ud
    e_k = 0.5 * di * (umx * umx + umy * umy + umz * umz)
    we = (1.0 - f) * (ue - e_k)
    gm1 = c.gamma - 1.0
    we = jnp.maximum(we, c.pfloor / gm1)
    we = jnp.where(gm1 * we * di < c.tfloor, ud * c.tfloor / gm1, we)
    w = jnp.stack([ud, di * umx, di * umy, di * umz, we], axis=1)
    u = jnp.stack([ud, umx, umy, umz, ue], axis=1)
    return u, w


def ksg_field(theta, S, u0):
    """f = k_sg / k_max on all cells (nj, ni): the model on the active cells, extended to the
    ghosts (periodic x, mirrored at the bottom, 0 in the constant hot phase at the top)."""
    f = sg.ksg_fraction(theta["ksg"], S.ksg_meta, u4(u0, S.mesh))[0]
    return pad_ghosts(f, S.mesh, top=0.0)


def to_prim(u0, w0, theta, S, cfg):
    """Ghost zones and ConToPrim of a freshly updated u0. Returns (u0, w0, f)."""
    c, mesh = S.c, S.mesh
    u0 = exchange(u0, mesh)
    u0, w0 = apply_physical_bcs(u0, w0, c, mesh, NHYDRO)
    if cfg.ksg:
        f = ksg_field(theta, S, u0)
        u0, w0 = ksg_c2p(u0, w0, f[None], c)
    else:
        u0, w0 = cons_to_prim(u0, w0, c, NHYDRO)
        f = jnp.zeros((mesh.nj, mesh.ni), dtype=jnp.float64)
    return u0, w0, f


def cooling_sink(u0, w0, theta, S, cfg):
    """Energy sink rate (ny, nx) in code units of the stage-start state."""
    if cfg.cooling == "model":
        return sg.cooling_rate(theta["cool"], S.cool_meta, u4(u0, S.mesh), S.cu)[0]
    d, _, lam, gh = _cooling_rate(w0, S.c, S.mesh)
    return (d * (d * lam - gh))[0]


def fluxes(w0, f, sink, theta, S, cfg):
    """(x1f, x2f) and the reconstruction weights (None for PLM)."""
    c, mesh = S.c, S.mesh
    if cfg.recon in ("plm", "eno"):
        x1f, x2f = calculate_fluxes(w0, c, mesh, NHYDRO, cfg.recon)
        return x1f, x2f, None
    p = (c.gamma - 1.0) * w0[0, IEN]
    cs = sound_speed(w0[0, IDN], p, c)
    # ln (dx / c_s) / t_cool, t_cool = e / sink; the ratio is clipped before the log, so cells
    # that do not cool (sink ~ 0) give a finite value and a zero gradient in any precision
    ratio = c.dx1[0] * pad_ghosts(sink, mesh) / (cs * w0[0, IEN])
    dcool = jnp.log(jnp.clip(ratio, jnp.exp(-10.0), jnp.exp(10.0)))
    ctx = (f, cs, dcool)
    wl, wr, w1 = rc.recon_x1(theta["recon"], w0, ctx, mesh)
    x1f = _sweep(wl, wr, IVX, c, NHYDRO)
    wl, wr, w2 = rc.recon_x2(theta["recon"], w0, ctx, mesh)
    x2f = _sweep(wl, wr, IVY, c, NHYDRO)
    return x1f, x2f, (w1, w2)


def stage(st, u1, dt, s, theta, S, cfg):
    """One RK stage (1-based s). Returns (u0, w0, f, u1)."""
    c, mesh = S.c, S.mesh
    u0, w0, f = st
    if s == 1:
        u1 = u0
    sink = cooling_sink(u0, w0, theta, S, cfg)
    x1f, x2f, _ = fluxes(w0, f, sink, theta, S, cfg)
    beta_dt = c.beta[s - 1] * dt
    if cfg.recon == "eno":      # ENO is not positivity preserving: AthenaK-style FOFC
        x1f, x2f, _ = fofc(w0, u0, u1, x1f, x2f, c.gam0[s - 1], c.gam1[s - 1], beta_dt, c, mesh, NHYDRO)
    u0 = rk_update(u0, u1, x1f, x2f, c.gam0[s - 1], c.gam1[s - 1], beta_dt, c, mesh)
    if cfg.cooling == "athenak":
        u0 = ism_cooling(w0, u0, beta_dt, c, mesh)
    else:
        act = (slice(None), IEN, slice(mesh.js, mesh.je + 1), slice(mesh.is_, mesh.ie + 1))
        u0 = u0.at[act].set(u0[act] - beta_dt * sink[None])
    u0, w0, f = to_prim(u0, w0, theta, S, cfg)
    return u0, w0, f, u1


def new_dt(u0, w0, theta, S, cfg):
    """(dt_hydro, dt_cool) of a state (Hydro::NewTimeStep, SourceTerms::NewTimeStep)."""
    dth = hydro_newdt(w0, S.c, S.mesh)
    sink = cooling_sink(u0, w0, theta, S, cfg)
    e = active(w0[0, IEN], S.mesh)
    dtc = jnp.nanmin(e / (FLT_MIN + jnp.abs(sink)))
    return dth, dtc


def cycle(u0, w0, f, dt, theta, S, cfg):
    """One RK2 cycle with time step dt. Returns (u0, w0, f, dt_hydro, dt_cool)."""
    st, u1 = (u0, w0, f), u0
    for s in (1, 2):
        u0, w0, f, u1 = stage(st, u1, dt, s, theta, S, cfg)
        st = (u0, w0, f)
    dth, dtc = new_dt(u0, w0, theta, S, cfg)
    return u0, w0, f, dth, dtc


# ----------------------------------------------------------------------------- rollouts

def initial_state(U4, t0, theta, S, cfg):
    """State of a coarse conserved field U4 (4, ny, nx) at time t0; the first dt is
    cfl min(dt_hydro, dt_cool), as at an AthenaK start."""
    u0 = place(U4, S.mesh)
    u0, w0, f = to_prim(u0, jnp.zeros_like(u0), theta, S, cfg)
    dth, dtc = new_dt(u0, w0, theta, S, cfg)
    dt = jax.lax.stop_gradient(S.c.cfl * std_min(dth, dtc))
    return State(u0, w0, f, jnp.asarray(t0, jnp.float64), dt)


def advance(state, t_target, theta, S, cfg, n_max):
    """Advance to t_target with at most n_max cycles (masked scan). Returns the new state."""
    cyc = jax.checkpoint(lambda u0, w0, f, dt, th: cycle(u0, w0, f, dt, th, S, cfg))

    def body(st, _):
        on = st.t < t_target
        clip = st.t + st.dt >= t_target
        dt = jax.lax.stop_gradient(jnp.where(on, jnp.where(clip, t_target - st.t, st.dt), 0.0))
        u0, w0, f, dth, dtc = cyc(st.u0, st.w0, st.f, dt, theta)
        dt_next = jax.lax.stop_gradient(
            std_min(std_min(2.0 * st.dt, S.c.cfl * dth), S.c.cfl * dtc))
        t = jnp.where(clip, t_target, st.t + dt)
        sel = lambda a, b: jnp.where(on, a, b)
        return State(sel(u0, st.u0), sel(w0, st.w0), sel(f, st.f), sel(t, st.t),
                     sel(dt_next, st.dt)), None

    state, _ = jax.lax.scan(body, state, None, length=n_max)
    return state


def rollout(U4, t0, t_targets, theta, S, cfg, n_max):
    """Coarse states (k, 4, ny, nx) at the times t_targets (k,) from U4 (4, ny, nx) at t0,
    and the times reached (k,) (equal to t_targets unless n_max was too small)."""
    st = initial_state(U4, t0, theta, S, cfg)

    def body(st, tt):
        st = advance(st, tt, theta, S, cfg, n_max)
        return st, (u4(st.u0, S.mesh)[0], st.t)

    _, (Us, ts) = jax.lax.scan(body, st, t_targets)
    return Us, ts
