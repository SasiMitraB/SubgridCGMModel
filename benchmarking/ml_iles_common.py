"""
Shared pieces of the ML-ILES benchmarks (benchmarking/ml_iles_e1.py, ml_iles_e2.py): the
schemes compared, loaded in float64, and batched rollouts of the coarse solver.

Schemes (codebase_notes/ml_iles_2d_plan.md, section 8):
  athenak   AthenaK coarse: PLM, no k_sg split, AthenaK cooling Lcut(T_U)
  eno       as athenak with third-order ENO instead of PLM (athenajax.reconstruct.eno3) and
            first-order flux correction where a stage would give rho or e <= 0 (athenajax.fluxes.fofc)
  apriori   PLM + k_sg split + cooling model (the a priori networks)
  phase1    learned PLM + k_sg + cooling (phase 1: only the reconstruction trained)
  phase2    learned PLM + k_sg + cooling, all fine-tuned in the loop (phase 2)
"""

import pickle
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402

from ML_ILES import coarse, recon, subgrid  # noqa: E402
from ML_ILES import loss as L  # noqa: E402
from ML_ILES import solver as sv  # noqa: E402
from ML_ILES.train import COOL, KSG  # noqa: E402

LABELS = {"athenak": "AthenaK PLM (no subgrid)", "eno": "AthenaJAX ENO3 + FOFC (no subgrid)", "apriori": "PLM + $k_{sg}$ + cooling (a priori)",
          "phase1": "ML-ILES phase 1", "phase2": "ML-ILES phase 2"}
COLORS = {"athenak": "tab:red", "eno": "tab:purple", "apriori": "tab:orange", "phase1": "tab:blue", "phase2": "tab:green"}
TERMS = [r"$|\Delta\ln\rho|$", r"$|\Delta u|_1/\Delta v$", r"$|\Delta\ln k_{max}|$"]


def _f64(tree):
    return jax.tree.map(lambda a: jnp.asarray(a, jnp.float64), tree)


def load_schemes(phase1=None, phase2=None):
    """{name: (Config, theta)} and the Static of the coarse problem (float64).  The k_sg and
    cooling metadata (normalisation) are the a priori models'; phase 1 / 2 thetas come from
    their theta.pkl."""
    p, mesh, c = coarse.setup()
    kp, km = subgrid.load_net(KSG)
    cp, cm = subgrid.load_net(COOL)
    S = sv.Static(p, mesh, c, km, cm)
    base = {"recon": recon.init_params(jax.random.PRNGKey(0)), "ksg": kp, "cool": cp}
    schemes = {"athenak": (sv.Config("plm", False, "athenak"), base),
               "eno": (sv.Config("eno", False, "athenak"), base),
               "apriori": (sv.Config("plm", True, "model"), base)}
    for name, path in (("phase1", phase1), ("phase2", phase2)):
        if path:
            with open(path, "rb") as f:
                saved = pickle.load(f)
            for k_, ref in (("ksg_model", KSG), ("cool_model", COOL)):
                if Path(saved[k_]).resolve() != Path(ref).resolve():
                    raise ValueError(f"{path} was trained from {saved[k_]}, benchmarks use {ref}")
            schemes[name] = (sv.Config("learned", True, "model"), _f64(saved["theta"]))
    return schemes, S


def batched_rollouts(cfg, theta, S, U0, t0, tt, n_max=96, batch=32):
    """Rollouts of many windows: U0 (W, 4, ny, nx), t0 (W,), tt (W, k) ->
    states (W, k, 4, ny, nx) and the times reached (W, k), numpy float64."""
    fn = jax.jit(jax.vmap(lambda U, a, b, th: sv.rollout(U, a, b, th, S, cfg, n_max),
                          in_axes=(0, 0, 0, None)))
    Us, ts = [], []
    W = len(U0)
    for j in range(0, W, batch):
        sl = slice(j, j + batch)
        pad = batch - len(U0[sl])
        args = [np.concatenate([a[sl], np.repeat(a[sl][:1], pad, axis=0)]) for a in (U0, t0, tt)]
        u, t_ = fn(*map(jnp.asarray, args), theta)
        Us.append(np.asarray(u)[:batch - pad])
        ts.append(np.asarray(t_)[:batch - pad])
    return np.concatenate(Us), np.concatenate(ts)


def terms_per_dump(Us, Ut, dv):
    """Rollout loss terms (W, k, 3) per window and dump."""
    f = jax.jit(jax.vmap(jax.vmap(lambda a, b: L.state_terms(a[None], b[None], dv))))
    return np.asarray(f(jnp.asarray(Us), jnp.asarray(Ut)))


def diagnostics(cfg, theta, S, U):
    """Per-state diagnostics of coarse states U (N, 4, ny, nx), float64:
    sink (N, ny, nx) the cooling rate the scheme applies [erg cm^-3 s^-1], T (N, ny, nx)
    the coarse temperature after the k_sg split [K], f (N, ny, nx), and for the learned PLM
    the mean weights {net: (N, 3 phases, 5)} over cold / mixing / hot cells."""
    mesh = S.mesh

    def one(U4):
        u0 = sv.place(U4, mesh)
        u0, w0, f = sv.to_prim(u0, jnp.zeros_like(u0), theta, S, cfg)
        sink = sv.cooling_sink(u0, w0, theta, S, cfg)
        wa = sv.active(w0[0], mesh)
        T = S.cu.T_unit * (S.c.gamma - 1.0) * wa[4] / wa[0]
        out = {"sink": sink / S.cu.to_code, "T": T, "f": sv.active(f, mesh)}
        if cfg.recon == "learned":
            _, _, (w1, w2) = sv.fluxes(w0, f, sink, theta, S, cfg)
            # per-cell weights averaged over the two sweeps; the x sweep covers cells
            # is-1..ie+1, the y sweep js-1..je+1: keep the active cells
            phase = jnp.where(T < 2e4, 0, jnp.where(T < 5e5, 1, 2))
            mw = {}
            for net in recon.NETS:
                wx = w1[net][:, 1:-1]                       # (ny, nx, 5)
                wy = jnp.swapaxes(w2[net][:, 1:-1], 0, 1)   # (ny, nx, 5)
                wc = 0.5 * (wx + wy)
                # NaN where the phase has no cells (left as gaps in the plots)
                mw[net] = jnp.stack([jnp.sum(wc * (phase == p_)[..., None], axis=(0, 1))
                                     / jnp.where(jnp.sum(phase == p_) > 0, jnp.sum(phase == p_), jnp.nan)
                                     for p_ in range(3)])
            out["weights"] = mw
        return out

    f = jax.jit(jax.vmap(one))
    res = [jax.device_get(f(jnp.asarray(U[j:j + 32]))) for j in range(0, len(U), 32)]
    return jax.tree.map(lambda *a: np.concatenate(a), *res)
