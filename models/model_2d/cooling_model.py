"""
2D cooling-correction model: the true coarse cooling rate of a 16x32 coarse cell of
kh2d_512x1024 (b = 32) from the coarse conserved state U = (rho, m_x, m_y, E) and its
gradients (models/model_2d/common.py), for an additive correction of the coarse cooling
(codebase_notes/ml_iles_2d_apriori_plan.md, sec. 5.2).

The true energy sink of a coarse cell is the block mean of the fine cooling,

  L     = <n^2 Lcut(T)>                                   [erg cm^-3 s^-1]

(Lcut the cooling curve of the run, zero outside 1.05e4 < T <= 0.95e6 K, n = rho / mu m_u),
and the coarse code applies n_c^2 Lcut(T_c) instead, with n_c = <rho> / mu m_u and T_c
= T_U (plain Hydro: all of E - m^2 / 2 rho is thermal) or T_CG = T_U (1 - f) (with the k_sg
split, f = k_sg / k_max).  The additive correction is

  C = L_pred - n_c^2 Lcut(T_c),      the coarse sink then being n_c^2 Lcut(T_c) + C = L_pred.

The network predicts L itself, which does not depend on k_sg, relative to a reference that
never vanishes and needs only U, the uncut curve at T_U:

  L_pred = n_c^2 Lfull(T_U) exp(z),      z_true = ln L / (n_c^2 Lfull(T_U)).

No gate: where no fine gas cools (L = 0, the pure phases) the target is the floor z_floor,
and the prediction there, exp(z_floor) of the reference, is part of the error the scores
count.  Losses:

  z:   MSE of z against max(z_true, z_floor) over all cells
  lum: sum |L_pred - L| / sum L over the batch, the relative L1 error of the cooling itself,
       so dominated by the cells that carry the luminosity

The cache stores, for every frame and every one of the b x offsets of the coarse blocks,
X = the coarse U (b, 4, ny, nx) and Y (b, 5, ny, nx) =
  log10 L, log10 n_c^2 Lfull(T_U), log10 n_c^2 Lcut(T_U), log10 n_c^2 Lcut(T_CG), f
(-inf where the rate is 0; T_CG with the true k_sg), all computed in float64 from the fine
data.  The train / validation split is by frame (every --val-every-th frame).

  python models/model_2d/cooling_model.py
  python models/model_2d/cooling_model.py --shift-step 4 --epochs 200
"""

import argparse
import math
import pickle
import sys
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from models.cooling_model import cooling_function, lambda_full
from models.model_2d import common
from models.model_2d.common import base_channels, channels, features, in_types

LN10 = math.log(10.0)
ROOT = Path(__file__).resolve().parents[2]
RUN = ROOT / "simulation_outputs/2D_outputs/kh2d_512x1024"
Y_CHANNELS = ["log_L", "log_full_TU", "log_cut_TU", "log_cut_TCG", "f"]


# ----------------------------------------------------------------------------- data

def run_units(run):
    """(temperature_cgs, number_density_cgs, gamma) of the run."""
    from vis_athenak import SimulationData
    from vis_athenak.utils.units import Units
    run = Path(run)
    params = SimulationData(str(next(run.glob("*.athinput"))), str(run / "bin")).params
    u = Units.from_params(params)
    return u.temperature_cgs, u.number_density_cgs, float(params["hydro"]["gamma"])


def coarse_frame_shifts(frame, b, units):
    """X (b, 4, ny, nx) float32 and Y (b, 5, ny, nx) float32 at every x offset of one frame."""
    T_unit, n_unit, gamma = units
    with jax.enable_x64(True):
        f64 = lambda k: jnp.asarray(np.asarray(frame[k], np.float64)[0])
        rho, eint = f64("dens"), f64("eint")
        # fine cooling rate [erg cm^-3 s^-1], once per frame; the offsets only move the blocks
        L_fine = (n_unit * rho)**2 * cooling_function(T_unit * (gamma - 1) * eint / rho)
        log = lambda a: jnp.log10(a)  # -inf where a = 0
        Xs, Ys = [], []
        for s in range(b):
            X, tau = common.coarse_state(frame, b, s)  # numpy float64
            X = jnp.asarray(X)
            L = common.block_mean(jnp.roll(L_fine, -s, axis=-1), b)
            rho_c = X[0]
            k_max = common.k_max(X[None])[0]
            f = 0.5 * (tau[0] + tau[1]) / k_max
            T_U = T_unit * (gamma - 1) * k_max
            T_CG = T_U * (1 - f)
            n2 = (n_unit * rho_c)**2
            Y = jnp.stack([log(L), log(n2 * lambda_full(T_U)), log(n2 * cooling_function(T_U)),
                           log(n2 * cooling_function(T_CG)), f])
            Xs.append(np.asarray(X, np.float32))
            Ys.append(np.asarray(Y, np.float32))
    return np.stack(Xs), np.stack(Ys)


def load_dataset(cache, b, every, run):
    """X (frames, b, 4, ny, nx), Y (frames, b, 5, ny, nx), t (frames): every x offset."""
    units = run_units(run)
    return common.load_dataset(cache, lambda fr: coarse_frame_shifts(fr, b, units), every, run)


def samples(A, shifts):
    """(frames, b, ...) -> (frames * len(shifts), ...), frame-major."""
    A = A[:, shifts]
    return A.reshape(-1, *A.shape[2:])


def targets(Y, z_floor, scale):
    """Training targets (B, 3, ny, nx): z floored at z_floor, w = L / 10^scale and the
    reference rate n_c^2 Lfull(T_U) / 10^scale, scale one fixed number (log10 of a luminosity
    scale) that keeps the rates in float32 range."""
    z = LN10 * (Y[:, 0] - Y[:, 1])
    z = jnp.where(jnp.isfinite(z), jnp.maximum(z, z_floor), z_floor)
    return jnp.stack([z, 10**(Y[:, 0] - scale), 10**(Y[:, 1] - scale)], axis=1)


def ref_scale(Y):
    """log10 of a fixed luminosity scale: the 99.9th percentile of the reference rate."""
    return float(jnp.percentile(Y[:, 1], 99.9))


# ----------------------------------------------------------------------------- model

def init_params(key, n_in, stencil_width, hidden, z0):
    """One output, last layer at zero with bias z0."""
    params = common.init_params(key, n_in, stencil_width, hidden, 1)
    params[-1]["w"] = jnp.zeros_like(params[-1]["w"])
    params[-1]["b"] = jnp.full_like(params[-1]["b"], z0)
    return params


def apply(params, x):
    """(B, C, ny + 2h, nx + 2h) normalised padded inputs -> (B, ny, nx) z."""
    return common.apply(params, x)[..., 0]


def loss_fn(params, x, y, z_min, z_max, w_z=1.0, w_lum=1.0):
    """z and lum losses on y = targets() (B, 3, ny, nx): floored z, w = L and the reference
    rate, both in the same fixed units.  Returns (total, (z, lum))."""
    z = jnp.clip(apply(params, x), z_min, z_max)
    zt, w, ref = y[:, 0], y[:, 1], y[:, 2]
    mse = jnp.mean((z - zt)**2)
    lum = jnp.sum(jnp.abs(ref * jnp.exp(z) - w)) / jnp.sum(w)
    return w_z * mse + w_lum * lum, (mse, lum)


def predict_z(m, X, batch=256):
    """z (N, ny, nx) predicted by the saved model m from coarse states X (N, 4, ny, nx)."""
    if m.get("inputs") != common.INPUTS:
        raise ValueError(f"model inputs {m.get('inputs')!r}, this code computes {common.INPUTS!r}")
    norm = lambda x: common.pad((features(x) - m["x_mean"]) / m["x_std"], m["stencil"] // 2)
    return jnp.concatenate([jnp.clip(apply(m["params"], norm(X[i:i + batch])), m["z_min"], m["z_max"])
                            for i in range(0, len(X), batch)])


def rates(z, Y):
    """The cooling rates [erg cm^-3 s^-1] (N, ny, nx) of every scheme, float64 numpy:
    true, plain Hydro (Lcut(T_U)), k_sg split with the true k_sg (Lcut(T_CG)), model."""
    Y = np.asarray(Y, np.float64)
    p = lambda c: 10**Y[:, c]
    return {"true": p(0), "hydro": p(2), "ksg": p(3), "model": p(1) * np.exp(np.asarray(z, np.float64))}


def scores(z, Y, z_floor):
    """Per scheme: abs_err = sum |L - L_true| / sum L_true, total_err = sum L / sum L_true - 1;
    for the model also the z RMSE over the cooling cells (z_true > z_floor) and over all."""
    r = rates(z, Y)
    tot = r["true"].sum()
    out = {}
    for k in ("hydro", "ksg", "model"):
        out[f"{k}_abs_err"] = float(np.abs(r[k] - r["true"]).sum() / tot)
        out[f"{k}_total_err"] = float(r[k].sum() / tot - 1)
    zt = np.asarray(LN10 * (Y[:, 0] - Y[:, 1]), np.float64)
    cools = np.isfinite(zt) & (zt > z_floor)
    zf = np.where(np.isfinite(zt), np.maximum(zt, z_floor), z_floor)
    dz = np.asarray(z, np.float64) - zf
    out["rmse_z_cooling"] = float(np.sqrt(np.mean(dz[cools]**2)))
    out["rmse_z_all"] = float(np.sqrt(np.mean(dz**2)))
    return out


# ----------------------------------------------------------------------------- training

def train(args):
    X, Y, t = load_dataset(args.cache, args.block, args.every, args.run)
    val = common.val_mask(len(X), args.val_every)  # by frame
    keep = t >= args.t_min
    X, Y, t, val = X[keep], Y[keep], t[keep], val[keep]
    shifts = list(range(0, X.shape[1], args.shift_step))
    zt = LN10 * (Y[:, 0, 0] - Y[:, 0, 1])
    print(f"{len(X)} frames ({int(val.sum())} val) x {len(shifts)} x offsets of {X.shape[-2:]} "
          f"coarse cells, t = {t.min():.2f}-{t.max():.2f}; {float(jnp.mean(jnp.isfinite(zt))):.1%} "
          f"of cells cool, {float(jnp.mean(zt > args.z_floor)):.1%} above z_floor = {args.z_floor:g}")

    Xtr, Ytr = samples(X[~val], shifts), samples(Y[~val], shifts)
    Xva, Yva = samples(X[val], shifts), samples(Y[val], shifts)
    scale = ref_scale(Ytr)
    Ttr, Tva = targets(Ytr, args.z_floor, scale), targets(Yva, args.z_floor, scale)
    Fva = features(Xva)
    Ftr = features(Xtr)
    x_mean, x_std = common.standardise(Ftr, in_types)
    norm = lambda F: common.pad((F - x_mean) / x_std, args.stencil // 2)
    Ftr, Fva = norm(Ftr), norm(Fva)

    key = jax.random.PRNGKey(args.seed)
    key, init_key = jax.random.split(key)
    params = init_params(init_key, Ftr.shape[1], args.stencil, args.hidden,
                         float(jnp.median(Ttr[:, 0])))
    n_params = sum(int(np.prod(p.shape)) for layer in params for p in layer.values())
    print(f"{n_params} parameters, {len(Ftr)} training samples")

    loss = lambda p, x, y: loss_fn(p, x, y, args.z_floor - 5, args.z_max, args.w_z, args.w_lum)
    params, history = common.fit(params, loss, ("z", "lum"), Ftr, Ttr, Fva, Tva, key, args,
                                 in_types, ["scalar"] * 3)

    params[0]["w"] = common.galilean(params[0]["w"])  # store the weights the network uses
    m = {"params": jax.device_get(params),
         "x_mean": jax.device_get(x_mean), "x_std": jax.device_get(x_std),
         "module": "models.model_2d.cooling_model",
         "base_channels": base_channels, "channels": channels, "y_channels": Y_CHANNELS,
         "z_floor": args.z_floor, "z_min": args.z_floor - 5, "z_max": args.z_max,
         "t_min": args.t_min, "w_z": args.w_z, "w_lum": args.w_lum,
         **common.common_meta(args), "history": history}
    sets = {"train": (~val, shifts), "val": (val, shifts), "val_s0": (val, [0])}
    m["metrics"] = {}
    for name, (sel, sh) in sets.items():
        Xs, Ys = samples(X[sel], sh), samples(Y[sel], sh)
        m["metrics"][name] = scores(predict_z(m, Xs), Ys, args.z_floor)
    for s, v in m["metrics"].items():
        print(f"{s:6s} " + "  ".join(f"{k} {x:.4g}" for k, x in v.items()))

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "wb") as f:
        pickle.dump(m, f)
    print(f"saved {args.out}")


if __name__ == "__main__":
    jax.config.update("jax_enable_x64", False)
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    cache_of = common.add_training_args(parser, "cooling2d_dataset", "cooling_model.pkl")
    parser.set_defaults(run=str(RUN), batch=32, epochs=300, log_every=10)
    parser.add_argument("--z-floor", type=float, default=-10.0,
                        help="floor on the target z (cells where no fine gas cools sit here)")
    parser.add_argument("--z-max", type=float, default=10.0, help="clip of the predicted z")
    parser.add_argument("--t-min", type=float, default=0.0,
                        help="drop the frames before this time [Myr]")
    parser.add_argument("--w-z", type=float, default=1.0, help="weight of the z MSE (--weighting fixed)")
    parser.add_argument("--w-lum", type=float, default=1.0,
                        help="weight of the relative L1 cooling error (--weighting fixed)")
    args = parser.parse_args()
    args.cache = cache_of(args)
    train(args)
