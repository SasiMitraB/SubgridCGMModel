"""
Subgrid momentum flux R on conserved variables: the model of models/rvv_tensor_model.py,

  R_ij = 2 <rho> k_sg S_ij = 2 <rho> f k_max S_ij                          (eq-R-split, eq-f)

with inputs restricted to the coarse conserved state U = (rho, m, E) and its gradients
(models/conserved/conserved.py), which is all AthenaK has in u0 when the closures are
predicted.  No velocity, no k_max channel, no passive scalar: k_max = (E - m^2/2 rho)/rho is
a function of U, so the network can form it, and it is used again (from U) to build R.

The outputs, targets and losses are those of models/rvv_tensor_model.py:

  z_0          f = sigmoid(z_0) = k_sg / k_max          (0 <= k_sg < k_max, <P> > 0)
  z_1..z_5     S = e^A / Tr e^A, A = sum_k z_k E^(k)     (positive definite, unit trace)
  losses       trace (ln f), temp (ln T = ln <P>), shape (log-Euclidean on S, f-weighted)
               and, with --R-loss (default), R: the relative squared Frobenius error of the
               assembled tensor, sum ||R_pred - R||_F^2 / sum ||R||_F^2 (loss_fn)

so every output gives a valid R.  By default f and S come from two separate networks of the
same size (--separate); the f network is the same as models/conserved/ksg_model.py.

Differences from the primitive model: there is no Galilean projection of the first-layer
weights.  The conserved inputs m and grad m = rho grad v + v grad rho are not invariant
under a boost, so a zero-sum stencil on m does not make R invariant; the model learns it
(or not) from the data, as the conserved gate and k_sg models do.

The cache (X = the coarse U, Y = f and S, the 7 targets of rvv_tensor_model) is
conserved/rvv_dataset_b16, built from the rvv_tensor_model cache where it has the frame
(conserved.from_rvv_cache, exact up to round-off) and from the dumps otherwise.

  python models/conserved/rvv_model.py
  RVV_MODEL=models/conserved/rvv_model.py ./run_rvv_model.sh      (train and benchmark)
"""

import argparse
import pickle
import sys
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from models import rvv_tensor_model as rvv
from models import stencil
from models.conserved import conserved
from models.conserved.conserved import base_channels, channels, features, in_types, k_max
from models.rvv_tensor_model import (LOG_FLOOR, log_shape, shape_tensor, targets, unpack_S,
                                     rvv as rvv_tensor)

__all__ = ["apply", "base_channels", "channels", "features", "k_max", "load_dataset",
           "loss_fn", "predict", "predict_frames", "rvv_tensor", "scores", "targets"]

fields = rvv.fields  # the dumps path reuses rvv_tensor_model.coarse_frame
out_types = rvv.out_types + ["scalar"]  # f, S, log S, <rho> k_max (training targets)
SCALE = 13  # target channel of <rho> k_max, after f (0), S (1-6) and log S (7-12)

MODELS = Path(stencil.__file__).parent
RVV_CACHE = MODELS / "rvv_dataset_b16"


# ----------------------------------------------------------------------------- data

def coarse_frame(frame, params):
    """Coarse conserved state (5, nz, ny, nx) and the targets (f, S) (7, nz, ny, nx) of one
    frame, from the dumps, with the conventions of rvv_tensor_model.coarse_frame."""
    x, y = rvv.coarse_frame(frame, params)
    return conserved.from_rvv_cache(x), y


def import_rvv_cache(cache):
    """Fill the cache with every frame of the rvv_tensor_model cache: X its inputs turned
    into the conserved state (conserved.from_rvv_cache), Y unchanged.  Saves reading the dumps."""
    cache = stencil.cache_dir(cache)
    cache.mkdir(parents=True, exist_ok=True)
    todo = [s for s in sorted(RVV_CACHE.glob("frame_*.npz")) if not (cache / s.name).exists()]
    for src in todo:
        with np.load(src) as r:
            stencil.save_frame(cache, int(src.stem.split("_")[1]),
                               conserved.from_rvv_cache(r["X"]), r["Y"], float(r["time"]))
    if todo:
        print(f"built {len(todo)} frames of {cache}/ from {RVV_CACHE.name}/")


def load_dataset(every, cache):
    """Coarse conserved state X (frames, 5, nz, ny, nx), targets Y (frames, 7, nz, ny, nx), cached."""
    import_rvv_cache(cache)
    return stencil.load_dataset(every, cache, fields, coarse_frame)


# ----------------------------------------------------------------------------- model

init_params = rvv.init_params  # 6 outputs (or the f / S pair), last layer at zero: S = I/3


def apply(params, x):
    """(B, C, nz + 2h, ny + 2h, nx + 2h) normalised, padded inputs -> (B, nz, ny, nx, 6)
    outputs z_0..z_5, from one network or from the pair of init_params(separate=True)."""
    if isinstance(params, dict):
        return jnp.concatenate([stencil.apply(params["f"], x), stencil.apply(params["S"], x)],
                               axis=-1)
    return stencil.apply(params, x)


def R_loss(z, y):
    """Relative squared Frobenius error of the assembled subgrid momentum flux over the batch,

      L_R = sum_cells ||R_pred - R||_F^2 / sum_cells ||R||_F^2,
      R = 2 <rho> k_max f S  (rvv_tensor),  <rho> k_max = y[:, SCALE] (from U),

    in code units.  Unlike the trace and shape terms it weighs cells by the size of their
    flux, so it is set by the mixing layer, where R is large, and is blind to the ln f and
    eigenvalue-ratio errors of cells with small R.  Scale-free, so its size (and its weight
    under --weighting fixed) does not depend on the units."""
    f_pred, S_pred = jax.nn.sigmoid(z[..., 0]), shape_tensor(z[..., 1:])
    scale = y[:, SCALE]
    R = rvv_tensor(y[:, 0], unpack_S(y), scale, 1.0)
    R_pred = rvv_tensor(f_pred, S_pred, scale, 1.0)
    return jnp.sum((R_pred - R)**2) / jnp.maximum(jnp.sum(R**2), 1e-30)


def loss_fn(params, x, y, f_floor, f_shape, w_trace, w_temp, w_shape, w_R=None):
    """rvv_tensor_model.loss_fn on this model's outputs, plus R_loss unless w_R is None;
    y = (f, S, log S, <rho> k_max) (B, 14, ...).
    Returns (total, (trace, temp, shape[, R]))."""
    z = apply(params, x)
    trace, temp, shape = rvv.losses(z, y, f_floor, f_shape)
    total = w_trace * trace + w_temp * temp + w_shape * shape
    if w_R is None:
        return total, (trace, temp, shape)
    R = R_loss(z, y)
    return total + w_R * R, (trace, temp, shape, R)


def normalised(m, X):
    """Cached states X (frames, 5, ...) -> the network input of the saved model m."""
    return stencil.pad((features(X) - m["x_mean"]) / m["x_std"], m["stencil"] // 2)


def predict(m, X):
    """f (frames, nz, ny, nx) and S (frames, nz, ny, nx, 3, 3) from cached states X, for the
    saved model m (a dict with params, x_mean, x_std, stencil)."""
    z = apply(m["params"], normalised(m, X))
    return jax.nn.sigmoid(z[..., 0]), shape_tensor(z[..., 1:])


def predict_frames(m, X, batch=4):
    """predict, batch frames at a time, as numpy arrays."""
    out = [predict(m, jnp.asarray(X[i:i + batch])) for i in range(0, len(X), batch)]
    return (np.concatenate([np.asarray(f) for f, _ in out]),
            np.concatenate([np.asarray(S) for _, S in out]))


def predict_z(m, X, batch=4):
    """Raw outputs z_0..z_5 (frames, nz, ny, nx, 6) from cached states X, as numpy."""
    return np.concatenate([np.asarray(apply(m["params"], normalised(m, jnp.asarray(X[i:i + batch]))))
                           for i in range(0, len(X), batch)])


def scores(f_pred, S_pred, X, Y, f_floor=1e-8, f_shape=1e-3):
    """trace / temp: the f losses; shape_mix: mean ||z - z_true||^2 (log-Euclidean) over the
    cells with f > f_shape; S_rmse_mix: Frobenius RMSE of S there; R_rel_err: sum
    ||R_pred - R||_F / sum ||R||_F over all cells, R in code units from U (rvv_tensor)."""
    f_pred, S_pred = f_pred.astype(np.float64), S_pred.astype(np.float64)
    f = Y[:, 0].astype(np.float64)
    S = np.asarray(unpack_S(jnp.asarray(Y)), dtype=np.float64)
    mix = f > f_shape
    logS, _ = log_shape(Y)
    z_true = np.einsum("...ij,kij->...k", np.asarray(unpack_S(logS, start=0)), rvv.BASIS)
    z_pred = np.asarray(rvv.shape_outputs(jnp.asarray(S_pred)))
    rho, km = X[:, 0].astype(np.float64), np.asarray(k_max(X.astype(np.float64)))
    R = np.asarray(rvv_tensor(f, S, rho, km))
    R_pred = np.asarray(rvv_tensor(f_pred, S_pred, rho, km))
    lf, lp = np.log(np.maximum(f, f_floor)), np.log(np.maximum(f_pred, 1e-300))
    return {"trace": float(np.mean((lp - lf)**2)),
            "temp": float(np.mean((np.log1p(-f_pred) - np.log1p(-f))**2)),
            "shape_mix": float(np.mean(np.sum((z_pred - z_true)[mix]**2, axis=-1))),
            "S_rmse_mix": float(np.sqrt(np.mean(np.sum((S_pred - S)[mix]**2, axis=(-2, -1))))),
            "R_rel_err": float(np.linalg.norm(R_pred - R, axis=(-2, -1)).sum()
                               / np.linalg.norm(R, axis=(-2, -1)).sum())}


# ----------------------------------------------------------------------------- training

def train(args):
    X, Y, t = load_dataset(args.every, Path(args.cache))
    # the split is made on all frames, so the validation frames are the same whatever t_min
    val = stencil.val_mask(len(X), args.val_every)
    keep = t >= args.t_min
    X, Y, t, val = X[keep], Y[keep], t[keep], val[keep]
    logS, clipped = log_shape(Y)
    rho_kmax = X[:, 0] * k_max(X)  # <rho> k_max, for R_loss
    Yfull = jnp.concatenate([Y, logS, rho_kmax[:, None]], axis=1)
    print(f"{len(X)} frames of {X.shape[2:]} coarse cells, t = {t.min():.2f}-{t.max():.2f} "
          f"(t_min = {args.t_min:g}), {clipped:.2e} of S eigenvalues raised to {LOG_FLOOR:g}")
    print(f"f: median {float(jnp.median(Y[:, 0])):.2e}, "
          f"{float(jnp.mean(Y[:, 0] > args.f_shape)):.1%} of cells above f_shape = {args.f_shape:g}")

    Xin = features(X)
    Xtr, Ytr, Xva, Yva = Xin[~val], Yfull[~val], Xin[val], Yfull[val]
    x_mean, x_std = stencil.standardise(Xtr, in_types)
    norm = lambda X: stencil.pad((X - x_mean) / x_std, args.stencil // 2)
    Xtr, Xva = norm(Xtr), norm(Xva)

    key = jax.random.PRNGKey(args.seed)
    key, init_key = jax.random.split(key)
    f0 = jnp.exp(jnp.mean(jnp.log(jnp.maximum(Ytr[:, 0], args.f_floor))))
    params = init_params(init_key, Xin.shape[1], args.stencil, args.hidden,
                         z0_bias=float(jnp.log(f0 / (1 - f0))), separate=args.separate)

    w_R = args.w_R if args.R_loss else None
    loss = lambda p, x, y: loss_fn(p, x, y, args.f_floor, args.f_shape,
                                   args.w_trace, args.w_temp, args.w_shape, w_R)
    parts = ("trace", "temp", "shape") + (("R",) if args.R_loss else ())
    params, history = stencil.fit(params, loss, parts,
                                  Xtr, Ytr, Xva, Yva, key, args, in_types, out_types)

    m = {"params": jax.device_get(params),
         "x_mean": jax.device_get(x_mean), "x_std": jax.device_get(x_std),
         "module": "models.conserved.rvv_model", "inputs": "conserved",
         "base_channels": base_channels, "channels": channels, "targets": targets,
         "f_floor": args.f_floor, "f_shape": args.f_shape, "t_min": args.t_min,
         "log_floor": LOG_FLOOR, "w_trace": args.w_trace, "w_temp": args.w_temp,
         "w_shape": args.w_shape, "R_loss": args.R_loss, "w_R": args.w_R,
         "separate": args.separate,
         **stencil.common_meta(args), "history": history}
    X, Y = np.asarray(X), np.asarray(Y)
    f_pred, S_pred = predict_frames(m, X)
    val = np.asarray(val)
    m["metrics"] = {s: scores(f_pred[sel], S_pred[sel], X[sel], Y[sel], args.f_floor, args.f_shape)
                    for s, sel in (("train", ~val), ("val", val))}
    for s, v in m["metrics"].items():
        print(f"{s:5s} " + "  ".join(f"{k} {x:.4g}" for k, x in v.items()))

    with open(args.out, "wb") as f:
        pickle.dump(m, f)
    print(f"saved {args.out}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    stencil.add_training_args(parser, "conserved/rvv_dataset_b16", "conserved/rvv_model.pkl")
    parser.set_defaults(weighting="auto", hidden=[256, 256, 256], stencil=3, epochs=2100)
    parser.add_argument("--f-floor", type=float, default=1e-8,
                        help="floor on the target f in the ln f loss")
    parser.add_argument("--f-shape", type=float, default=1e-3,
                        help="the shape loss weights a cell by min(1, f / f_shape)")
    parser.add_argument("--t-min", type=float, default=2.5,
                        help="drop the frames before this time, the initial transient [Myr]")
    parser.add_argument("--separate", action=argparse.BooleanOptionalAction, default=True,
                        help="separate networks for f and S (each of size --hidden)")
    parser.add_argument("--w-trace", type=float, default=1.0,
                        help="weight of the ln f loss (--weighting fixed)")
    parser.add_argument("--w-temp", type=float, default=1e4,
                        help="weight of the ln T (= ln <P>) loss (--weighting fixed)")
    parser.add_argument("--w-shape", type=float, default=10.0,
                        help="weight of the shape loss (--weighting fixed)")
    parser.add_argument("--R-loss", action=argparse.BooleanOptionalAction, default=True,
                        help="add the relative Frobenius loss on the assembled R")
    parser.add_argument("--w-R", type=float, default=1.0,
                        help="weight of the R loss (--weighting fixed)")
    train(parser.parse_args())
