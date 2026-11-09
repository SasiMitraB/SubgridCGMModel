"""
Subgrid kinetic energy model on conserved variables: k_sg of a coarse cell of the 16x64x16 grid
from the coarse conserved state U = (rho, m, E) and its gradients (models/conserved/conserved.py).
This is the PredictKsg step of AthenaK (z0 -> f -> k_sg), split out of the trace part of
models/rvv_tensor_model.py; the shape tensor S of R comes later.

The network returns one unbounded number z0 per cell,

  f = sigmoid(z0) = k_sg / k_max,   k_max = (E - m^2 / 2 rho) / rho = <e_int>/<rho> + k_sg,

so 0 <= k_sg < k_max and <P> = (gamma - 1) <rho> k_max (1 - f) > 0 for any z0; k_max is a
function of u0, so k_sg needs nothing else.  The losses are the trace and temperature terms
of rvv_tensor_model.loss_fn, so they compare with its f network directly:

  trace: MSE of ln f (target floored at --f-floor) over all cells
  temp:  MSE of ln(1 - f) = ln T_pred - ln T over all cells (the coarse temperature and
         pressure error that k_sg causes)

The cache (X = the coarse U, Y = f) is built from the rvv_tensor_model cache where it has
the frame, from the dumps otherwise.

  python models/conserved/ksg_model.py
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
from models.conserved.conserved import base_channels, channels, features, in_types

fields = rvv.fields  # the dumps path reuses rvv_tensor_model.coarse_frame
out_types = ["scalar"]  # f

MODELS = Path(stencil.__file__).parent
RVV_CACHE = MODELS / "rvv_dataset_b16"


# ----------------------------------------------------------------------------- data

def coarse_frame(frame, params):
    """Coarse conserved state (5, nz, ny, nx) and f = k_sg/k_max (1, nz, ny, nx) of one
    frame, from the dumps, with the conventions of rvv_tensor_model.coarse_frame."""
    x, y = rvv.coarse_frame(frame, params)
    return conserved.from_rvv_cache(x), y[:1]


def import_rvv_cache(cache):
    """Fill the cache with every frame of the rvv_tensor_model cache: X its inputs turned
    into the conserved state (conserved.from_rvv_cache), Y its f.  Saves reading the dumps."""
    cache = stencil.cache_dir(cache)
    cache.mkdir(parents=True, exist_ok=True)
    todo = [s for s in sorted(RVV_CACHE.glob("frame_*.npz")) if not (cache / s.name).exists()]
    for src in todo:
        with np.load(src) as r:
            stencil.save_frame(cache, int(src.stem.split("_")[1]), conserved.from_rvv_cache(r["X"]),
                               r["Y"][:1], float(r["time"]))
    if todo:
        print(f"built {len(todo)} frames of {cache}/ from {RVV_CACHE.name}/")


def load_dataset(every, cache):
    """Coarse conserved state X (frames, 5, nz, ny, nx) and f (frames, 1, nz, ny, nx), cached."""
    import_rvv_cache(cache)
    return stencil.load_dataset(every, cache, fields, coarse_frame)


# ----------------------------------------------------------------------------- model

def init_params(key, n_in, stencil_width, hidden, z0_bias):
    """stencil.init_params with one output, the last layer at zero and its bias z0_bias, so
    the model starts from a uniform f = sigmoid(z0_bias)."""
    params = stencil.init_params(key, n_in, stencil_width, hidden, 1)
    params[-1]["w"] = jnp.zeros_like(params[-1]["w"])
    params[-1]["b"] = jnp.full_like(params[-1]["b"], z0_bias)
    return params


def apply(params, x):
    """(B, C, nz + 2h, ny + 2h, nx + 2h) normalised, padded inputs -> (B, nz, ny, nx) z0."""
    return stencil.apply(params, x)[..., 0]


def loss_fn(params, x, y, f_floor, w_trace=1.0, w_temp=1e4):
    """Trace and temperature losses of rvv_tensor_model.loss_fn on y = f (B, 1, ...).
    ln f = -softplus(-z0) and ln(1 - f) = -softplus(z0) are stable for any z0.
    Returns (total, (trace, temp))."""
    z, f = apply(params, x), y[:, 0]
    trace = jnp.mean((-jax.nn.softplus(-z) - jnp.log(jnp.maximum(f, f_floor)))**2)
    temp = jnp.mean((-jax.nn.softplus(z) - jnp.log1p(-f))**2)
    return w_trace * trace + w_temp * temp, (trace, temp)


def predict(m, X, batch=8):
    """f (frames, nz, ny, nx) predicted by the saved model m from cached states X."""
    norm = lambda x: stencil.pad((features(x) - m["x_mean"]) / m["x_std"], m["stencil"] // 2)
    return jnp.concatenate([jax.nn.sigmoid(apply(m["params"], norm(X[i:i + batch])))
                            for i in range(0, len(X), batch)])


def scores(f_pred, X, f, f_floor=1e-8, f_mix=1e-3):
    """trace / temp: the two losses; rmse_log10_f_mix: RMSE of log10 f over the cells with
    f > f_mix (the mixing layer); ksg_total_err: relative error of the total subgrid kinetic
    energy sum <rho> k_sg; ksg_abs_err: sum |error of <rho> k_sg| / sum <rho> k_sg."""
    f_pred, f = f_pred.astype(jnp.float64), f.astype(jnp.float64)
    lf, lp = jnp.log(jnp.maximum(f, f_floor)), jnp.log(jnp.maximum(f_pred, 1e-300))
    mix = f > f_mix
    e = X[:, 0] * conserved.k_max(X)  # <rho> k_max
    K, K_pred = e * f, e * f_pred
    return {"trace": float(jnp.mean((lp - lf)**2)),
            "temp": float(jnp.mean((jnp.log1p(-f_pred) - jnp.log1p(-f))**2)),
            "rmse_log10_f_mix": float(jnp.sqrt(jnp.mean(((lp - lf) / np.log(10))[mix]**2))),
            "ksg_total_err": float(K_pred.sum() / K.sum() - 1),
            "ksg_abs_err": float(jnp.abs(K_pred - K).sum() / K.sum())}


# ----------------------------------------------------------------------------- training

def train(args):
    X, Y, t = load_dataset(args.every, Path(args.cache))
    # the split is made on all frames, so the validation frames are the same whatever t_min
    val = stencil.val_mask(len(X), args.val_every)
    keep = t >= args.t_min
    X, Y, t, val = X[keep], Y[keep], t[keep], val[keep]
    print(f"{len(X)} frames of {X.shape[2:]} coarse cells, t = {t.min():.2f}-{t.max():.2f} "
          f"(t_min = {args.t_min:g}); f: median {float(jnp.median(Y[:, 0])):.2e}, "
          f"{float(jnp.mean(Y[:, 0] > 1e-3)):.1%} of cells above 1e-3")

    Xin = features(X)
    Xtr, Ytr, Xva, Yva = Xin[~val], Y[~val], Xin[val], Y[val]
    x_mean, x_std = stencil.standardise(Xtr, in_types)
    norm = lambda X: stencil.pad((X - x_mean) / x_std, args.stencil // 2)
    Xtr, Xva = norm(Xtr), norm(Xva)

    key = jax.random.PRNGKey(args.seed)
    key, init_key = jax.random.split(key)
    f0 = jnp.exp(jnp.mean(jnp.log(jnp.maximum(Ytr[:, 0], args.f_floor))))
    params = init_params(init_key, Xin.shape[1], args.stencil, args.hidden,
                         float(jnp.log(f0 / (1 - f0))))

    loss = lambda p, x, y: loss_fn(p, x, y, args.f_floor, args.w_trace, args.w_temp)
    params, history = stencil.fit(params, loss, ("trace", "temp"),
                                  Xtr, Ytr, Xva, Yva, key, args, in_types, out_types)

    m = {"params": jax.device_get(params),
         "x_mean": jax.device_get(x_mean), "x_std": jax.device_get(x_std),
         "module": "models.conserved.ksg_model", "inputs": "conserved",
         "base_channels": base_channels, "channels": channels,
         "f_floor": args.f_floor, "t_min": args.t_min,
         "w_trace": args.w_trace, "w_temp": args.w_temp,
         **stencil.common_meta(args), "history": history}
    f_pred = predict(m, X)
    with jax.enable_x64(True):
        m["metrics"] = {s: scores(f_pred[sel], X[sel], Y[sel, 0], args.f_floor)
                        for s, sel in (("train", ~val), ("val", val))}
    for s, v in m["metrics"].items():
        print(f"{s:5s} " + "  ".join(f"{k} {x:.4g}" for k, x in v.items()))

    with open(args.out, "wb") as f:
        pickle.dump(m, f)
    print(f"saved {args.out}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    stencil.add_training_args(parser, "conserved/ksg_dataset_b16", "conserved/ksg_model.pkl")
    parser.set_defaults(weighting="auto", hidden=[256, 256, 256], stencil=3, epochs=2100)
    parser.add_argument("--f-floor", type=float, default=1e-8,
                        help="floor on the target f in the ln f loss")
    parser.add_argument("--t-min", type=float, default=2.5,
                        help="drop the frames before this time, the initial transient [Myr]")
    parser.add_argument("--w-trace", type=float, default=1.0,
                        help="weight of the ln f loss (--weighting fixed)")
    parser.add_argument("--w-temp", type=float, default=1e4,
                        help="weight of the ln T (= ln <P>) loss (--weighting fixed)")
    train(parser.parse_args())
