"""
2D subgrid kinetic energy model: k_sg of a coarse cell of the 8x16 grid from the coarse
conserved state U = (rho, m_x, m_y, E) of kh2d_256x512 (b = 32) and its gradients
(models/model_2d/common.py).  The 2D counterpart of models/conserved/ksg_model.py.

The network returns one unbounded number z0 per cell,

  f = sigmoid(z0) = k_sg / k_max,   k_max = (E - m^2 / 2 rho) / rho = <e_int>/<rho> + k_sg,

so 0 <= k_sg < k_max and the coarse pressure stays positive for any z0.  In 2D
k_sg = (tau_xx + tau_yy) / 2 (v_z = 0).  Losses as in the 3D model:

  trace: MSE of ln f (target floored at --f-floor) over all cells
  temp:  MSE of ln(1 - f) = ln T_pred - ln T over all cells

The inputs are Galilean invariant (common.features, common.galilean), so the predicted
k_sg does not depend on the bulk velocity of the run.

The cache stores, for every frame and every one of the b x offsets of the coarse blocks
(common.coarse_state), X = the coarse U (b, 4, ny, nx) and Y = (f, S_xx, S_yy, S_xy)
(b, 4, ny, nx), S = tau / Tr tau the in-plane shape tensor (I/2 where tau = 0), so the 2D S
model can share it.  Training uses every --shift-step-th offset; the train / validation
split is by frame, so all offsets of a validation frame are held out.

  python models/model_2d/ksg_model.py                       # all 32 offsets
  python models/model_2d/ksg_model.py --shift-step 32 --batch 4 --epochs 2000   # offset 0 only
"""

import argparse
import pickle
import sys
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from models.model_2d import common
from models.model_2d.common import base_channels, channels, features, in_types

out_types = ["scalar"]  # f


# ----------------------------------------------------------------------------- data

def coarse_frame(frame, b, shift=0):
    """X = coarse U (4, ny, nx), Y = (f, S_xx, S_yy, S_xy) (4, ny, nx) with the blocks
    offset by shift fine cells in x, float32 (computed in float64)."""
    X, tau = common.coarse_state(frame, b, shift)
    tr = tau[0] + tau[1]
    f = 0.5 * tr / common.k_max(X)  # k_sg = (tau_xx + tau_yy) / 2
    S = [np.where(tr > 0, t / np.where(tr > 0, tr, 1), 0.5 * (i == j))
         for t, (i, j) in zip(tau, common.PAIRS)]
    return X.astype(np.float32), np.stack([f, *S]).astype(np.float32)


def coarse_frame_shifts(frame, b):
    """coarse_frame at every x offset 0..b-1: X (b, 4, ny, nx), Y (b, 4, ny, nx)."""
    X, Y = zip(*(coarse_frame(frame, b, s) for s in range(b)))
    return np.stack(X), np.stack(Y)


def load_dataset(cache, b, every, run):
    """X (frames, b, 4, ny, nx), Y (frames, b, 4, ny, nx), t (frames): every x offset."""
    return common.load_dataset(cache, lambda fr: coarse_frame_shifts(fr, b), every, run)


def samples(A, shifts):
    """(frames, b, ...) -> (frames * len(shifts), ...), frame-major."""
    A = A[:, shifts]
    return A.reshape(-1, *A.shape[2:])


# ----------------------------------------------------------------------------- model

def init_params(key, n_in, stencil_width, hidden, z0_bias):
    """One output, last layer at zero with bias z0_bias: starts from uniform f = sigmoid(z0_bias)."""
    params = common.init_params(key, n_in, stencil_width, hidden, 1)
    params[-1]["w"] = jnp.zeros_like(params[-1]["w"])
    params[-1]["b"] = jnp.full_like(params[-1]["b"], z0_bias)
    return params


def apply(params, x):
    """(B, C, ny + 2h, nx + 2h) normalised padded inputs -> (B, ny, nx) z0."""
    return common.apply(params, x)[..., 0]


def loss_fn(params, x, y, f_floor, w_trace=1.0, w_temp=1e4):
    """Trace and temperature losses on y = f (B, 1, ny, nx).  Returns (total, (trace, temp))."""
    z, f = apply(params, x), y[:, 0]
    trace = jnp.mean((-jax.nn.softplus(-z) - jnp.log(jnp.maximum(f, f_floor)))**2)
    temp = jnp.mean((-jax.nn.softplus(z) - jnp.log1p(-f))**2)
    return w_trace * trace + w_temp * temp, (trace, temp)


def predict(m, X, batch=256):
    """f (frames, ny, nx) predicted by the saved model m from coarse states X (frames, 4, ny, nx)."""
    if m.get("inputs") != common.INPUTS:
        raise ValueError(f"model inputs {m.get('inputs')!r}, this code computes {common.INPUTS!r}")
    norm = lambda x: common.pad((features(x) - m["x_mean"]) / m["x_std"], m["stencil"] // 2)
    return jnp.concatenate([jax.nn.sigmoid(apply(m["params"], norm(X[i:i + batch])))
                            for i in range(0, len(X), batch)])


def scores(f_pred, X, f, f_floor=1e-8, f_mix=1e-3):
    """trace / temp losses; rmse_log10_f_mix over cells with f > f_mix; relative error of the
    total sum <rho> k_sg (ksg_total_err) and its L1 error (ksg_abs_err)."""
    f_pred, f, X = (np.asarray(a, np.float64) for a in (f_pred, f, X))  # numpy: float64 without jax x64
    lf, lp = np.log(np.maximum(f, f_floor)), np.log(np.maximum(f_pred, 1e-300))
    mix = f > f_mix
    e = X[:, 0] * common.k_max(X)
    K, K_pred = e * f, e * f_pred
    return {"trace": float(np.mean((lp - lf)**2)),
            "temp": float(np.mean((np.log1p(-f_pred) - np.log1p(-f))**2)),
            "rmse_log10_f_mix": float(np.sqrt(np.mean(((lp - lf) / np.log(10))[mix]**2))),
            "ksg_total_err": float(K_pred.sum() / K.sum() - 1),
            "ksg_abs_err": float(np.abs(K_pred - K).sum() / K.sum())}


# ----------------------------------------------------------------------------- training

def train(args):
    X, Y, t = load_dataset(args.cache, args.block, args.every, args.run)
    Y = Y[:, :, :1]
    val = common.val_mask(len(X), args.val_every)  # by frame
    keep = t >= args.t_min
    X, Y, t, val = X[keep], Y[keep], t[keep], val[keep]
    shifts = list(range(0, X.shape[1], args.shift_step))
    print(f"{len(X)} frames ({int(val.sum())} val) x {len(shifts)} x offsets of {X.shape[-2:]} "
          f"coarse cells, t = {t.min():.2f}-{t.max():.2f} (t_min = {args.t_min:g}); f: median "
          f"{float(jnp.median(Y[:, 0, 0])):.2e}, {float(jnp.mean(Y[:, 0, 0] > 1e-3)):.1%} of cells above 1e-3")

    Xtr, Ytr = samples(X[~val], shifts), samples(Y[~val], shifts)
    Xva, Yva = samples(X[val], shifts), samples(Y[val], shifts)
    Xtr, Xva = features(Xtr), features(Xva)
    x_mean, x_std = common.standardise(Xtr, in_types)
    norm = lambda X: common.pad((X - x_mean) / x_std, args.stencil // 2)
    Xtr, Xva = norm(Xtr), norm(Xva)

    key = jax.random.PRNGKey(args.seed)
    key, init_key = jax.random.split(key)
    f0 = jnp.exp(jnp.mean(jnp.log(jnp.maximum(Ytr[:, 0], args.f_floor))))
    params = init_params(init_key, Xtr.shape[1], args.stencil, args.hidden,
                         float(jnp.log(f0 / (1 - f0))))
    n_params = sum(int(np.prod(p.shape)) for layer in params for p in layer.values())
    print(f"{n_params} parameters, {len(Xtr)} training samples ({int(np.prod(Ytr.shape))} cells)")

    loss = lambda p, x, y: loss_fn(p, x, y, args.f_floor, args.w_trace, args.w_temp)
    params, history = common.fit(params, loss, ("trace", "temp"),
                                 Xtr, Ytr, Xva, Yva, key, args, in_types, out_types)

    params[0]["w"] = common.galilean(params[0]["w"])  # store the weights the network uses
    m = {"params": jax.device_get(params),
         "x_mean": jax.device_get(x_mean), "x_std": jax.device_get(x_std),
         "module": "models.model_2d.ksg_model",
         "base_channels": base_channels, "channels": channels,
         "f_floor": args.f_floor, "t_min": args.t_min,
         "w_trace": args.w_trace, "w_temp": args.w_temp,
         **common.common_meta(args), "history": history}
    # train / val over the offsets trained on; val_s0: validation frames at offset 0 only
    sets = {"train": (~val, shifts), "val": (val, shifts), "val_s0": (val, [0])}
    m["metrics"] = {}
    for name, (sel, sh) in sets.items():
        Xs, fs = samples(X[sel], sh), samples(Y[sel], sh)[:, 0]
        m["metrics"][name] = scores(predict(m, Xs), Xs, fs, args.f_floor)
    for s, v in m["metrics"].items():
        print(f"{s:5s} " + "  ".join(f"{k} {x:.4g}" for k, x in v.items()))

    stats = jax.devices()[0].memory_stats() or {}
    if "peak_bytes_in_use" in stats:
        print(f"peak device memory {stats['peak_bytes_in_use'] / 2**20:.1f} MiB "
              f"on {jax.devices()[0].device_kind}")

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "wb") as f:
        pickle.dump(m, f)
    print(f"saved {args.out}")


if __name__ == "__main__":
    jax.config.update("jax_enable_x64", False)
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    cache_of = common.add_training_args(parser, "rvv2d_xshift_dataset", "ksg_model.pkl")
    parser.set_defaults(batch=32, epochs=500, log_every=10)  # 32x more samples per epoch
    parser.add_argument("--f-floor", type=float, default=1e-8,
                        help="floor on the target f in the ln f loss")
    parser.add_argument("--t-min", type=float, default=0.0,
                        help="drop the frames before this time, the initial transient [Myr]")
    parser.add_argument("--w-trace", type=float, default=1.0,
                        help="weight of the ln f loss (--weighting fixed)")
    parser.add_argument("--w-temp", type=float, default=1e4,
                        help="weight of the ln T loss (--weighting fixed)")
    args = parser.parse_args()
    args.cache = cache_of(args)
    train(args)
