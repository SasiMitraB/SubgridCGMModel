"""
Cooling-correction model on conserved variables: the model of models/cooling_model.py
(theory/notes/Overleaf, eq-cooling, eq-cooling-model, eq-gate-cut) with inputs restricted to
the coarse conserved state U = (rho, m, E) and its gradients (models/conserved/conserved.py),
plus the gate channel.

The correction is

  C = g (<rho>/mu m_u)^2 [Lfull(T_U) e^z - Lcut(T_CG)]
  z = ln <n^2 Lcut(T)> / ((<rho>/mu m_u)^2 Lfull(T_U))

The second term is the coarse cooling that Hydro applies from w0, at T_CG = <P>/<rho>, and C
must cancel it exactly, so it is unchanged.  The first term is the network's estimate of
the true cooling <n^2 Lcut(T)>; its reference temperature is now

  T_U = (gamma - 1) (E - m^2 / 2 rho) / rho  (in K),

which needs only u0, where T_CG needs k_sg as well (T_U >= T_CG; they differ by up to
~0.06 dex in the mixing layers, through rho k_sg).  So z differs from that of
models/cooling_model.py by ln Lfull(T_CG) / Lfull(T_U), and its RMSE is not comparable;
the cooling errors (abs_err, total_err) are.

The gate g of the targets (eq-gate-cut) and the in / out of the window split of the loss
keep their definitions on T_CG, so they pick out the same cells as before.  The gate input
is the true g, or with --gate-model the prediction of a conserved gate model
(models/conserved/gate_model.py).

With --ksg-model the prediction of a conserved k_sg model (models/conserved/ksg_model.py,
f = sigmoid(z0) = k_sg / k_max) is appended as two more scalar channels,

  log10 f        the subgrid kinetic energy fraction (turbulent mixing)
  log10 (1 - f)  = log10 T_CG / T_U, the temperature the coarse cooling term is taken at,

both functions of u0 only (AthenaK predicts k_sg before the cooling correction), and computed
stably from z0 as -softplus(-z0) / ln 10 and -softplus(z0) / ln 10.

The cache (X = the coarse U; Y = log10 <n^2 Lcut>, log10 (<rho>/mu m_u)^2 Lfull(T_CG),
the window flag of T_CG, log10 (<rho>/mu m_u)^2 Lfull(T_U)) is built from the rvv and
cooling_z caches of the primitive models where they have the frame, from the dumps
otherwise.

  python models/conserved/cooling_model.py --gate-model outputs/gate_conserved_<ts>/gate_model.pkl \
      [--ksg-model outputs/ksg_conserved_<ts>/ksg_model.pkl]
"""

import argparse
import importlib
import pickle
import sys
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from vis_athenak import SimulationData
from vis_athenak.utils.units import Units

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from data.coarse_grain_utils import block_mean
from models import stencil
from models.conserved import conserved
from models.conserved.conserved import base_channels, fields
from models.cooling_model import (K_CUT, LN10, cooling_function, in_window, lambda_full,
                                  loss_fn, out_types)
from models.stencil import b, masked_mean

channels = [*conserved.channels, "gate"]
in_types = [*conserved.in_types, "scalar"]
KSG_CHANNELS = ["log_f", "log_1mf"]  # appended with --ksg-model


def model_channels(ksg_model):
    """Input channels and their augment.py types, with or without the k_sg channels."""
    if ksg_model is None:
        return channels, in_types
    return [*channels, *KSG_CHANNELS], [*in_types, *["scalar"] * len(KSG_CHANNELS)]

MODELS = Path(stencil.__file__).parent
RVV_CACHE, PRIM_COOLING_CACHE = MODELS / "rvv_dataset_b16", MODELS / "cooling_z_dataset_b16"


# ----------------------------------------------------------------------------- data

def log_full_U(U, params):
    """log10 (<rho>/mu m_u)^2 Lfull(T_U) [erg cm^-3 s^-1] of coarse conserved states U
    (5, ...), T_U the temperature of E - m^2 / 2 rho.  Call inside jax.enable_x64."""
    units = Units.from_params(params)
    gamma = float(params["hydro"]["gamma"])
    rho, m, E = U[0], U[1:4], U[4]
    T_U = units.temperature_cgs * (gamma - 1) * (E - 0.5 * jnp.sum(m**2, axis=0) / rho) / rho
    return jnp.log10((units.number_density_cgs * rho)**2 * lambda_full(T_U))


def coarse_frame(frame, params):
    """Coarse conserved state (5, nz, ny, nx) and Y (4, nz, ny, nx) of one frame (see the
    module docstring), from the dumps.  Computed on the device in float64, returned in
    float32."""
    units = Units.from_params(params)
    gamma = float(params["hydro"]["gamma"])
    with jax.enable_x64(True):
        rho, _, U = conserved.fine_state(frame)
        P = (gamma - 1) * jnp.asarray(frame["eint"]).astype(jnp.float64)
        rho_c = block_mean(rho, b)
        T_c = units.temperature_cgs * block_mean(P, b) / rho_c
        num = block_mean((units.number_density_cgs * rho)**2
                         * cooling_function(units.temperature_cgs * P / rho), b)
        full = (units.number_density_cgs * rho_c)**2 * lambda_full(T_c)
        U_c = jnp.stack([block_mean(u, b) for u in U])
        y = jnp.stack([jnp.log10(num), jnp.log10(full), in_window(T_c), log_full_U(U_c, params)])
        return U_c.astype(jnp.float32), y.astype(jnp.float32)


def run_params():
    return SimulationData(stencil.athinput, f"{stencil.run}/bin").params


def import_primitive_caches(cache):
    """Fill the cache with every frame that the primitive-variable caches already hold:
    X from the rvv_tensor_model cache (conserved.from_rvv_cache), the first three channels
    of Y from the cooling_z cache (same block averages), the fourth computed from X."""
    cache = stencil.cache_dir(cache)
    cache.mkdir(parents=True, exist_ok=True)
    todo = [src for src in sorted(RVV_CACHE.glob("frame_*.npz"))
            if not (cache / src.name).exists() and (PRIM_COOLING_CACHE / src.name).exists()]
    if not todo:
        return
    params = run_params()
    for src in todo:
        with np.load(src) as r, np.load(PRIM_COOLING_CACHE / src.name) as c:
            if float(r["time"]) != float(c["time"]):
                raise ValueError(f"{src} and {PRIM_COOLING_CACHE / src.name} are different snapshots")
            x = conserved.from_rvv_cache(r["X"])
            with jax.enable_x64(True):
                lf = log_full_U(jnp.asarray(x, jnp.float64), params)
            y = np.concatenate([c["Y"], np.asarray(lf, np.float32)[None]])
            stencil.save_frame(cache, int(src.stem.split("_")[1]), x, y, float(c["time"]))
    print(f"built {len(todo)} frames of {cache}/ from {RVV_CACHE.name}/ and {PRIM_COOLING_CACHE.name}/")


def load_dataset(every, cache):
    """Coarse conserved state X (frames, 5, nz, ny, nx) and Y (frames, 4, nz, ny, nx),
    cached.  Frames in the primitive caches are taken from them, the rest coarse-grained
    from the dumps."""
    import_primitive_caches(cache)
    return stencil.load_dataset(every, cache, fields, coarse_frame)


def targets(Y, k=K_CUT):
    """z (0 where g = 0), the gate g of eq-gate-cut with cut k, and the window flag, each
    (frames, nz, ny, nx) float32, from the cached Y.  g uses the z of eq-cooling-model on
    T_CG, so it is the gate of models/cooling_model.py; the returned z is on T_U."""
    log_num, log_full_CG, inside, log_full_U_ = Y[:, 0], Y[:, 1], Y[:, 2], Y[:, 3]
    cools = jnp.isfinite(log_num)
    z_CG = jnp.where(cools, LN10 * (log_num - log_full_CG), 0.0)
    g = cools & ((inside > 0.5) | (z_CG >= k))
    z = jnp.where(g, LN10 * (log_num - log_full_U_), 0.0)
    return z, g.astype(jnp.float32), inside


def correction(z, g, Y):
    """C [erg cm^-3 s^-1] from z, a gate g and the cached Y: the predicted true cooling
    minus the coarse cooling Hydro applies."""
    return jnp.where(g > 0.5, 10**Y[:, 3] * jnp.exp(z) - Y[:, 2] * 10**Y[:, 1], 0.0)


def true_correction(Y):
    """C = <n^2 Lcut> - (<rho>/mu m_u)^2 Lcut(T_CG) of the cached Y, with no gate cut."""
    return 10**Y[:, 0] - Y[:, 2] * 10**Y[:, 1]


def gate_input(X, Y, k=K_CUT, gate_path=None, batch=8):
    """The gate channel (frames, 1, nz, ny, nx): the true g of targets(Y, k), or with
    gate_path the prediction (probability > 0.5) of a conserved gate model from X."""
    if gate_path is None:
        return targets(Y, k)[1][:, None]
    m, gm = load_conserved_model(gate_path, "gate")
    norm = lambda x: stencil.pad((gm.features(x) - m["x_mean"]) / m["x_std"], m["stencil"] // 2)
    p = jnp.concatenate([jax.nn.sigmoid(gm.apply(m["params"], norm(X[i:i + batch])))
                         for i in range(0, len(X), batch)])
    return (p > 0.5).astype(jnp.float32)[:, None]


def load_conserved_model(path, kind):
    """The pickled conserved-variable model at path and its module, checked to be a kind
    (gate / ksg) model."""
    with open(path, "rb") as f:
        m = pickle.load(f)
    if m.get("inputs") != "conserved" or not m.get("module", "").endswith(f"{kind}_model"):
        raise ValueError(f"{path} is not a conserved-variable {kind} model")
    return m, importlib.import_module(m["module"])


def ksg_input(X, ksg_path, batch=8):
    """The k_sg channels (frames, 2, nz, ny, nx): log10 f and log10 (1 - f) of the
    prediction f = sigmoid(z0) of the conserved k_sg model at ksg_path, from X."""
    m, km = load_conserved_model(ksg_path, "ksg")
    norm = lambda x: stencil.pad((km.features(x) - m["x_mean"]) / m["x_std"], m["stencil"] // 2)
    z0 = jnp.concatenate([km.apply(m["params"], norm(X[i:i + batch]))
                          for i in range(0, len(X), batch)])
    return jnp.stack([-jax.nn.softplus(-z0), -jax.nn.softplus(z0)], axis=1) / LN10


# ----------------------------------------------------------------------------- model

def apply(params, x):
    """(B, C, nz + 2h, ny + 2h, nx + 2h) normalised, padded inputs -> (B, nz, ny, nx) z."""
    return stencil.apply(params, x)[..., 0]


def network_input(X, gate, ksg=None):
    """Network inputs (frames, C, ...) from the cached X, the gate channel and, if given,
    the k_sg channels (ksg_input)."""
    return jnp.concatenate([conserved.features(X), gate, *([] if ksg is None else [ksg])], axis=1)


def predict(m, X, Y, batch=8):
    """z predicted by the saved model m for cached inputs X and Y, and the gate channel it
    was given (frames, nz, ny, nx)."""
    gate = gate_input(X, Y, m["k_cut"], m["gate_model"])
    ksg = ksg_input(X, m["ksg_model"]) if m.get("ksg_model") else None
    sl = lambda a, i: None if a is None else a[i:i + batch]
    z = jnp.concatenate([
        apply(m["params"], stencil.pad((network_input(sl(X, i), sl(gate, i), sl(ksg, i))
                                        - m["x_mean"]) / m["x_std"], m["stencil"] // 2))
        for i in range(0, len(X), batch)])
    return z, gate[:, 0]


def scores(z_pred, gate, Y, k=K_CUT):
    """RMSE of z on the gated cells inside and outside the window, and the error in the
    cooling: sum |C_pred - C_true| / sum <n^2 Lcut> and the relative error of the total
    cooling sum <n^2 Lcut>, with C_pred built with the gate given."""
    z, g, inside = targets(Y, k)
    rmse = lambda mask: float(jnp.sqrt(masked_mean((z_pred - z)**2, mask)))
    C_true, C_pred = true_correction(Y), correction(z_pred, gate, Y)
    total = jnp.sum(10**Y[:, 0])
    return {"rmse_in": rmse(g * inside), "rmse_out": rmse(g * (1 - inside)),
            "abs_err": float(jnp.sum(jnp.abs(C_pred - C_true)) / total),
            "total_err": float(jnp.sum(C_pred - C_true) / total)}


# ----------------------------------------------------------------------------- training

def train(args):
    X, Y, t = load_dataset(args.every, Path(args.cache))
    # the split is made on all frames, so the validation frames are the same whatever t_min
    val = stencil.val_mask(len(X), args.val_every)
    keep = t >= args.t_min
    X, Y, t, val = X[keep], Y[keep], t[keep], val[keep]
    z, g, inside = targets(Y, args.k_cut)
    gate = gate_input(X, Y, args.k_cut, args.gate_model)
    print(f"{len(X)} frames of {X.shape[2:]} coarse cells, t = {t.min():.2f}-{t.max():.2f} "
          f"(t_min = {args.t_min:g}); g = 1 in {float(jnp.mean(g)):.1%} of cells "
          f"({float(jnp.mean(g * inside)):.1%} inside the window), gate input "
          f"{args.gate_model or 'true g'} = 1 in {float(jnp.mean(gate)):.1%}")
    ksg = None
    if args.ksg_model:
        ksg = ksg_input(X, args.ksg_model)
        print(f"k_sg input {args.ksg_model}: log10 f median {float(jnp.median(ksg[:, 0])):.2f}, "
              f"log10 (1 - f) min {float(jnp.min(ksg[:, 1])):.3f}")
    chans, types = model_channels(args.ksg_model)

    Xin, Yt = network_input(X, gate, ksg), jnp.stack([z, g, inside], axis=1)
    Xtr, Ytr, Xva, Yva = Xin[~val], Yt[~val], Xin[val], Yt[val]
    x_mean, x_std = stencil.standardise(Xtr, types)
    norm = lambda X: stencil.pad((X - x_mean) / x_std, args.stencil // 2)
    Xtr, Xva = norm(Xtr), norm(Xva)

    key = jax.random.PRNGKey(args.seed)
    key, init_key = jax.random.split(key)
    params = stencil.init_params(init_key, Xin.shape[1], args.stencil, args.hidden, 1)

    loss = lambda p, x, y: loss_fn(p, x, y, args.w_in, args.w_out)
    params, history = stencil.fit(params, loss, ("in", "out"),
                                  Xtr, Ytr, Xva, Yva, key, args, types, out_types)

    m = {"params": jax.device_get(params),
         "x_mean": jax.device_get(x_mean), "x_std": jax.device_get(x_std),
         "module": "models.conserved.cooling_model", "inputs": "conserved",
         "base_channels": base_channels, "channels": chans,
         "k_cut": args.k_cut, "gate_model": args.gate_model, "ksg_model": args.ksg_model,
         "t_min": args.t_min, "w_in": args.w_in, "w_out": args.w_out,
         **stencil.common_meta(args), "history": history}
    z_pred, gate_used = predict(m, X, Y)
    m["metrics"] = {s: scores(z_pred[sel], gate_used[sel], Y[sel], args.k_cut)
                    for s, sel in (("train", ~val), ("val", val))}
    for s, v in m["metrics"].items():
        print(f"{s:5s} " + "  ".join(f"{k} {x:.4f}" for k, x in v.items()))

    with open(args.out, "wb") as f:
        pickle.dump(m, f)
    print(f"saved {args.out}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    stencil.add_training_args(parser, "conserved/cooling_dataset_b16", "conserved/cooling_model.pkl")
    parser.add_argument("--k-cut", type=float, default=K_CUT,
                        help="gate cut: g = 0 for the cells outside the window with z < k "
                             "(z of eq-cooling-model on T_CG, as in models/cooling_model.py)")
    parser.add_argument("--gate-model", default=None,
                        help="conserved gate_model.pkl whose prediction is the gate input "
                             "(default: the true gate)")
    parser.add_argument("--ksg-model", default=None,
                        help="conserved ksg_model.pkl whose prediction f = k_sg / k_max is "
                             "appended as the inputs log10 f and log10 (1 - f) (default: none)")
    parser.add_argument("--t-min", type=float, default=2.5,
                        help="drop the frames before this time, the initial transient [Myr]")
    parser.add_argument("--w-in", type=float, default=1.0,
                        help="weight of the z MSE over gated cells inside the window")
    parser.add_argument("--w-out", type=float, default=1.0,
                        help="weight of the z MSE over gated cells outside the window")
    train(parser.parse_args())
