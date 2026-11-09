"""
Mixing-layer gate on conserved variables: the classifier of models/gate_model.py (is there
any mixing-layer gas, 1.05e4 < T <= 0.95e6 K, in a coarse cell of the 16x64x16 grid?), with
inputs restricted to the coarse conserved state U = (rho, m, E) and its gradients
(models/conserved/conserved.py), which is all AthenaK has when the closures are predicted.

Targets, network, loss and scores are those of models/gate_model.py: the gate logit plus the
auxiliary mixing mass fraction f_mix, both from the fine cells of each block.  Only the
inputs change; the cache (X = the coarse U, Y = f_mix, plus the subgrid temperature PDF) is
a separate directory, conserved/gate_dataset_b16.

  python models/conserved/gate_model.py --every 2 --epochs 200
"""

import argparse
import pickle
import sys
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from vis_athenak.utils.units import Units

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from data.coarse_grain_utils import block_mean
from models import stencil
from models.conserved import conserved
from models.conserved.conserved import base_channels, channels, features, fields, in_types
from models.gate_model import (T_MIX, apply, gate, load_pdf, loss_fn, out_types, scores,
                               temperature_pdf)
from models.stencil import b

__all__ = ["apply", "base_channels", "channels", "features", "gate", "load_dataset",
           "load_pdf", "loss_fn", "scores"]


# ----------------------------------------------------------------------------- data

def coarse_frame(frame, params):
    """Coarse conserved state (5, nz, ny, nx), mixing mass fraction f_mix (nz, ny, nx) and
    {"pdf": temperature_pdf} of one frame.  Computed on the device in float64, returned in
    float32."""
    units = Units.from_params(params)
    gamma = float(params["hydro"]["gamma"])
    with jax.enable_x64(True):
        rho, _, U = conserved.fine_state(frame)
        T = units.temperature_cgs * (gamma - 1) * jnp.asarray(frame["eint"]).astype(jnp.float64) / rho
        f_mix = block_mean(rho * ((T > T_MIX[0]) & (T <= T_MIX[1])), b) / block_mean(rho, b)
        return (conserved.coarse(U), f_mix.astype(jnp.float32),
                {"pdf": temperature_pdf(rho, T).astype(jnp.float32)})


MODELS = Path(stencil.__file__).parent
RVV_CACHE, PRIM_GATE_CACHE = MODELS / "rvv_dataset_b16", MODELS / "gate_dataset_b16"


def import_primitive_caches(cache):
    """Fill the cache with every frame that the primitive-variable caches already hold:
    X from the rvv_tensor_model cache (conserved.from_rvv_cache), f_mix and the PDF from the
    primitive gate cache, which use the same block averages.  Saves reading the dumps."""
    cache = stencil.cache_dir(cache)
    cache.mkdir(parents=True, exist_ok=True)
    done = 0
    for src in sorted(RVV_CACHE.glob("frame_*.npz")):
        gate_src, dst = PRIM_GATE_CACHE / src.name, cache / src.name
        if dst.exists() or not gate_src.exists():
            continue
        with np.load(src) as r, np.load(gate_src) as g:
            if float(r["time"]) != float(g["time"]):
                raise ValueError(f"{src} and {gate_src} are different snapshots")
            stencil.save_frame(cache, int(src.stem.split("_")[1]), conserved.from_rvv_cache(r["X"]),
                               g["Y"], float(g["time"]), {"pdf": g["pdf"]})
        done += 1
    if done:
        print(f"built {done} frames of {cache}/ from {RVV_CACHE.name}/ and {PRIM_GATE_CACHE.name}/")


def load_dataset(every, cache):
    """Coarse conserved state X (frames, 5, nz, ny, nx) and f_mix (frames, nz, ny, nx),
    cached; the PDFs stay in the cache (load_pdf).  Frames in the primitive caches are
    taken from them, the rest coarse-grained from the dumps."""
    import_primitive_caches(cache)
    return stencil.load_dataset(every, cache, fields, coarse_frame)


# ----------------------------------------------------------------------------- training

def train(args):
    X, F, t = load_dataset(args.every, Path(args.cache))
    print(f"{len(X)} frames of {X.shape[2:]} coarse cells, t = {t.min():.1f}-{t.max():.1f}")
    X, Y = features(X), jnp.stack([gate(F, args.min_frac), F], axis=1)  # (frames, 2, ...)

    val = stencil.val_mask(len(X), args.val_every)
    Xtr, Ytr, Xva, Yva = X[~val], Y[~val], X[val], Y[val]
    print(f"mixing cells (gate = 1): {float(jnp.mean(Ytr[:, 0])):.1%} train, "
          f"{float(jnp.mean(Yva[:, 0])):.1%} validation")

    x_mean, x_std = stencil.standardise(Xtr, in_types)
    norm = lambda X: stencil.pad((X - x_mean) / x_std, args.stencil // 2)
    Xtr, Xva = norm(Xtr), norm(Xva)

    key = jax.random.PRNGKey(args.seed)
    key, init_key = jax.random.split(key)
    params = stencil.init_params(init_key, X.shape[1], args.stencil, args.hidden, 2)

    loss = lambda p, x, y: loss_fn(p, x, y, args.w_pos, args.w_neg, args.w_aux)
    params, history = stencil.fit(params, loss, ("pos", "neg", "aux"),
                                  Xtr, Ytr, Xva, Yva, key, args, in_types, out_types)

    metrics = {"train": scores(params, Xtr, Ytr), "val": scores(params, Xva, Yva)}
    for split, m in metrics.items():
        print(f"{split:5s} " + "  ".join(f"{k} {v:.4f}" for k, v in m.items()))

    with open(args.out, "wb") as f:
        pickle.dump({"params": jax.device_get(params),
                     "x_mean": jax.device_get(x_mean), "x_std": jax.device_get(x_std),
                     "module": "models.conserved.gate_model",
                     "inputs": "conserved", "base_channels": base_channels,
                     "channels": channels, "min_frac": args.min_frac, "t_mix": T_MIX,
                     "w_pos": args.w_pos, "w_neg": args.w_neg, "w_aux": args.w_aux,
                     "metrics": metrics,
                     **stencil.common_meta(args), "history": history}, f)
    print(f"saved {args.out}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    stencil.add_training_args(parser, "conserved/gate_dataset_b16", "conserved/gate_model.pkl")
    parser.add_argument("--min-frac", type=float, default=0.0,
                        help="gate = 1 where the mixing mass fraction exceeds this (0: any mass)")
    parser.add_argument("--w-pos", type=float, default=1.0,
                        help="weight of the cross-entropy over mixing cells (gate = 1)")
    parser.add_argument("--w-neg", type=float, default=1.0,
                        help="weight of the cross-entropy over non-mixing cells (gate = 0); "
                             "above --w-pos it penalises false positives harder")
    parser.add_argument("--w-aux", type=float, default=1.0,
                        help="weight of the auxiliary mean squared error on f_mix (0: unused)")
    train(parser.parse_args())
