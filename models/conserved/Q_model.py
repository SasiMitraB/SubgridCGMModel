"""
Galilean-invariant subgrid energy flux q on conserved variables: the part of the subgrid
energy flux Q that has to be learnt (sec:Q-decomp of the notes),

  Q_i = u_j R_ij + q_i,   q_i = <rho> Fav(dpsi dv_i),   psi = h + |dv|^2 / 2,  h = gamma e_int / rho

dv = v minus the Favre mean of the block (eq-single_covariance), from the coarse conserved
state U = (rho, m, E) and its gradients: the 20 inputs of models/conserved/rvv_model.py
(models/conserved/conserved.py), plus ln k_max and grad ln k_max (features), computed from U
before the network so that it need not build them itself.

The network returns four unbounded numbers per cell, the magnitude of q and a Cartesian
vector a along it,

  |q| = <rho> k_max^{3/2} exp(z_m),     k_max = (E - m^2 / 2 rho) / rho   (from U)
  q / |q| = n = a / |a|,                 a = (a_x, a_y, a_z)

<rho> k_max^{3/2} is the dimensional scale of q (density times velocity cubed), so z_m is
the log of a dimensionless magnitude.  |q| spans about four decades between the phases, so
the magnitude is fitted in log space.  a is not constrained: any nonzero a gives a unit
vector, and unlike a (theta, phi) chart the map has no poles.  Only the direction of a
enters, so its length is free (a gauge direction of the outputs).  The losses:

  mag: MSE of ln |q| (= MSE of z_m against ln(|q| / <rho> k_max^{3/2}), target floored
       at --mag-floor) over all cells
  dir: 1 - cos(n, q), the cosine dissimilarity of the predicted direction, averaged with
       the weight min(1, f / f_dir), f = k_sg / k_max: the direction of q is noise in the
       cells with almost no subgrid motion, as the shape of R is (rvv_model --f-shape)
  flux: sum |q_pred - q|^2 / sum |q|^2, the relative error of the flux itself, weighted by
       its size (as rvv_model's R loss), so set by the cells that carry the flux

By default the magnitude and the direction come from two separate networks of the same size
(--separate).

The cache (X = the coarse U, Y = q_x, q_y, q_z, f in code units) is built from the dumps
(psi needs the fine-cell e_int and velocities, which no other cache keeps).

  python models/conserved/Q_model.py
"""

import argparse
import pickle
import sys
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from data.coarse_grain_utils import block_mean
from models import stencil
from models.conserved import conserved
from models.conserved.conserved import base_channels, k_max
from models.stencil import b

__all__ = ["apply", "base_channels", "channels", "direction", "features", "k_max",
           "load_dataset", "loss_fn", "predict", "predict_frames", "q_scale", "scores"]

fields = conserved.fields
targets = ["q_x", "q_y", "q_z", "f"]  # cached Y
# training targets: q, f, ln(|q| / scale), scale = <rho> k_max^{3/2}
out_types = ["vector", "scalar", "scalar", "scalar"]
LN_MAG = 4  # target channel of ln(|q| / <rho> k_max^{3/2}), after q (0-2) and f (3)
SCALE = 5   # target channel of <rho> k_max^{3/2}, for the flux loss

# network inputs: the 20 features of conserved.features, then ln k_max and its gradient (central
# differences in units of a coarse cell, with the run's boundaries, as conserved.gradient).
# k_max = (E - m^2 / 2 rho) / rho is a function of U, so these add no information, only a form
# of it that the network would otherwise have to build: the temperature-like gradient that
# sets most of the direction of q.
channels = conserved.channels + ["ln_kmax", "dx_ln_kmax", "dy_ln_kmax", "dz_ln_kmax"]
in_types = conserved.in_types + ["scalar", "vector"]


def features(X):
    """Cached coarse conserved state X (frames, 5, ...) -> network inputs (frames, 24, ...):
    conserved.features, ln k_max, grad ln k_max."""
    ln_k = jnp.log(jnp.maximum(k_max(X), 1e-30))
    return jnp.concatenate([conserved.features(X),
                            jnp.stack([ln_k, *conserved.gradient(ln_k)], axis=1)], axis=1)


# ----------------------------------------------------------------------------- data

def coarse_frame(frame, params):
    """Coarse conserved state (5, nz, ny, nx) and q_x, q_y, q_z, f = k_sg / k_max
    (4, nz, ny, nx) of one frame, in code units.  All moments are central moments about the
    Favre mean of the block (as theory/notes/plotting_scripts/energy_flux.py).  Computed on
    the device in float64, returned in float32."""
    gamma = float(params["hydro"]["gamma"])
    with jax.enable_x64(True):
        rho, v, U = conserved.fine_state(frame)
        eint = jnp.asarray(frame["eint"]).astype(jnp.float64)
        rho_c = block_mean(rho, b)
        nz, ny, nx = rho.shape
        blocks = lambda f: f.reshape(nz // b, b, ny // b, b, nx // b, b)
        up = (slice(None), None) * 3  # coarse (Z, Y, X) -> broadcast over the blocks
        rho_b = blocks(rho)
        fav = lambda x: jnp.mean(rho_b * x, axis=(1, 3, 5)) / rho_c

        dv = [blocks(vi) - (block_mean(rho * vi, b) / rho_c)[up] for vi in v]
        k2 = 0.5 * (dv[0]**2 + dv[1]**2 + dv[2]**2)
        psi = gamma * blocks(eint) / rho_b + k2
        dpsi = psi - fav(psi)[up]
        q = [rho_c * fav(dpsi * d) for d in dv]
        k_sg = fav(k2)
        f = k_sg / (block_mean(eint, b) / rho_c + k_sg)
        return conserved.coarse(U), jnp.stack([*q, f]).astype(jnp.float32)


def load_dataset(every, cache):
    """Coarse conserved state X (frames, 5, nz, ny, nx), targets Y (frames, 4, nz, ny, nx), cached."""
    return stencil.load_dataset(every, cache, fields, coarse_frame)


def q_scale(X):
    """<rho> k_max^{3/2} of coarse conserved states X (..., 5, nz, ny, nx), the scale of |q|."""
    return X[..., 0, :, :, :] * k_max(X)**1.5


def ln_magnitude(Y, X, floor):
    """ln(|q| / <rho> k_max^{3/2}) (frames, nz, ny, nx), |q| / scale floored at floor."""
    mag = jnp.sqrt(jnp.sum(Y[:, :3]**2, axis=1))
    return jnp.log(jnp.maximum(mag / q_scale(X), floor))


# ----------------------------------------------------------------------------- model

def init_params(key, n_in, stencil_width, hidden, z_m_bias, separate=True):
    """stencil.init_params with the outputs (z_m, a_x, a_y, a_z) and the last layer at zero,
    so the model starts from a uniform |q| / scale = exp(z_m_bias) along +x (a = (1, 0, 0)).
    separate: two networks of the same size, {"mag": z_m, "dir": a}."""
    def net(key, bias):
        params = stencil.init_params(key, n_in, stencil_width, hidden, len(bias))
        params[-1]["w"] = jnp.zeros_like(params[-1]["w"])
        params[-1]["b"] = jnp.array(bias, dtype=params[-1]["b"].dtype)
        return params
    if not separate:
        return net(key, [z_m_bias, 1.0, 0.0, 0.0])
    key_m, key_d = jax.random.split(key)
    return {"mag": net(key_m, [z_m_bias]), "dir": net(key_d, [1.0, 0.0, 0.0])}


def apply(params, x):
    """(B, C, nz + 2h, ny + 2h, nx + 2h) normalised, padded inputs -> (B, nz, ny, nx, 4)
    outputs (z_m, a_x, a_y, a_z), from one network or from the pair of
    init_params(separate=True)."""
    if isinstance(params, dict):
        return jnp.concatenate([stencil.apply(params["mag"], x), stencil.apply(params["dir"], x)],
                               axis=-1)
    return stencil.apply(params, x)


def direction(z):
    """Unit vector n = a / |a| (..., 3) in (x, y, z) from the outputs z (..., 4) =
    (z_m, a_x, a_y, a_z); |a| is floored so that a = 0 gives n = 0, not nan."""
    a = z[..., 1:4]
    return a / jnp.maximum(jnp.linalg.norm(a, axis=-1, keepdims=True), 1e-12)


def losses(z, y, f_dir):
    """mag:  MSE of z_m against ln(|q| / scale) = y[:, LN_MAG] over all cells.
    dir:  1 - n . q / |q|, averaged with the weight min(1, f / f_dir).
    flux: sum |q_pred - q|^2 / sum |q|^2 over the batch, q in code units: the error of the
          assembled flux, weighted by the size of the flux, so set by the cells that carry it
          (magnitude and direction together; the mag and dir terms weigh every cell alike).
    z (B, nz, ny, nx, 4), y = (q, f, ln(|q| / scale), scale) (B, 6, nz, ny, nx)."""
    mag = jnp.mean((z[..., 0] - y[:, LN_MAG])**2)
    q = jnp.moveaxis(y[:, :3], 1, -1)
    n = direction(z)
    cos = jnp.sum(n * q, axis=-1) / jnp.maximum(jnp.linalg.norm(q, axis=-1), 1e-30)
    w = jnp.minimum(1.0, y[:, 3] / f_dir)
    dir_ = jnp.sum(w * (1 - cos)) / jnp.maximum(jnp.sum(w), 1e-30)
    q_pred = n * (y[:, SCALE] * jnp.exp(z[..., 0]))[..., None]
    flux = jnp.sum((q_pred - q)**2) / jnp.maximum(jnp.sum(q**2), 1e-30)
    return mag, dir_, flux


def loss_fn(params, x, y, f_dir, w_mag=1.0, w_dir=1.0, w_flux=1.0):
    """w_mag * mag + w_dir * dir + w_flux * flux (losses).
    Returns (total, (mag, dir, flux))."""
    mag, dir_, flux = losses(apply(params, x), y, f_dir)
    return w_mag * mag + w_dir * dir_ + w_flux * flux, (mag, dir_, flux)


def normalised(m, X):
    """Cached states X (frames, 5, ...) -> the network input of the saved model m."""
    return stencil.pad((features(X) - m["x_mean"]) / m["x_std"], m["stencil"] // 2)


def predict(m, X):
    """q (frames, 3, nz, ny, nx) in code units from cached states X, for the saved model m
    (a dict with params, x_mean, x_std, stencil)."""
    z = apply(m["params"], normalised(m, X))
    return jnp.moveaxis(direction(z), -1, 1) * (q_scale(X) * jnp.exp(z[..., 0]))[:, None]


def predict_frames(m, X, batch=4):
    """predict, batch frames at a time, as a numpy array."""
    return np.concatenate([np.asarray(predict(m, jnp.asarray(X[i:i + batch])))
                           for i in range(0, len(X), batch)])


def scores(q_pred, X, Y, mag_floor=1e-12, f_dir=1e-3):
    """mag: MSE of ln(|q| / scale) as the loss; rmse_log10_mag_mix: RMSE of log10 |q| over the
    cells with f > f_dir; cos_mix: mean cosine of the angle between q_pred and q there;
    q_rel_err: sum |q_pred - q| / sum |q| over all cells (the error of the flux itself)."""
    q_pred, Y = q_pred.astype(np.float64), np.asarray(Y, np.float64)
    q, f = Y[:, :3], Y[:, 3]
    scale = np.asarray(q_scale(np.asarray(X, np.float64)))
    mag, mag_pred = np.linalg.norm(q, axis=1), np.linalg.norm(q_pred, axis=1)
    lt = np.log(np.maximum(mag / scale, mag_floor))
    lp = np.log(np.maximum(mag_pred / scale, 1e-300))
    mix = f > f_dir
    cos = np.sum(q * q_pred, axis=1) / np.maximum(mag * mag_pred, 1e-300)
    return {"mag": float(np.mean((lp - lt)**2)),
            "rmse_log10_mag_mix": float(np.sqrt(np.mean(((lp - lt) / np.log(10))[mix]**2))),
            "cos_mix": float(np.mean(cos[mix])),
            "cos_flux_weighted": float(np.sum(cos * mag) / mag.sum()),
            "flux": float(np.sum((q_pred - q)**2) / np.sum(q**2)),
            "q_rel_err": float(np.linalg.norm(q_pred - q, axis=1).sum() / mag.sum())}


# ----------------------------------------------------------------------------- training

def train(args):
    X, Y, t = load_dataset(args.every, Path(args.cache))
    # the split is made on all frames, so the validation frames are the same whatever t_min
    val = stencil.val_mask(len(X), args.val_every)
    keep = t >= args.t_min
    X, Y, t, val = X[keep], Y[keep], t[keep], val[keep]
    ln_mag = ln_magnitude(Y, X, args.mag_floor)
    Yfull = jnp.concatenate([Y, ln_mag[:, None], q_scale(X)[:, None]], axis=1)
    print(f"{len(X)} frames of {X.shape[2:]} coarse cells, t = {t.min():.2f}-{t.max():.2f} "
          f"(t_min = {args.t_min:g})")
    print(f"log10 |q| / <rho> k_max^1.5: median {float(jnp.median(ln_mag)) / np.log(10):.2f}, "
          f"{float(jnp.mean(ln_mag <= np.log(args.mag_floor))):.2e} of cells at the floor; "
          f"{float(jnp.mean(Y[:, 3] > args.f_dir)):.1%} of cells above f_dir = {args.f_dir:g}")

    Xin = features(X)
    Xtr, Ytr, Xva, Yva = Xin[~val], Yfull[~val], Xin[val], Yfull[val]
    x_mean, x_std = stencil.standardise(Xtr, in_types)
    norm = lambda X: stencil.pad((X - x_mean) / x_std, args.stencil // 2)
    Xtr, Xva = norm(Xtr), norm(Xva)

    key = jax.random.PRNGKey(args.seed)
    key, init_key = jax.random.split(key)
    params = init_params(init_key, Xin.shape[1], args.stencil, args.hidden,
                         float(jnp.mean(Ytr[:, LN_MAG])), separate=args.separate)

    loss = lambda p, x, y: loss_fn(p, x, y, args.f_dir, args.w_mag, args.w_dir, args.w_flux)
    params, history = stencil.fit(params, loss, ("mag", "dir", "flux"),
                                  Xtr, Ytr, Xva, Yva, key, args, in_types, out_types)

    m = {"params": jax.device_get(params),
         "x_mean": jax.device_get(x_mean), "x_std": jax.device_get(x_std),
         "module": "models.conserved.Q_model", "inputs": "conserved",
         "base_channels": base_channels, "channels": channels, "targets": targets,
         "mag_floor": args.mag_floor, "f_dir": args.f_dir, "t_min": args.t_min,
         "w_mag": args.w_mag, "w_dir": args.w_dir, "w_flux": args.w_flux,
         "separate": args.separate,
         **stencil.common_meta(args), "history": history}
    X, Y = np.asarray(X), np.asarray(Y)
    q_pred = predict_frames(m, X)
    val = np.asarray(val)
    m["metrics"] = {s: scores(q_pred[sel], X[sel], Y[sel], args.mag_floor, args.f_dir)
                    for s, sel in (("train", ~val), ("val", val))}
    for s, v in m["metrics"].items():
        print(f"{s:5s} " + "  ".join(f"{k} {x:.4g}" for k, x in v.items()))

    with open(args.out, "wb") as f:
        pickle.dump(m, f)
    print(f"saved {args.out}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    stencil.add_training_args(parser, "conserved/q_dataset_b16", "conserved/q_model.pkl")
    parser.set_defaults(weighting="auto", hidden=[256, 256, 256], stencil=3, epochs=2100)
    parser.add_argument("--mag-floor", type=float, default=1e-12,
                        help="floor on the target |q| / <rho> k_max^{3/2} in the ln |q| loss")
    parser.add_argument("--f-dir", type=float, default=1e-3,
                        help="the direction loss weights a cell by min(1, f / f_dir)")
    parser.add_argument("--t-min", type=float, default=2.5,
                        help="drop the frames before this time, the initial transient [Myr]")
    parser.add_argument("--separate", action=argparse.BooleanOptionalAction, default=True,
                        help="separate networks for the magnitude and the direction")
    parser.add_argument("--w-mag", type=float, default=1.0,
                        help="weight of the ln |q| loss (--weighting fixed)")
    parser.add_argument("--w-dir", type=float, default=1.0,
                        help="weight of the direction loss (--weighting fixed)")
    parser.add_argument("--w-flux", type=float, default=1.0,
                        help="weight of the flux loss (--weighting fixed)")
    train(parser.parse_args())
