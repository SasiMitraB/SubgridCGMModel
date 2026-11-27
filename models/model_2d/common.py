"""
Shared pieces of the 2D stencil models (models/model_2d/): the 2D KH run they train on, its
coarse-graining to the 8x16 grid, the conserved-variable features, the symmetry group of the
square (D4) used for augmentation, the 2D stencil network and the training loop.

This is the 2D counterpart of models/stencil.py + models/augment.py +
models/conserved/conserved.py.  The run is kh2d_256x512 (10 x 20 pc, nx3 = 1, v_z = 0
identically), coarse-grained by b = 32 to 8x16 coarse cells of 1.25 pc.  Since v_z = 0 the
coarse conserved state is

  U = (rho, m_x, m_y, E)

(m_z = 0 and every z-derivative vanish).  The network inputs are functions of U that are
Galilean invariant, apart from the velocity itself:

  log10 rho, u = m / rho, log10 k_max (k_max = (E - m^2 / 2 rho) / rho),
  grad log10 rho, grad log10 k_max,
  Su_ij = (d_j u_i + d_i u_j) / 2  (xx, yy, xy),   curl_z u = d_x u_y - d_y u_x

Under a boost v -> v + V, m -> m + rho V and E -> E + m.V + rho V^2 / 2, so m, E and grad m
all change, but rho, k_max and the gradients of u do not.  u only shifts by V, and the
network's stencil weights on the u channels are projected to sum to zero (galilean), so a
uniform shift drops out: the network sees u only through its differences across the stencil.
The predictions are therefore exactly boost invariant, as k_sg is.

Training data: x is periodic, so the coarse blocks can start at any of the b fine-cell
offsets in x (coarse_state(..., shift)).  Every offset gives a different coarse field of the
same frame; the cache keeps all b of them.

Field types for augmentation: scalar, pseudoscalar (curl_z: picks up det R), vector
(x, y), sym_tensor (xx, yy, xy).  Arrays are (..., C, ny, nx); array axis -1 is x, -2 is y.

The network looks at a stencil x stencil box of coarse cells (VALID 2D conv over the padded
frame, then a pointwise MLP).  Padding is periodic in x and edge-copied in y (reflect /
constant boundaries of the run), applied before augmentation so the boundaries rotate with
the box.

  python models/model_2d/common.py    # self-test of the D4 augmentation and feature equivariance
"""

import itertools
import sys
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import optax
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from models.stencil import combine, frame_path, make_step, save_frame, val_mask, weighted  # noqa: F401

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).parent
RUN = ROOT / "simulation_outputs/2D_outputs/kh2d_256x512"
B = 32  # coarse-graining block: 256x512 -> 8x16

fields = ["dens", "velx", "vely", "eint"]  # read from the hydro_w dumps (velz = 0)
base_channels = ["rho", "m_x", "m_y", "E"]
channels = ["log_rho", "u_x", "u_y", "log_kmax",
            "dx_log_rho", "dy_log_rho", "dx_log_kmax", "dy_log_kmax",
            "Su_xx", "Su_yy", "Su_xy", "curl_u_z"]
in_types = ["scalar", "vector", "scalar", "vector", "vector", "sym_tensor", "pseudoscalar"]
velocity_channels = [1, 2]  # u: its stencil weights sum to zero (galilean)
INPUTS = "galilean_2d"  # tag of this feature set, recorded in the saved models
PAIRS = [(0, 0), (1, 1), (0, 1)]


# ----------------------------------------------------------------------------- coarse-graining

def blocks(f, b):
    """(ny, nx) -> (ny/b, b, nx/b, b)."""
    ny, nx = f.shape
    if ny % b or nx % b:
        raise ValueError(f"grid {f.shape} not divisible by block size {b}")
    return f.reshape(ny // b, b, nx // b, b)


def block_mean(f, b):
    return blocks(f, b).mean(axis=(1, 3))


def coarse_state(frame, b, shift=0):
    """Coarse conserved state U (4, ny/b, nx/b) and the Favre velocity fluctuation moments
    tau_ij = <rho dv_i dv_j> / <rho> (3, ...) in PAIRS order, of a loaded frame, in float64.
    dv is v minus the Favre mean of its block, so tau stays positive semi-definite.
    shift: the blocks start shift fine cells to the right of x1min (x is periodic), so
    coarse cell i covers fine cells shift + b i ... shift + b (i + 1) - 1, wrapping."""
    f = lambda k: np.roll(np.asarray(frame[k], np.float64)[0], -shift, axis=-1)  # (1, ny, nx) -> (ny, nx)
    rho = f("dens")
    v = [f("velx"), f("vely")]
    rho_c = block_mean(rho, b)
    m_c = [block_mean(rho * vi, b) for vi in v]
    E_c = block_mean(f("eint") + 0.5 * rho * (v[0]**2 + v[1]**2), b)
    dv = [blocks(vi, b) - (mi / rho_c)[:, None, :, None] for vi, mi in zip(v, m_c)]
    tau = [(blocks(rho, b) * dv[i] * dv[j]).mean(axis=(1, 3)) / rho_c for i, j in PAIRS]
    return np.stack([rho_c, *m_c, E_c]), np.stack(tau)


def k_max(X):
    """(E - m^2 / 2 rho) / rho = <e_int>/<rho> + k_sg of coarse states X (..., 4, ny, nx)."""
    rho, m, E = X[..., 0, :, :], X[..., 1:3, :, :], X[..., 3, :, :]
    return (E - 0.5 * (m**2).sum(-3) / rho) / rho


# ----------------------------------------------------------------------------- dataset

def load_dataset(cache, coarse_frame, every=1, run=RUN):
    """Coarse inputs X (frames, C, ny, nx), targets Y (frames, ...) and times of every
    every-th frame, cached one frame per file in the directory cache (models/stencil.py
    conventions, so an interrupted build resumes).  coarse_frame(frame) -> (x, y)."""
    from vis_athenak import SimulationData
    cache = Path(cache)
    cache.mkdir(parents=True, exist_ok=True)
    run = Path(run)
    sim = SimulationData(str(next(run.glob("*.athinput"))), str(run / "bin"))
    frames = range(0, len(sim), every)
    todo = [i for i in frames if not frame_path(cache, i).exists()]
    if todo:
        print(f"coarse-graining {len(todo)} of {len(frames)} frames of {run.name} into {cache}/")
        for i in tqdm(todo, unit="frame"):
            frame = sim[i]
            frame.load(fields)
            save_frame(cache, i, *coarse_frame(frame), frame.time)
            frame.unload()
    X, Y, t = [], [], []
    for i in frames:
        with np.load(frame_path(cache, i)) as d:
            X.append(d["X"])
            Y.append(d["Y"])
            t.append(float(d["time"]))
    return jnp.asarray(np.stack(X)), jnp.asarray(np.stack(Y)), jnp.array(t)


# ----------------------------------------------------------------------------- features

def pad(x, h):
    """Halo of h cells on (..., ny, nx): periodic in x, edge in y."""
    lead = [(0, 0)] * (x.ndim - 2)
    x = jnp.pad(x, (*lead, (0, 0), (h, h)), mode="wrap")
    return jnp.pad(x, (*lead, (h, h), (0, 0)), mode="edge")


def gradient(f):
    """Central differences (d/dx, d/dy) of f (..., ny, nx) in coarse-cell units, with the
    run's boundaries."""
    p = pad(f, 1)
    return [(p[..., 1:-1, 2:] - p[..., 1:-1, :-2]) / 2,
            (p[..., 2:, 1:-1] - p[..., :-2, 1:-1]) / 2]


def features(X):
    """Coarse conserved states X (frames, 4, ny, nx) -> network inputs (frames, 12, ny, nx),
    in channels order (see the module docstring)."""
    rho = X[:, 0]
    ux, uy = X[:, 1] / rho, X[:, 2] / rho
    log_rho, log_kmax = jnp.log10(rho), jnp.log10(k_max(X))
    du = [gradient(ux), gradient(uy)]  # du[i][j] = d_j u_i
    Su = [(du[i][j] + du[j][i]) / 2 for i, j in PAIRS]
    curl = du[1][0] - du[0][1]
    return jnp.stack([log_rho, ux, uy, log_kmax, *gradient(log_rho), *gradient(log_kmax),
                      *Su, curl], axis=1)


def galilean(w0):
    """Remove the stencil mean of the velocity weights of w0 (k, k, C, O): a uniform shift of
    u (a boost) then drops out of the convolution.  Idempotent."""
    mask = jnp.zeros(w0.shape[2]).at[jnp.array(velocity_channels)].set(1.0)[:, None]
    return w0 - mask * w0.mean(axis=(0, 1), keepdims=True)


# ----------------------------------------------------------------------------- D4 augmentation

# the 8 symmetries of the square: R[i, p[i]] = s[i], identity first
GROUP = [(p, s) for p in itertools.permutations(range(2)) for s in itertools.product((1, -1), repeat=2)]
SIZES = {"scalar": 1, "pseudoscalar": 1, "vector": 2, "sym_tensor": 3}


def det(g):
    p, s = g
    return (-1 if p[0] == 1 else 1) * s[0] * s[1]


def grid(a, g):
    """a'(r) = a(R^T r) on the last two axes (axis -1: x = component 0, -2: y = 1)."""
    p, s = g
    n = a.ndim - 2
    a = jnp.transpose(a, (*range(n), *(n + 1 - p[1 - k] for k in range(2))))
    flips = tuple(n + 1 - i for i in range(2) if s[i] < 0)
    return jnp.flip(a, flips) if flips else a


def channel_map(types, g):
    p, s = g
    index, sign = [], []
    for t in types:
        c0 = len(index)
        if t in ("scalar", "pseudoscalar"):
            index.append(c0)
            sign.append(det(g) if t == "pseudoscalar" else 1)
        elif t == "vector":
            index += [c0 + p[i] for i in range(2)]
            sign += [s[i] for i in range(2)]
        elif t == "sym_tensor":
            for i, j in PAIRS:
                index.append(c0 + PAIRS.index(tuple(sorted((p[i], p[j])))))
                sign.append(s[i] * s[j])
        else:
            raise ValueError(f"unknown field type {t!r}")
    return index, sign


def transform(a, types, g, channel_axis=-3):
    """Apply g to a stack a, channels tagged with types on channel_axis, cells on the last
    two axes; types None: a is one bare scalar field."""
    a = jnp.asarray(a)
    if types is not None:
        index, sign = channel_map(types, g)
        shape = [1] * a.ndim
        shape[channel_axis] = len(sign)
        a = jnp.take(a, jnp.array(index), axis=channel_axis) \
            * jnp.array(sign, dtype=a.dtype).reshape(shape)
    return grid(a, g)


def channel_groups(types):
    groups, c = [], 0
    for t in types:
        groups.append(list(range(c, c + SIZES[t])))
        c += SIZES[t]
    return groups


# ----------------------------------------------------------------------------- network

def init_params(key, n_in, stencil, hidden, n_out):
    """Stencil conv (stencil^2 x n_in -> hidden[0]) then pointwise dense layers -> n_out."""
    sizes = [n_in * stencil**2, *hidden, n_out]
    params = []
    for k, (m, n) in zip(jax.random.split(key, len(sizes) - 1), zip(sizes[:-1], sizes[1:])):
        params.append({"w": jax.random.normal(k, (m, n)) * jnp.sqrt(2.0 / m), "b": jnp.zeros(n)})
    params[0]["w"] = params[0]["w"].reshape(stencil, stencil, n_in, hidden[0])  # HWIO
    return params


def stencil_conv(x, w0):
    """VALID 2D convolution of (B, C, H, W) with HWIO weights (k, k, C, O) -> (B, H-k+1, W-k+1, O)."""
    k = w0.shape[0]
    ny, nx = (s - k + 1 for s in x.shape[2:])
    xt = jnp.moveaxis(x, 1, -1)
    cols = jnp.concatenate([xt[:, a:a + ny, c:c + nx] for a in range(k) for c in range(k)], axis=-1)
    return cols @ w0.reshape(-1, w0.shape[-1])


def apply(params, x):
    """(B, C, ny + 2h, nx + 2h) normalised padded inputs -> (B, ny, nx, n_out).  The stencil
    weights are projected (galilean), so the output is invariant under a uniform u shift."""
    z = jax.nn.gelu(stencil_conv(x, galilean(params[0]["w"])) + params[0]["b"])
    for layer in params[1:-1]:
        z = jax.nn.gelu(z @ layer["w"] + layer["b"])
    return z @ params[-1]["w"] + params[-1]["b"]


def standardise(Xtr, types):
    """Per-channel mean / std (C, 1, 1) of the training inputs; the components of a vector or
    tensor share one scale and are not shifted (so rotations commute with normalisation),
    and a pseudoscalar is not shifted either (it changes sign under reflections)."""
    x_mean = jnp.mean(Xtr, axis=(0, 2, 3))[:, None, None]
    x_std = jnp.std(Xtr, axis=(0, 2, 3))[:, None, None]
    for t, group in zip(types, channel_groups(types)):
        if t != "scalar":
            group = jnp.array(group)
            x_mean = x_mean.at[group].set(0.0)
            x_std = x_std.at[group].set(jnp.sqrt(jnp.mean(Xtr[:, group]**2)))
    return x_mean, x_std + 1e-8


# ----------------------------------------------------------------------------- training

def fit(params, loss, parts, Xtr, Ytr, Xva, Yva, key, args, in_types, out_types):
    """AdamW with warmup-cosine schedule and global-norm clipping; with args.augment every
    step applies a random element of D4 to the batch.  X are padded frames.  Validation
    every args.log_every epochs: val (as is) and val_rot (mean over the 8 images).
    Same history layout as models/stencil.fit."""
    loss = weighted(loss, args.weighting)
    steps_per_epoch = max(1, len(Xtr) // args.batch)
    warmup = min(10, max(1, args.epochs // 10))  # epochs
    schedule = optax.warmup_cosine_decay_schedule(0.0, args.lr, warmup * steps_per_epoch,
                                                  args.epochs * steps_per_epoch)
    optimizer = optax.chain(optax.clip_by_global_norm(1.0),
                            optax.adamw(schedule, weight_decay=args.weight_decay))
    opt_state = optimizer.init(params)
    step = make_step(optimizer, loss)
    val_loss = jax.jit(loss)
    rotated = lambda g, x, y: (transform(x, in_types, g), transform(y, out_types, g))

    history = {"epoch": [], "train": [], "val_epoch": [], "val": [], "val_rot": [], "time": [],
               **{f"{s}_{k}": [] for s in ("train", "val") for k in parts}}
    t0 = time.perf_counter()
    for epoch in tqdm(range(args.epochs), desc="epoch"):
        key, perm_key, g_key = jax.random.split(key, 3)
        perm = jax.random.permutation(perm_key, len(Xtr))
        gs = jax.random.randint(g_key, (steps_per_epoch,), 0, len(GROUP)).tolist()
        losses = []
        for i in range(steps_per_epoch):
            idx = perm[i * args.batch:(i + 1) * args.batch]
            x, y = Xtr[idx], Ytr[idx]
            if args.augment:
                x, y = rotated(GROUP[gs[i]], x, y)
            params, opt_state, total, comps = step(params, opt_state, x, y)
            losses.append((total, *comps))
        losses = jnp.mean(jnp.array(losses), axis=0).tolist()
        history["epoch"].append(epoch)
        history["train"].append(losses[0])
        for k, v in zip(parts, losses[1:]):
            history[f"train_{k}"].append(v)
        history["time"].append(time.perf_counter() - t0)
        if epoch % args.log_every and epoch != args.epochs - 1:
            continue
        total, comps = val_loss(params, Xva, Yva)
        history["val_epoch"].append(epoch)
        history["val"].append(float(total))
        for k, v in zip(parts, comps):
            history[f"val_{k}"].append(float(v))
        history["val_rot"].append(float(jnp.mean(jnp.array(
            [val_loss(params, *rotated(g, Xva, Yva))[0] for g in GROUP]))))
        tqdm.write(f"epoch {epoch:4d}  train {losses[0]:.4e}  val {history['val'][-1]:.4e}  "
                   f"val_rot {history['val_rot'][-1]:.4e}  ("
                   + ", ".join(f"{k} {history[f'val_{k}'][-1]:.3e}" for k in parts) + ")")
    return params, history


def add_training_args(parser, cache, out):
    """Arguments shared by the 2D models; --cache and --out default to names in model_2d/."""
    import argparse
    parser.add_argument("--run", default=str(RUN), help="high-resolution 2D run directory")
    parser.add_argument("--block", type=int, default=B, help="coarse-graining block size")
    parser.add_argument("--every", type=int, default=1, help="use every n-th frame")
    parser.add_argument("--val-every", type=int, default=5, help="every n-th used frame is validation")
    parser.add_argument("--shift-step", type=int, default=1,
                        help="use every n-th x offset of the coarse blocks (1: all b offsets, "
                             "b: offset 0 only); every offset of a validation frame stays in validation")
    parser.add_argument("--stencil", type=int, default=3, help="stencil width in coarse cells (odd)")
    parser.add_argument("--hidden", type=int, nargs="+", default=[64, 64])
    parser.add_argument("--epochs", type=int, default=2000)
    parser.add_argument("--batch", type=int, default=4, help="frames per step")
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--log-every", type=int, default=50)
    parser.add_argument("--weighting", choices=("fixed", "auto"), default="auto")
    parser.add_argument("--augment", action=argparse.BooleanOptionalAction, default=True,
                        help="train on a random D4 image of every batch")
    parser.add_argument("--cache", default=None,
                        help=f"cache directory (default: model_2d/{cache}_<run>_b<block>)")
    parser.add_argument("--out", default=str(HERE / out))
    return lambda a: a.cache or str(HERE / f"{cache}_{Path(a.run).name}_b{a.block}")


def common_meta(args):
    return {"run": args.run, "b": args.block, "stencil": args.stencil, "hidden": args.hidden,
            "every": args.every, "val_every": args.val_every, "cache": args.cache,
            "augment": args.augment, "weighting": args.weighting, "dim": 2,
            "inputs": INPUTS, "shift_step": args.shift_step}


# ----------------------------------------------------------------------------- self-test

def _test():
    close = lambda a, b: bool(jnp.allclose(a, b, atol=1e-5))
    mat = lambda g: jnp.zeros((2, 2)).at[jnp.arange(2), jnp.array(g[0])].set(jnp.array(g[1], float))
    assert len({tuple(mat(g).ravel().tolist()) for g in GROUP}) == 8
    assert all(det(g) == round(float(jnp.linalg.det(mat(g)))) for g in GROUP)
    n = 6
    c = jnp.arange(n) - (n - 1) / 2
    y, x = jnp.meshgrid(c, c, indexing="ij")
    r = jnp.stack([x, y])
    A = jax.random.normal(jax.random.PRNGKey(0), (2, 2))
    u = jnp.einsum("ij,j...->i...", A, r)
    S = A + A.T
    stack = jnp.concatenate([x[None], u, jnp.stack([S[i, j] + (i == j) * x for i, j in PAIRS]),
                             (A[1, 0] - A[0, 1]) * jnp.ones((1, n, n))])
    for g in GROUP:
        R = mat(g)
        out = transform(stack, ["scalar", "vector", "sym_tensor", "pseudoscalar"], g)
        ramp = jnp.einsum("j,j...->...", R[:, 0], r)
        assert close(out[0], ramp)
        assert close(out[1:3], jnp.einsum("ij,j...->i...", R @ A @ R.T, r))
        S2 = R @ S @ R.T
        assert close(out[3:6], jnp.stack([S2[i, j] + (i == j) * ramp for i, j in PAIRS]))
        B2 = R @ A @ R.T  # curl of u = B2 r is B2[1,0] - B2[0,1]
        assert close(out[6], (B2[1, 0] - B2[0, 1]) * jnp.ones((n, n)))
    # features are equivariant under the elements that keep y along y (the others move the
    # edge-padded y boundary onto x)
    X = jax.random.normal(jax.random.PRNGKey(1), (1, 4, 10, 6))
    X = X.at[:, 0].set(jnp.exp(X[:, 0]))  # rho > 0, and E with k_max = exp(.) > 0
    X = X.at[:, 3].set(X[:, 0] * jnp.exp(X[:, 3]) + 0.5 * (X[:, 1]**2 + X[:, 2]**2) / X[:, 0])
    base = ["scalar", "vector", "scalar"]
    err = max(float(jnp.max(jnp.abs(features(transform(X, base, g)) - transform(features(X), in_types, g))))
              for g in GROUP if g[0] == (0, 1))
    assert err < 1e-5, err
    # a boost V changes only the u channels, by V, and leaves the network output unchanged
    V = jnp.array([3.0, -2.0])
    rho, m = X[:, 0], X[:, 1:3]
    Xb = jnp.concatenate([X[:, :1], m + rho[:, None] * V[None, :, None, None],
                          (X[:, 3] + (m * V[None, :, None, None]).sum(1)
                           + 0.5 * rho * (V**2).sum())[:, None]], axis=1)
    F, Fb = features(X), features(Xb)
    shift = jnp.zeros(len(channels)).at[1].set(V[0]).at[2].set(V[1])[None, :, None, None]
    feat_err = float(jnp.max(jnp.abs(Fb - F - shift)))
    params = init_params(jax.random.PRNGKey(2), len(channels), 3, [16, 16], 1)
    out = lambda F: apply(params, pad(F, 1))
    net_err = float(jnp.max(jnp.abs(out(Fb) - out(F))))
    assert feat_err < 1e-3 and net_err < 1e-4, (feat_err, net_err)
    print(f"model_2d.common: D4 transforms pass, feature equivariance error {err:.1e}, "
          f"boost: feature error {feat_err:.1e}, network output change {net_err:.1e}")


if __name__ == "__main__":
    _test()
