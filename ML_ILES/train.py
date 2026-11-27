"""
Solver-in-the-loop training (codebase_notes/ml_iles_2d_plan.md, section 7.5).

A batch is a set of windows (start dump i, x offset s): the coarse-grained dump i is evolved
by the coarse solver to the times of dumps i+1..i+k and compared with them (loss.state_terms).
The curriculum runs the given horizons k in turn (--k 1 2 5, --steps per horizon), each with
its own cosine learning-rate schedule.

  phase 1: only the learned PLM is trained; the k_sg and cooling networks are frozen
  phase 2: everything is trained (the pretrained networks at --lr-sub), with anchor losses
           that tie the k_sg and cooling networks to their a priori targets on the dumps:

             total = L_roll / L_roll0 + mu_ksg L_ksg / L_ksg0 + mu_cool L_cool / L_cool0

           (each term relative to its value at the start, on a fixed batch)

Precision: float32 by default (the RTX 4000 Ada runs float64 at 1/64 of the float32 rate;
the batch of windows is one vmapped solve, and it stops gaining throughput above ~32
windows), float64 with --precision float64.  Benchmarks run in float64.

Validation: every --val-every steps, the mean rollout loss over the validation windows of
the current horizon (x offsets --val-offsets); the parameters with the best validation loss
at the last horizon are saved.

  python ML_ILES/train.py --phase 1 --out outputs/ml_iles_p1
  python ML_ILES/train.py --phase 2 --init outputs/ml_iles_p1/theta.pkl --out outputs/ml_iles_p2
"""

import argparse
import json
import pickle
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import optax  # noqa: E402

from ML_ILES import coarse, recon, subgrid  # noqa: E402
from ML_ILES import loss as L  # noqa: E402
from ML_ILES import solver as sv  # noqa: E402

KSG = coarse.ROOT / "outputs/ksg2d_20261126_020223/ksg_model.pkl"
COOL = coarse.ROOT / "outputs/cooling2d_20261126_003437/cooling_model.pkl"


def load_theta(args):
    """theta = {recon, ksg, cool} and the network metadata; recon from --init if given."""
    kp, km = subgrid.load_net(args.ksg_model)
    cp, cm = subgrid.load_net(args.cool_model)
    theta = {"recon": recon.init_params(jax.random.PRNGKey(args.seed), tuple(args.hidden)),
             "ksg": kp, "cool": cp}
    if args.init:
        with open(args.init, "rb") as f:
            saved = pickle.load(f)
        for k in args.init_parts:
            theta[k] = jax.tree.map(lambda a: jnp.asarray(a, jnp.float64), saved["theta"][k])
        print(f"initialised {args.init_parts} from {args.init}")
    return theta, km, cm


def save_theta(path, theta, cfg, args, history, extra=None):
    with open(path, "wb") as f:
        pickle.dump({"theta": jax.device_get(theta), "config": cfg.__dict__,
                     "ksg_model": str(args.ksg_model), "cool_model": str(args.cool_model),
                     "args": vars(args), "history": history, **(extra or {})}, f)


class Batcher:
    """Windows of the coarse-grained dumps: (U0, t0, targets, target times, anchor data)."""

    def __init__(self, X, Y, t):
        self.X, self.Y, self.t = X, Y, t

    def get(self, starts, offsets, k):
        i = np.asarray(starts)[:, None] + np.arange(k + 1)[None]        # (B, k+1)
        s = np.asarray(offsets)[:, None]
        Xw, Yw = self.X[i, s], self.Y[i, s]                               # (B, k+1, ...)
        return {"U0": jnp.asarray(Xw[:, 0]), "t0": jnp.asarray(self.t[i[:, 0]]),
                "Ut": jnp.asarray(Xw[:, 1:]), "tt": jnp.asarray(self.t[i[:, 1:]]),
                "Ua": jnp.asarray(Xw.reshape(-1, *Xw.shape[2:])),
                "Ya": jnp.asarray(Yw.reshape(-1, *Yw.shape[2:]))}


def make_losses(S, cfg, dv, n_max):
    def roll(theta, b):
        Us, ts = jax.vmap(lambda U, t0, tt: sv.rollout(U, t0, tt, theta, S, cfg, n_max))(
            b["U0"], b["t0"], b["tt"])
        terms = L.state_terms(Us, b["Ut"], dv)
        reached = jnp.mean(ts == b["tt"])
        return terms, reached

    def anchors(theta, b):
        lk = L.ksg_anchor(theta["ksg"], S.ksg_meta, b["Ua"], b["Ya"][:, 4])
        lc = L.cooling_anchor(theta["cool"], S.cool_meta, b["Ua"], b["Ya"])
        return lk, lc
    return roll, anchors


def train(args):
    X, Y, t = coarse.load_dumps()
    n = len(t)
    p, mesh, c = coarse.setup()
    theta, km, cm = load_theta(args)
    S = sv.Static(p, mesh, c, km, cm)
    cfg = sv.Config("learned", True, "model")
    dv = float(p.vx_hot - p.vx_cold)
    roll, anchors = make_losses(S, cfg, dv, args.n_max)
    batcher = Batcher(X, Y, t)
    rng = np.random.default_rng(args.seed)
    trainable = ["recon"] if args.phase == 1 else ["recon", "ksg", "cool"]
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    history = {"step": [], "k": [], "loss": [], "terms": [], "reached": [], "time": [],
               "val_step": [], "val_k": [], "val": [], "val_terms": [], "anchors": [], "val_anchors": []}
    t_start = time.perf_counter()
    step_global = 0

    # reference values of the phase 2 terms, on a fixed batch at k = 1
    ref = None
    if args.phase == 2:
        st = coarse.windows(n, 1, "train")
        b0 = batcher.get(rng.choice(st, args.batch), rng.integers(0, 32, args.batch), 1)
        terms0, _ = jax.jit(roll)(theta, b0)
        lk0, lc0 = jax.jit(anchors)(theta, b0)
        ref = {"roll": float(jnp.sum(terms0)), "ksg": float(lk0), "cool": float(lc0)}
        print(f"phase 2 reference values: {ref}")

    best = {"val": np.inf, "theta": theta, "step": -1}
    for k, n_steps in zip(args.k, args.steps):
        starts_tr, starts_va = coarse.windows(n, k, "train"), coarse.windows(n, k, "val")
        va_i = np.repeat(starts_va, len(args.val_offsets))
        va_s = np.tile(args.val_offsets, len(starts_va))
        print(f"== k = {k}: {len(starts_tr)} training starts x 32 offsets, {len(va_i)} validation "
              f"windows, {n_steps} steps")

        def objective(tr, fr, b):
            th = {**fr, **tr}
            terms, reached = roll(th, b)
            lr_ = jnp.sum(terms)
            if args.phase == 1:
                return lr_, (terms, reached, jnp.zeros(2))
            lk, lc = anchors(th, b)
            total = (lr_ / ref["roll"] + args.mu_ksg * lk / ref["ksg"]
                     + args.mu_cool * lc / ref["cool"])
            return total, (terms, reached, jnp.stack([lk, lc]))

        sched = lambda lr: optax.cosine_decay_schedule(lr, n_steps, alpha=0.1)
        if args.phase == 1:
            opt = optax.chain(optax.clip_by_global_norm(args.clip), optax.adam(sched(args.lr)))
        else:
            labels = lambda tree: {k_: jax.tree.map(lambda _: "main" if k_ == "recon" else "sub", v)
                                   for k_, v in tree.items()}
            opt = optax.chain(optax.clip_by_global_norm(args.clip), optax.multi_transform(
                {"main": optax.adam(sched(args.lr)), "sub": optax.adam(sched(args.lr_sub))},
                labels))
        tr = {k_: theta[k_] for k_ in trainable}
        fr = {k_: v for k_, v in theta.items() if k_ not in trainable}
        opt_state = opt.init(tr)

        @jax.jit
        def step(tr, opt_state, fr, b):
            (val, aux), g = jax.value_and_grad(objective, has_aux=True)(tr, fr, b)
            upd, opt_state = opt.update(g, opt_state, tr)
            return optax.apply_updates(tr, upd), opt_state, val, aux, optax.global_norm(g)

        @jax.jit
        def evaluate(th, b):
            terms, reached = roll(th, b)
            lk, lc = anchors(th, b)
            return terms, reached, jnp.stack([lk, lc])

        def validate(th):
            res, rch, anc = [], [], []
            for j in range(0, len(va_i), args.batch):
                sl = slice(j, j + args.batch)
                ii, ss = va_i[sl], va_s[sl]
                pad = args.batch - len(ii)                  # keep one compiled batch shape
                b = batcher.get(np.concatenate([ii, ii[:1].repeat(pad)]),
                                np.concatenate([ss, ss[:1].repeat(pad)]), k)
                terms, reached, a = evaluate(th, b)
                res.append(np.asarray(terms) * len(ii))
                rch.append(float(reached) * len(ii))
                anc.append(np.asarray(a) * len(ii))
            return (np.sum(res, axis=0) / len(va_i), sum(rch) / len(va_i),
                    np.sum(anc, axis=0) / len(va_i))

        for it in range(n_steps):
            b = batcher.get(rng.choice(starts_tr, args.batch), rng.integers(0, 32, args.batch), k)
            tr, opt_state, val, (terms, reached, anc), gnorm = step(tr, opt_state, fr, b)
            step_global += 1
            history["step"].append(step_global)
            history["k"].append(k)
            history["loss"].append(float(val))
            history["terms"].append(np.asarray(terms).tolist())
            history["reached"].append(float(reached))
            history["anchors"].append(np.asarray(anc).tolist())
            history["time"].append(time.perf_counter() - t_start)
            if it % args.log_every == 0:
                print(f"step {step_global:5d} k {k}  loss {float(val):.4e}  terms "
                      + " ".join(f"{x:.4e}" for x in np.asarray(terms))
                      + (f"  anchors {np.asarray(anc)[0]:.3e} {np.asarray(anc)[1]:.3e}" if args.phase == 2 else "")
                      + f"  |g| {float(gnorm):.2e}  reached {float(reached):.3f}"
                      + f"  ({time.perf_counter() - t_start:.0f} s)", flush=True)
            if (it + 1) % args.val_every == 0 or it == n_steps - 1:
                th = {**fr, **tr}
                vt, vr, va = validate(th)
                history["val_step"].append(step_global)
                history["val_k"].append(k)
                history["val"].append(float(np.sum(vt)))
                history["val_terms"].append(vt.tolist())
                history["val_anchors"].append(va.tolist())
                print(f"  val k {k}: {np.sum(vt):.4e} (rho {vt[0]:.4e}, u {vt[1]:.4e}, k_max {vt[2]:.4e})"
                      f"  anchors ksg {va[0]:.3e} cool {va[1]:.3e}  reached {vr:.3f}", flush=True)
                if k == args.k[-1] and np.sum(vt) < best["val"]:
                    best = {"val": float(np.sum(vt)), "theta": jax.device_get(th), "step": step_global}
        theta = {**fr, **tr}
        save_theta(out / f"theta_k{k}.pkl", theta, cfg, args, history)

    save_theta(out / "theta.pkl", best["theta"], cfg, args, history,
               {"best_step": best["step"], "best_val": best["val"]})
    with open(out / "history.json", "w") as f:
        json.dump(history, f)
    print(f"saved {out / 'theta.pkl'} (best validation {best['val']:.4e} at step {best['step']})")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--phase", type=int, choices=(1, 2), required=True)
    parser.add_argument("--k", type=int, nargs="+", default=[1, 2, 5], help="horizons, in turn")
    parser.add_argument("--steps", type=int, nargs="+", default=[400, 300, 200],
                        help="training steps per horizon")
    parser.add_argument("--batch", type=int, default=32, help="windows solved in parallel per step")
    parser.add_argument("--lr", type=float, default=1e-3, help="learning rate of the reconstruction")
    parser.add_argument("--lr-sub", type=float, default=1e-4,
                        help="learning rate of the k_sg and cooling networks (phase 2)")
    parser.add_argument("--clip", type=float, default=1.0, help="global-norm gradient clip")
    parser.add_argument("--mu-ksg", type=float, default=1.0, help="weight of the k_sg anchor (phase 2)")
    parser.add_argument("--mu-cool", type=float, default=1.0, help="weight of the cooling anchor (phase 2)")
    parser.add_argument("--hidden", type=int, nargs="+", default=[20, 20, 20])
    parser.add_argument("--n-max", type=int, default=96, help="cycles per dump interval (masked)")
    parser.add_argument("--val-every", type=int, default=50)
    parser.add_argument("--val-offsets", type=int, nargs="+", default=[0, 16])
    parser.add_argument("--log-every", type=int, default=10)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--ksg-model", default=str(KSG))
    parser.add_argument("--cool-model", default=str(COOL))
    parser.add_argument("--init", default="", help="theta.pkl to start from (e.g. phase 1)")
    parser.add_argument("--init-parts", nargs="+", default=["recon"],
                        help="parts of theta taken from --init")
    parser.add_argument("--precision", choices=("float32", "float64"), default="float32",
                        help="training precision (float64 is ~10x slower on this GPU; the "
                             "benchmarks always run in float64)")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    if args.precision == "float32":
        jax.config.update("jax_enable_x64", False)
    if len(args.steps) != len(args.k):
        parser.error("--steps needs one value per --k")
    train(args)
