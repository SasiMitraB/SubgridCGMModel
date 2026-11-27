"""
E1 of the ML-ILES plan (codebase_notes/ml_iles_2d_plan.md, section 8): short-horizon rollouts
from every validation start dump (x offsets --offsets), k = 1, 2 and 5 dump intervals
(0.08 Myr each), for every scheme of benchmarking/ml_iles_common.py, in float64.  The error of
each scheme against the coarse-grained truth, per term of the training loss:

  |ln rho - ln rho_true|,  |u - u_true|_1 / dv,  |ln k_max - ln k_max_true|   (cell means)

Outputs (in --out):
  e1.json          every number: per k, per scheme, the terms at every dump of the window
  e1_summary.png   per k, the window-mean of each term and of their sum, per scheme
  e1_growth.png    for k = 5, each term against the dump index in the window
and a markdown table on stdout.

  python benchmarking/ml_iles_e1.py --phase1 outputs/ml_iles_<ts>/phase1/theta.pkl \
      --phase2 outputs/ml_iles_<ts>/phase2/theta.pkl --out outputs/ml_iles_<ts>/bench
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from benchmarking.ml_iles_common import (COLORS, LABELS, TERMS, batched_rollouts, load_schemes,
                                         terms_per_dump)
from ML_ILES import coarse


def run(args):
    schemes, S = load_schemes(args.phase1, args.phase2)
    X, _, t = coarse.load_dumps()
    dv = float(S.p.vx_hot - S.p.vx_cold)
    res = {}
    for k in args.k:
        starts = coarse.windows(len(t), k, "val")
        ii = np.repeat(starts, len(args.offsets))
        ss = np.tile(args.offsets, len(starts))
        idx = ii[:, None] + np.arange(1, k + 1)[None]
        U0, Ut = X[ii, ss], X[idx, ss[:, None]]
        t0, tt = t[ii], t[idx]
        res[k] = {}
        for name, (cfg, theta) in schemes.items():
            Us, ts = batched_rollouts(cfg, theta, S, U0, t0, tt, args.n_max)
            if not np.array_equal(ts, tt):
                print(f"warning: {name} k={k}: {np.mean(ts != tt):.1%} of dumps not reached")
            terms = terms_per_dump(Us, Ut, dv)                  # (W, k, 3)
            res[k][name] = {"per_dump": terms.mean(axis=0).tolist(),
                            "window_mean": terms.mean(axis=(0, 1)).tolist(),
                            "n_windows": int(len(ii))}
            print(f"k {k} {name:8s}: " + "  ".join(f"{x:.4e}" for x in terms.mean(axis=(0, 1)))
                  + f"  (sum {terms.mean(axis=(0, 1)).sum():.4e}, {len(ii)} windows)", flush=True)
    return res, list(schemes)


def plots(res, names, out):
    ks = sorted(res)
    fig, axes = plt.subplots(1, len(ks), figsize=(5 * len(ks), 4.2), layout="constrained", squeeze=False)
    width = 0.8 / len(names)
    for ax, k in zip(axes[0], ks):
        for j, name in enumerate(names):
            v = np.array(res[k][name]["window_mean"])
            v = np.append(v, v.sum())
            ax.bar(np.arange(4) + (j - (len(names) - 1) / 2) * width, v, width, color=COLORS[name],
                   label=LABELS[name])
        ax.set(xticks=range(4), xticklabels=[*TERMS, "sum"], yscale="log",
               title=f"k = {k} ({0.08 * k:.2f} Myr), validation windows")
        ax.grid(alpha=0.3, axis="y", which="both")
    axes[0, 0].set_ylabel("mean error over the window")
    axes[0, 0].legend(fontsize=8)
    fig.savefig(out / "e1_summary.png", dpi=140)
    plt.close(fig)
    k = max(ks)
    fig, axes = plt.subplots(1, 3, figsize=(14, 4), layout="constrained")
    for i, ax in enumerate(axes):
        for name in names:
            v = np.array(res[k][name]["per_dump"])[:, i]
            ax.plot(np.arange(1, k + 1), v, "o-", color=COLORS[name], label=LABELS[name])
        ax.set(xlabel="dumps after the start (0.08 Myr each)", title=TERMS[i], yscale="log")
        ax.grid(alpha=0.3, which="both")
    axes[0].set_ylabel("error at the dump")
    axes[0].legend(fontsize=8)
    fig.suptitle(f"error growth over k = {k} windows")
    fig.savefig(out / "e1_growth.png", dpi=140)
    plt.close(fig)
    print(f"saved {out / 'e1_summary.png'}, {out / 'e1_growth.png'}")


def table(res, names):
    print("\n| k | scheme | " + " | ".join(TERMS) + " | sum |\n|---|---|" + "---|" * 4)
    for k in sorted(res):
        for name in names:
            v = res[k][name]["window_mean"]
            print(f"| {k} | {LABELS[name]} | " + " | ".join(f"{x:.4f}" for x in v) + f" | {sum(v):.4f} |")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--phase1", default="")
    parser.add_argument("--phase2", default="")
    parser.add_argument("--k", type=int, nargs="+", default=[1, 2, 5])
    parser.add_argument("--offsets", type=int, nargs="+", default=[0, 8, 16, 24])
    parser.add_argument("--n-max", type=int, default=96)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    res, names = run(args)
    with open(out / "e1.json", "w") as f:
        json.dump({str(k): v for k, v in res.items()}, f, indent=1)
    plots(res, names, out)
    table(res, names)
