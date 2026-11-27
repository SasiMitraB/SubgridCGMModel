"""
Benchmark of the 2D cooling-correction model (models/model_2d/cooling_model.py) on the coarse
16x32 cells of the selected frames (default: the held-out validation frames), against the two
coarse cooling terms it corrects:

  hydro  n_c^2 Lcut(T_U)   plain Hydro, E - m^2 / 2 rho all thermal
  ksg    n_c^2 Lcut(T_CG)  with the k_sg split, the true k_sg (T_CG = T_U (1 - f))
  model  n_c^2 Lfull(T_U) exp(z), i.e. the coarse term plus the additive correction C

  --out       four panels: predicted against true log10 L for the model and for the ksg
              coarse term (hexbin, cooling cells); the total cooling sum L per frame
              against time for true / hydro / ksg / model; the relative error of that total
  --anim-out  maps of log10 L on the coarse grid: true, ksg coarse term, model, model - true
  --loss-out  training / validation loss (total, z, lum) against epoch

  python benchmarking/plot_cooling2d_true_vs_pred.py --model outputs/cooling2d_<ts>/cooling_model.pkl
"""

import argparse
import pickle
import sys
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from benchmarking.common import plot_loss
from models.model_2d import common
from models.model_2d.cooling_model import load_dataset, predict_z, rates, scores

SCHEMES = {"hydro": ("plain Hydro: $n_c^2\\Lambda_{cut}(T_U)$", "tab:red"),
           "ksg": ("$k_{sg}$ split: $n_c^2\\Lambda_{cut}(T_{CG})$", "tab:orange"),
           "model": ("model: coarse term $+\\,C$", "tab:blue")}


def load_model_and_split(path, split, shift):
    """The pickled model and its X (frames, 4, ny, nx), Y (frames, 5, ny, nx), t restricted to
    split (by frame, as in training), with the coarse blocks at x offset shift."""
    with open(path, "rb") as fp:
        m = pickle.load(fp)
    X, Y, t = map(np.asarray, load_dataset(m["cache"], m["b"], m["every"], m["run"]))
    val = np.asarray(common.val_mask(len(X), m["val_every"]))
    sel = {"val": val, "train": ~val, "all": np.ones_like(val)}[split] & (t >= m["t_min"])
    return m, X[sel, shift], Y[sel, shift], t[sel]


def plot(r, t, s, title, out, floor_dex=6):
    """The four panels of --out from the rates r (rates()) of every frame."""
    fig, ax = plt.subplots(2, 2, figsize=(11, 9), layout="constrained")
    true = r["true"]
    cools = true > 0
    lt = np.log10(true[cools])
    lo, hi = np.percentile(lt, 0.5), lt.max() + 0.2
    lo = max(lo, hi - floor_dex - 2)
    for a, k in ((ax[0, 0], "model"), (ax[0, 1], "ksg")):
        lp = np.log10(np.maximum(r[k][cools], 10**(lo - 1)))
        a.hexbin(lt, np.clip(lp, lo - 1, hi), gridsize=70, bins="log", cmap="viridis",
                 extent=(lo, hi, lo - 1, hi), mincnt=1)
        a.plot([lo, hi], [lo, hi], "k--", lw=1)
        a.set(xlim=(lo, hi), ylim=(lo - 1, hi), xlabel=r"true $\log_{10} L$ [erg cm$^{-3}$ s$^{-1}$]",
              ylabel=r"predicted $\log_{10} L$", title=SCHEMES[k][0])
    a = ax[0, 0]
    a.text(0.03, 0.97, f"abs err {s['model_abs_err']:.3f}\ntotal err {s['model_total_err']:+.3f}\n"
           f"rmse z (cooling cells) {s['rmse_z_cooling']:.2f}", transform=a.transAxes, va="top",
           bbox=dict(fc="w", alpha=0.8))
    ax[0, 1].text(0.03, 0.97, f"abs err {s['ksg_abs_err']:.3f}\ntotal err {s['ksg_total_err']:+.3f}",
                  transform=ax[0, 1].transAxes, va="top", bbox=dict(fc="w", alpha=0.8))

    tot = {k: v.sum(axis=(1, 2)) for k, v in r.items()}
    a = ax[1, 0]
    a.semilogy(t, tot["true"], "k-", lw=2, label="true $\\langle n^2\\Lambda_{cut}\\rangle$")
    for k, (lab, c) in SCHEMES.items():
        a.semilogy(t, tot[k], "-", color=c, label=lab)
    a.set(xlabel="t [Myr]", ylabel=r"$\sum L$ over coarse cells [erg cm$^{-3}$ s$^{-1}$]",
          title="total cooling")
    a.legend(fontsize=8)
    a = ax[1, 1]
    for k, (lab, c) in SCHEMES.items():
        a.plot(t, tot[k] / tot["true"] - 1, "-", color=c, label=lab)
    a.axhline(0, color="k", lw=0.8)
    a.set(xlabel="t [Myr]", ylabel=r"$\sum L / \sum L_{true} - 1$", title="relative error of the total",
          yscale="symlog")
    a.legend(fontsize=8)
    fig.suptitle(title)
    fig.savefig(out, dpi=130)
    plt.close(fig)
    print(f"saved {out}")


def animate(r, t, out, fps=4, span=8):
    """log10 L maps: true, ksg coarse term, model and model - true, one frame per snapshot."""
    floor = lambda a, lo: np.log10(np.maximum(a, 10**lo))
    vmax = np.log10(r["true"].max()) + 0.3
    vmin = vmax - span
    lt, lk, lm = (floor(r[k], vmin - 1) for k in ("true", "ksg", "model"))
    d = np.where(r["true"] > 0, lm - lt, np.nan)
    dmax = 1.0
    extent = (-5, 5, -10, 10)
    fig, axes = plt.subplots(1, 4, figsize=(13, 7.5), layout="constrained")
    ims = []
    panels = ((lt, dict(vmin=vmin, vmax=vmax, cmap="inferno"), r"true $\log_{10} L$"),
              (lk, dict(vmin=vmin, vmax=vmax, cmap="inferno"), r"$k_{sg}$ split coarse term"),
              (lm, dict(vmin=vmin, vmax=vmax, cmap="inferno"), "model"),
              (d, dict(vmin=-dmax, vmax=dmax, cmap="RdBu_r"), "model - true [dex]"))
    for ax, (data, kw, label) in zip(axes, panels):
        ims.append(ax.imshow(data[0], origin="lower", extent=extent, interpolation="nearest", **kw))
        ax.set(xlabel="x [pc]", title=label)
        plt.colorbar(ims[-1], ax=ax, shrink=0.8)
    axes[0].set_ylabel("y [pc]")
    title = fig.suptitle("")
    ny, nx = lt.shape[1:]

    def update(i):
        for im, (data, _, _) in zip(ims, panels):
            im.set_data(data[i])
        title.set_text(f"t = {t[i]:.2f} Myr   ({ny}x{nx} coarse cells)")
        return ims

    FuncAnimation(fig, update, frames=len(t), blit=False).save(out, fps=fps, dpi=110)
    plt.close(fig)
    print(f"saved {out}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", required=True)
    parser.add_argument("--split", choices=["val", "train", "all"], default="val")
    parser.add_argument("--shift", type=int, default=0,
                        help="x offset of the coarse blocks in fine cells (0: the grid of the 16x32 run)")
    parser.add_argument("--out", default="benchmarking/cooling2d_true_vs_pred.png")
    parser.add_argument("--anim-out", default="", help="coarse-grid map animation (.mp4); empty to skip")
    parser.add_argument("--loss-out", default="", help="loss vs epoch; empty to skip")
    args = parser.parse_args()

    m, X, Y, t = load_model_and_split(args.model, args.split, args.shift)
    z = np.asarray(predict_z(m, X))
    s = scores(z, Y, m["z_floor"])
    print(f"{args.split} (x offset {args.shift}): " + "  ".join(f"{k} {v:.4g}" for k, v in s.items()))
    r = rates(z, Y)
    plot(r, t, s, f"2D cooling, {args.split}: {len(X)} frames, {X.shape[-2]}x{X.shape[-1]} cells "
         f"(b = {m['b']}, x offset {args.shift})", args.out)
    if args.anim_out:
        animate(r, t, args.anim_out)
    if args.loss_out:
        plot_loss(m["history"], [("", "total"), ("_z", r"z: MSE of $z$ (floored)"),
                                 ("_lum", r"lum: $\sum|L_{pred}-L|/\sum L$")], "loss", args.loss_out)
