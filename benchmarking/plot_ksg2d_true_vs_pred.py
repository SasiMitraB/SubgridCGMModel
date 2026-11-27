"""
Benchmark of the 2D subgrid kinetic energy model (models/model_2d/ksg_model.py) on the coarse
8x16 cells of the selected frames (default: the held-out validation frames, t >= t_min):

  --out       the three panels of plot_ksg_true_vs_pred.py: predicted against true log10 f;
              the coarse temperature error ln(1 - f_pred) - ln(1 - f) against true f; the
              total subgrid kinetic energy sum <rho> k_sg per frame against time
  --anim-out  maps of log10 f on the coarse grid: true, predicted and predicted - true,
              one frame per snapshot
  --loss-out  training / validation loss (total, trace, temp) against epoch

  python benchmarking/plot_ksg2d_true_vs_pred.py --model outputs/ksg2d_<ts>/ksg_model.pkl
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
from benchmarking.plot_ksg_true_vs_pred import plot
from models.model_2d import common
from models.model_2d.ksg_model import load_dataset, predict, scores


def load_model_and_split(path, split, shift):
    """The pickled model and its X (frames, 4, ny, nx), f, t restricted to split (split by
    frame exactly as in training), with the coarse blocks at x offset shift."""
    with open(path, "rb") as fp:
        m = pickle.load(fp)
    X, Y, t = map(np.asarray, load_dataset(m["cache"], m["b"], m["every"], m["run"]))
    val = np.asarray(common.val_mask(len(X), m["val_every"]))
    sel = {"val": val, "train": ~val, "all": np.ones_like(val)}[split] & (t >= m["t_min"])
    return m, X[sel, shift], Y[sel, shift, 0], t[sel]


def animate(f_true, f_pred, t, out, floor=1e-8, fps=4):
    """True, predicted and predicted - true log10 f on the coarse grid, one frame per snapshot."""
    lt, lp = np.log10(np.maximum(f_true, floor)), np.log10(np.maximum(f_pred, floor))
    vmin, vmax = max(np.percentile(lt, 1), -8), 0.0
    dmax = max(np.percentile(np.abs(lp - lt), 99), 0.1)
    ny, nx = lt.shape[1:]
    extent = (-5, 5, -10, 10)  # the box of the 2D run [pc]
    fig, axes = plt.subplots(1, 3, figsize=(10, 7.5), layout="constrained")
    ims = []
    for ax, data, kw, label in ((axes[0], lt, dict(vmin=vmin, vmax=vmax, cmap="magma"), r"true $\log_{10} f$"),
                                (axes[1], lp, dict(vmin=vmin, vmax=vmax, cmap="magma"), r"predicted $\log_{10} f$"),
                                (axes[2], lp - lt, dict(vmin=-dmax, vmax=dmax, cmap="RdBu_r"), "predicted - true [dex]")):
        ims.append(ax.imshow(data[0], origin="lower", extent=extent, interpolation="nearest", **kw))
        ax.set(xlabel="x [pc]", title=label)
        plt.colorbar(ims[-1], ax=ax, shrink=0.8)
    axes[0].set_ylabel("y [pc]")
    title = fig.suptitle("")

    def update(i):
        for im, data in zip(ims, (lt, lp, lp - lt)):
            im.set_data(data[i])
        title.set_text(f"t = {t[i]:.2f} Myr   ({ny}x{nx} coarse cells)")
        return ims

    FuncAnimation(fig, update, frames=len(t), blit=False).save(out, fps=fps, dpi=120)
    plt.close(fig)
    print(f"saved {out}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", required=True)
    parser.add_argument("--split", choices=["val", "train", "all"], default="val")
    parser.add_argument("--shift", type=int, default=0,
                        help="x offset of the coarse blocks in fine cells (0: the grid of the 8x16 run)")
    parser.add_argument("--out", default="benchmarking/ksg2d_true_vs_pred.png")
    parser.add_argument("--anim-out", default="", help="coarse-grid map animation (.mp4); empty to skip")
    parser.add_argument("--loss-out", default="", help="loss vs epoch; empty to skip")
    args = parser.parse_args()

    m, X, f_true, t = load_model_and_split(args.model, args.split, args.shift)
    f_pred = np.asarray(predict(m, X))
    s = scores(f_pred, X, f_true, m["f_floor"])
    e = X[:, 0] * common.k_max(X.astype(np.float64))
    plot(f_true, f_pred, e * f_true, e * f_pred, t, s,
         f"2D {args.split}: {len(X)} frames, {f_true.size} cells (b = {m['b']}, x offset {args.shift})", args.out, m["f_floor"])
    if args.anim_out:
        animate(f_true, f_pred, t, args.anim_out, m["f_floor"])
    if args.loss_out:
        plot_loss(m["history"], [("", "total"), ("_trace", r"trace: MSE of $\ln f$"),
                                 ("_temp", r"temp: MSE of $\ln(1-f)$")], "loss", args.loss_out)
