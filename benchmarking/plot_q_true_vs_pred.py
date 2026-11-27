"""
Benchmark of the subgrid energy flux model trained by models/conserved/Q_model.py on the
coarse cells of the selected frames (default: the held-out validation frames, t >= t_min).
q is shown in units of its scale <rho> k_max^{3/2} (Q_model.q_scale), so the phases share
one axis; f_dir is the model's threshold on f = k_sg / k_max for the direction loss.

  --out       top row: predicted against true log10 |q| / scale over every cell; the cosine
              of the angle between predicted and true q against true f; the mean q_y of each
              frame (the net flux across the layer) against time, predicted and true.
              Bottom row: predicted against true q_x, q_y, q_z / scale (symlog).
  --anim-out  mid-z (x-y) slice of log10 |q| / scale and symlog q_y / scale: true,
              predicted and predicted - true, one frame per snapshot
  --loss-out  training / validation loss (total, mag, dir) against epoch

  python benchmarking/plot_q_true_vs_pred.py --model outputs/q_conserved_<ts>/q_model.pkl
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from matplotlib.colors import LogNorm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from benchmarking.common import load_model_and_split, plot_loss
from models.conserved.Q_model import load_dataset, predict_frames, q_scale, scores

LINTHRESH = 1e-5  # linear range of the symlog axes, in units of <rho> k_max^{3/2}
LOGMAG_MIN = -8   # lower end of the log10 |q| / scale axes


def symlog(x, linthresh=LINTHRESH):
    return np.sign(x) * np.log10(1 + np.abs(x) / linthresh)


def log_mag(q):
    """log10 |q| (..., 3 on axis 1 of a (frames, 3, ...) array), floored at LOGMAG_MIN."""
    return np.log10(np.maximum(np.linalg.norm(q, axis=1), 10.0**LOGMAG_MIN))


def hist_panel(ax, t, p, lims, xlabel, ylabel, nbins=150):
    """2D histogram of p against t on a square box lims, with the 1:1 line, RMSE and r."""
    bins = np.linspace(*lims, nbins + 1)
    *_, im = ax.hist2d(np.clip(t, *lims), np.clip(p, *lims), bins=[bins, bins],
                       norm=LogNorm(), cmap="viridis", rasterized=True)
    ax.plot(lims, lims, "k--", lw=0.8)
    rmse, r = np.sqrt(np.mean((p - t)**2)), np.corrcoef(t, p)[0, 1]
    ax.set(xlabel=xlabel, ylabel=ylabel, xlim=lims, ylim=lims, aspect="equal")
    ax.text(0.03, 0.97, f"RMSE {rmse:.3g}\n$r$ = {r:.3f}", transform=ax.transAxes,
            ha="left", va="top", fontsize=8, bbox=dict(fc="w", ec="none", alpha=0.7))
    return im


def plot(q_t, q_p, f_t, t, s, f_dir, title, out):
    """q_t, q_p (frames, 3, nz, ny, nx) in units of the scale; f_t (frames, nz, ny, nx)."""
    fig, axes = plt.subplots(2, 3, figsize=(19, 12), layout="constrained")

    lt, lp = log_mag(q_t).ravel(), log_mag(q_p).ravel()
    lim = (LOGMAG_MIN, np.ceil(max(lt.max(), lp.max())))
    im = hist_panel(axes[0, 0], lt, lp, lim, r"true $\log_{10}|q|$ / scale",
                    r"predicted $\log_{10}|q|$ / scale")
    axes[0, 0].set_title(f"magnitude: MSE ln|q| {s['mag']:.3f}, "
                         f"RMSE (f > f_dir) {s['rmse_log10_mag_mix']:.3f} dex")
    fig.colorbar(im, ax=axes[0, 0], label="coarse cells", shrink=0.8)

    mt, mp = np.linalg.norm(q_t, axis=1), np.linalg.norm(q_p, axis=1)
    cos = (np.sum(q_t * q_p, axis=1) / np.maximum(mt * mp, 1e-300)).ravel()
    lf = np.log10(np.maximum(f_t, 1e-10)).ravel()
    *_, im = axes[0, 1].hist2d(lf, cos, bins=[np.linspace(lf.min(), 0, 151), np.linspace(-1, 1, 101)],
                               norm=LogNorm(), cmap="viridis", rasterized=True)
    axes[0, 1].axvline(np.log10(f_dir), color="w", ls="--", lw=0.8)
    axes[0, 1].set(xlabel=r"true $\log_{10} f$", ylabel=r"$\cos\angle(q_\mathrm{pred}, q)$",
                   title=f"direction: mean cos (f > f_dir) {s['cos_mix']:.3f}")
    fig.colorbar(im, ax=axes[0, 1], label="coarse cells", shrink=0.8)

    axes[0, 2].plot(t, q_t[:, 1].reshape(len(t), -1).mean(axis=1), "k-", lw=1.4, label="true")
    axes[0, 2].plot(t, q_p[:, 1].reshape(len(t), -1).mean(axis=1), "o-", ms=3, lw=1,
                    label="predicted")
    axes[0, 2].set(xlabel="t [Myr]", ylabel=r"mean $q_y$ / scale per frame",
                   title=f"net flux across the layer; $\\sum|\\Delta q|/\\sum|q|$ = {s['q_rel_err']:.3f}")
    axes[0, 2].legend()
    axes[0, 2].grid(alpha=0.3)

    for c, ax in enumerate(axes[1]):
        st, sp = symlog(q_t[:, c]).ravel(), symlog(q_p[:, c]).ravel()
        v = np.ceil(max(np.abs(st).max(), np.abs(sp).max()))
        im = hist_panel(ax, st, sp, (-v, v), f"true symlog $q_{'xyz'[c]}$ / scale",
                        f"predicted symlog $q_{'xyz'[c]}$ / scale")
        ax.set_title(f"$q_{'xyz'[c]}$ (linear below {LINTHRESH:g})")
        fig.colorbar(im, ax=ax, label="coarse cells", shrink=0.8)

    fig.suptitle(title)
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"saved {out}  (" + ", ".join(f"{k} {v:.4g}" for k, v in s.items()) + ")")


def animate(q_t, q_p, t, out, fps=8):
    """Mid-z slice of log10 |q| / scale and symlog q_y / scale: true, predicted and
    predicted - true, one frame per snapshot."""
    k = q_t.shape[2] // 2
    q_t, q_p = q_t[:, :, k], q_p[:, :, k]
    lt, lp = log_mag(q_t), log_mag(q_p)
    rows = [(r"$\log_{10}|q|$ / scale", lt, lp, "viridis",
             (LOGMAG_MIN, np.ceil(max(lt.max(), lp.max())))),
            (r"symlog $q_y$ / scale", symlog(q_t[:, 1]), symlog(q_p[:, 1]), "RdBu_r", None)]

    fig, axes = plt.subplots(2, 3, figsize=(8, 8.5), layout="constrained", sharex=True, sharey=True)
    ims = []
    for row, (label, tr, pr, cmap, lims) in zip(axes, rows):
        if lims is None:
            v = np.ceil(max(np.abs(tr).max(), np.abs(pr).max()))
            lims = (-v, v)
        d = pr - tr
        dlim = np.nanmax(np.abs(d))
        for ax, data, name, cm, (lo, hi) in zip(row, (tr, pr, d), ("true", "predicted", "predicted $-$ true"),
                                               (cmap, cmap, "RdBu_r"), (lims, lims, (-dlim, dlim))):
            im = ax.imshow(data[0], origin="lower", cmap=cm, vmin=lo, vmax=hi)
            ax.set_title(name)
            ims.append((im, data))
        fig.colorbar(row[1].images[0], ax=row[:2], label=label, shrink=0.8)
        fig.colorbar(row[2].images[0], ax=row[2], label=r"$\Delta$", shrink=0.8)
    for ax in axes[-1]:
        ax.set_xlabel("x [coarse cells]")
    for ax in axes[:, 0]:
        ax.set_ylabel("y [coarse cells]")
    suptitle = fig.suptitle("")

    def update(i):
        for im, data in ims:
            im.set_data(data[i])
        suptitle.set_text(f"z slice {k}, t = {t[i]:.2f}")
        return [im for im, _ in ims] + [suptitle]

    FuncAnimation(fig, update, frames=len(t), blit=False).save(out, fps=fps, dpi=100)
    plt.close(fig)
    print(f"saved {out}  ({len(t)} frames)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", required=True)
    parser.add_argument("--split", choices=["val", "train", "all"], default="val")
    parser.add_argument("--out", default="benchmarking/q_true_vs_pred.png")
    parser.add_argument("--anim-out", default="benchmarking/q_true_vs_pred_slice.mp4",
                        help="mid-z slice animation (.mp4 or .gif); empty string to skip")
    parser.add_argument("--fps", type=int, default=8)
    parser.add_argument("--loss-out", default="benchmarking/q_loss.png",
                        help="training / validation loss vs epoch; empty string to skip")
    args = parser.parse_args()

    m, X, Y, t = load_model_and_split(args.model, load_dataset, args.split)
    q_pred = predict_frames(m, X).astype(np.float64)
    s = scores(q_pred, X, Y, m["mag_floor"], m["f_dir"])
    scale = np.asarray(q_scale(X.astype(np.float64)))[:, None]
    q_t, q_p = Y[:, :3].astype(np.float64) / scale, q_pred / scale
    f_t = Y[:, 3].astype(np.float64)

    plot(q_t, q_p, f_t, t, s, m["f_dir"], f"{args.split}: {len(X)} frames, {f_t.size} cells",
         args.out)
    if args.anim_out:
        animate(q_t, q_p, t, args.anim_out, args.fps)
    if args.loss_out:
        plot_loss(m["history"], [("", "total"), ("_mag", r"mag: MSE of $\ln|q|$"),
                                 ("_dir", r"dir: $1 - \cos\angle(q_\mathrm{pred}, q)$, f-weighted"),
                                 ("_flux", r"flux: $\sum|\Delta q|^2 / \sum|q|^2$")],
                  "loss", args.loss_out)
