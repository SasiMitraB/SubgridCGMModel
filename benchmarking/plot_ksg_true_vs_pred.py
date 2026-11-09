"""
Benchmark of the subgrid kinetic energy model trained by models/conserved/ksg_model.py on the
coarse cells of the selected frames (default: the held-out validation frames, t >= t_min):

  --out       three panels: predicted against true log10 f = log10 k_sg/k_max over every cell;
              the error of the coarse temperature it causes, ln T_pred - ln T = ln(1 - f_pred)
              - ln(1 - f), against true f; and the total subgrid kinetic energy sum <rho> k_sg
              of each frame against time, predicted and true
  --loss-out  training / validation loss (total, trace, temp) against epoch

  python benchmarking/plot_ksg_true_vs_pred.py --model outputs/ksg_conserved_<ts>/ksg_model.pkl
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import jax
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from benchmarking.common import load_model_and_split, plot_loss
from models.conserved import conserved
from models.conserved.ksg_model import load_dataset, predict, scores


def plot(f_true, f_pred, K_true, K_pred, t, s, title, out, floor=1e-8):
    fig, axes = plt.subplots(1, 3, figsize=(19, 5.6), layout="constrained")
    lt, lp = np.log10(np.maximum(f_true, floor)), np.log10(np.maximum(f_pred, floor))
    lim = (np.floor(min(lt.min(), lp.min())), 0.0)
    bins = np.linspace(*lim, 201)
    *_, im = axes[0].hist2d(lt.ravel(), lp.ravel(), bins=[bins, bins], norm=LogNorm(), cmap="viridis")
    axes[0].plot(lim, lim, "k--", lw=0.8)
    axes[0].set(xlabel=r"true $\log_{10} f$", ylabel=r"predicted $\log_{10} f$", aspect="equal",
                title=f"$f = k_{{sg}}/k_{{max}}$: MSE ln f {s['trace']:.4f}, "
                      f"RMSE (f > 1e-3) {s['rmse_log10_f_mix']:.3f} dex")
    plt.colorbar(im, ax=axes[0], label="coarse cells")

    dT = (np.log1p(-f_pred) - np.log1p(-f_true)).ravel()
    lim_T = np.max(np.abs(np.percentile(dT, [0.01, 99.99])))
    *_, im = axes[1].hist2d(lt.ravel(), dT, bins=[bins, np.linspace(-lim_T, lim_T, 201)],
                            norm=LogNorm(), cmap="viridis")
    axes[1].axhline(0, color="k", lw=0.8)
    axes[1].set(xlabel=r"true $\log_{10} f$", ylabel=r"$\ln T_\mathrm{pred} - \ln T$",
                title=f"coarse temperature error: MSE {s['temp']:.2e}")
    plt.colorbar(im, ax=axes[1], label="coarse cells")

    per_frame = lambda K: K.reshape(len(K), -1).sum(axis=1)
    axes[2].plot(t, per_frame(K_true), "k-", lw=1.4, label="true")
    axes[2].plot(t, per_frame(K_pred), "o-", ms=3, lw=1, label="predicted")
    axes[2].set(xlabel="t [Myr]", ylabel=r"$\sum \langle\rho\rangle k_{sg}$ per frame [code units]",
                title=f"total subgrid kinetic energy: {s['ksg_total_err']:+.2%} overall, "
                      f"$\\sum|\\Delta|/\\sum$ = {s['ksg_abs_err']:.3f}")
    axes[2].legend()
    axes[2].grid(alpha=0.3)
    fig.suptitle(title)
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"saved {out}  (" + ", ".join(f"{k} {v:.4g}" for k, v in s.items()) + ")")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", required=True)
    parser.add_argument("--split", choices=["val", "train", "all"], default="val")
    parser.add_argument("--out", default="benchmarking/ksg_true_vs_pred.png")
    parser.add_argument("--loss-out", default="benchmarking/ksg_loss.png",
                        help="training / validation loss vs epoch; empty string to skip")
    parser.add_argument("--backend", choices=["jax", "cpp"], default="jax",
                        help="predict with JAX or with the C++ / Kokkos forward pass "
                             "(athenak/src/subgrid/forward_pass, see benchmarking/cpp_backend.py)")
    args = parser.parse_args()

    m, X, Y, t = load_model_and_split(args.model, load_dataset, args.split)
    f_true = Y[:, 0]
    if args.backend == "cpp":
        from benchmarking.cpp_backend import ksg_predict
        f_pred = ksg_predict(m, args.model, X)[0]
    else:
        f_pred = np.asarray(predict(m, X))
    with jax.enable_x64(True):
        s = scores(f_pred, X, f_true, m["f_floor"])
    e = X[:, 0] * np.asarray(conserved.k_max(X))
    plot(f_true, f_pred, e * f_true, e * f_pred, t, s,
         f"{args.split}: {len(X)} frames, {f_true.size} cells", args.out, m["f_floor"])
    if args.loss_out:
        plot_loss(m["history"], [("", "total"), ("_trace", r"trace: MSE of $\ln f$"),
                                 ("_temp", r"temp: MSE of $\ln(1-f)$")], "loss", args.loss_out)
