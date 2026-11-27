"""
E2 of the ML-ILES plan (codebase_notes/ml_iles_2d_plan.md, section 8): long rollouts from the
coarse-grained dump nearest --start-time (default 2.5 Myr: dump 31, t = 2.48 Myr, a validation
dump, by when the mixing layer has formed) to the last dump (10 Myr), for every scheme of
benchmarking/ml_iles_common.py and x offsets --offsets of the coarse blocks, in float64, compared
with the coarse-grained truth at every dump.  Starting from a formed layer separates the
statistics and profiles of a developed mixing layer (what this benchmark measures) from the
onset of the instability (a start at t = 0, --start-time 0).  The later truth overlaps the
training data, so this tests long-horizon behaviour and statistics, not generalisation.

Diagnostics, all computed identically on the scheme's and the truth's coarse states:
  * the training-loss terms at every dump (cell-wise error growth)
  * total cooling: the rate the scheme applies (cooling model / AthenaK's Lcut) against the
    true <n^2 Lcut> of the fine data, summed over the coarse cells
  * dense-gas mass M(rho > rho_*), rho_* = sqrt(rho_cold rho_hot) = 0.01 (per unit depth)
  * momentum thickness of the shear layer, theta = dx sum_rows psi (1 - psi),
    psi = (<m_x>/<rho> - v_cold) / dv clipped to [0, 1] (x averages per row)
  * x-averaged profiles over the dumps of the last 5 Myr and the x offsets (mean and +-1 std, one
    figure per quantity): <rho>(y), <m_x>/<rho>(y), <m_y>/<rho>(y), the mass-weighted temperature <rho T>/<rho>(y)
    (after each scheme's k_sg split; the truth's Favre-mean T) and the cooling rate <L>(y)
  * mass-weighted PDF of T_U = T_unit (gamma - 1) k_max over the last 2 Myr
  * learned-PLM weights (phase 1 / 2): mean over cold / mixing / hot cells against time
  * maps of ln rho (offset 0): truth and every scheme

Summary (stdout table, e2.json "summary"), each over the whole rollout:
  cooling      mean over dumps of |ln(sum L / sum L_true)|, and the bias ln(int L dt / int L_true dt)
  dense        growth of the dense-gas mass relative to the true growth since the start
  theta        time-mean momentum thickness / true
  prof_*       time-mean of the profile errors |ln<rho> - ln<rho>_true|, |<u_x> - <u_x>_true| / dv,
               |ln<k_max> - ln<k_max>_true|, each averaged over y (profiles averaged over offsets)
  Tpdf         total-variation distance of the mass-weighted T_U PDF over the last 2 Myr (0..1)
  prof5_*      over the last 5 Myr: time-mean of the y-mean profile errors |ln<rho>|, |<u_x>|, |<u_y>| (pc/Myr),
               |ln T|, |ln <L>| (L floored at 1e-27) against the truth

Outputs in --out/e2_t<start>: e2.json, states.npz (every rollout state, so --replot redraws
the figures without the solver; --add <scheme> runs one more scheme and merges it in), e2_timeseries.png, e2_profile_{rho,ux,uy,T,L}.png, e2_Tpdf.png,
e2_weights.png, e2_maps.mp4.

  python benchmarking/ml_iles_e2.py --phase1 outputs/ml_iles_<ts>/phase1/theta.pkl \
      --phase2 outputs/ml_iles_<ts>/phase2/theta.pkl --out outputs/ml_iles_<ts>/bench
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from benchmarking.ml_iles_common import (COLORS, LABELS, TERMS, batched_rollouts, diagnostics,
                                         load_schemes, terms_per_dump)
from ML_ILES import coarse, recon

DX = 0.625            # coarse cell [pc]
RHO_STAR = 0.01
PHASES = ("cold (T < 2e4 K)", "mixing", "hot (T > 5e5 K)")


def kmax(U):
    return (U[..., 3, :, :] - 0.5 * (U[..., 1, :, :]**2 + U[..., 2, :, :]**2) / U[..., 0, :, :]) / U[..., 0, :, :]


def stats(U, p):
    """Per-state statistics of U (..., 4, ny, nx)."""
    rho = U[..., 0, :, :]
    dense = np.sum(np.where(rho > RHO_STAR, rho, 0.0), axis=(-2, -1)) * DX * DX
    ux = U[..., 1, :, :].mean(-1) / rho.mean(-1)
    dv = p.vx_hot - p.vx_cold
    psi = np.clip((ux - p.vx_cold) / dv, 0.0, 1.0)
    theta = DX * np.sum(psi * (1 - psi), axis=-1)
    return {"dense": dense, "theta": theta}


def run(args, only=None, res=None, states=None):
    """Rollouts of every scheme, or with `only` of those schemes alone, merged into an earlier
    run's res / states."""
    schemes, S = load_schemes(args.phase1, args.phase2)
    if only:
        schemes = {k: schemes[k] for k in only}
    X, Y, t = coarse.load_dumps()
    p = S.p
    dv = float(p.vx_hot - p.vx_cold)
    offs = np.array(args.offsets)
    i0 = int(np.argmin(np.abs(t - args.start_time)))
    print(f"start: dump {i0}, t = {t[i0]:.4f} Myr ({'validation' if coarse.is_val(len(t))[i0] else 'training'} dump)")
    U0, t0 = X[i0, offs], np.full(len(offs), t[i0])
    tt = np.tile(t[i0 + 1:], (len(offs), 1))
    truth = X[i0 + 1:, offs].swapaxes(0, 1)                   # (O, n-1-i0, 4, ny, nx)
    L_true = np.where(np.isfinite(Y[i0 + 1:, offs, 0]), 10**Y[i0 + 1:, offs, 0], 0.0).sum(axis=(-2, -1)).T
    res = {"t": t[i0 + 1:].tolist(), "t0": float(t[i0]), "i0": i0, "offsets": offs.tolist(),
           "dense0": stats(X[i0, offs], p)["dense"].tolist(),
           "truth": {**{k: v.tolist() for k, v in stats(truth, p).items()}, "cooling": L_true.tolist()},
           "schemes": {}} if res is None else res
    states = {"truth": truth} if states is None else states
    for name, (cfg, theta) in schemes.items():
        Us, ts = batched_rollouts(cfg, theta, S, U0, t0, tt, args.n_max)
        reached = float(np.mean(ts == tt))
        for o in np.nonzero(~(ts == tt).all(axis=1))[0]:
            n = int(np.argmax(ts[o] != tt[o]))
            print(f"  {name}: x offset {offs[o]} falls behind from dump {i0 + 1 + n} "
                  f"(t = {tt[o, n]:.2f} Myr reached only {ts[o, n]:.2f})", flush=True)
        entry_reached = (ts == tt).tolist()
        finite = np.isfinite(Us).all(axis=(2, 3, 4))
        terms = terms_per_dump(np.nan_to_num(Us, nan=1.0), truth, dv)
        flat = Us.reshape(-1, *Us.shape[2:])
        d = diagnostics(cfg, theta, S, np.nan_to_num(flat, nan=1.0))
        sink = d["sink"].reshape(*Us.shape[:2], *flat.shape[-2:]).sum(axis=(-2, -1))
        entry = {"terms": terms.tolist(), "reached": reached, "reached_dumps": entry_reached, "finite": finite.tolist(),
                 "cooling": sink.tolist(), **{k: v.tolist() for k, v in stats(Us, p).items()}}
        if "weights" in d:
            entry["weights"] = {n: d["weights"][n].reshape(*Us.shape[:2], 3, 5).tolist()
                                for n in recon.NETS}
        res["schemes"][name] = entry
        states[name] = Us
        print(f"{name:8s}: reached {reached:.3f}, finite {finite.mean():.3f}, final-dump terms "
              + " ".join(f"{x:.3e}" for x in terms[:, -1].mean(0)), flush=True)
    return res, states, S


BINS = np.linspace(3.5, 7.0, 50)


def profiles(u):
    """Offset-averaged x-mean profiles (<rho>, <m_x>/<rho>, <k_max>) of states u (O, 4, ny, nx)."""
    return (u[:, 0].mean(-1).mean(0), (u[:, 1].mean(-1) / u[:, 0].mean(-1)).mean(0),
            kmax(u).mean(-1).mean(0))


def profiles_t(U):
    """profiles() at every dump of U (O, n, 4, ny, nx): three arrays (n, ny)."""
    return tuple(np.stack(a) for a in zip(*(profiles(U[:, n]) for n in range(U.shape[1]))))


def tpdf(u, S):
    """Mass-weighted PDF of log10 T_U over the states u (..., 4, ny, nx)."""
    T = S.cu.T_unit * (S.c.gamma - 1.0) * kmax(u)
    h, _ = np.histogram(np.log10(np.asarray(T)).ravel(), bins=BINS, weights=u[..., 0, :, :].ravel(),
                        density=True)
    return h


def summary(res, states, S):
    """The statistics of the docstring, per scheme."""
    t = np.array(res["t"])
    dv = S.p.vx_hot - S.p.vx_cold
    tr = res["truth"]
    Lt = np.array(tr["cooling"]).mean(0)
    Mt = np.array(tr["dense"]).mean(0)
    M0 = np.mean(res["dense0"])
    tht = np.array(tr["theta"]).mean(0)
    pt = profiles_t(states["truth"])
    late = t >= t[-1] - 2.0
    ht = tpdf(states["truth"][:, late], S)
    out = {}
    for name, e in res["schemes"].items():
        L = np.array(e["cooling"]).mean(0)
        ps = profiles_t(states[name])
        hs = tpdf(states[name][:, late], S)
        out[name] = {
            "cooling": float(np.mean(np.abs(np.log(L / Lt)))),
            "cooling_bias": float(np.log(np.trapezoid(L, t) / np.trapezoid(Lt, t))),
            "dense": float((np.array(e["dense"]).mean(0)[-1] - M0) / (Mt[-1] - M0)),
            "theta": float(np.array(e["theta"]).mean(0).mean() / tht.mean()),
            "prof_rho": float(np.mean(np.abs(np.log(ps[0]) - np.log(pt[0])))),
            "prof_u": float(np.mean(np.abs(ps[1] - pt[1])) / dv),
            "prof_k": float(np.mean(np.abs(np.log(ps[2]) - np.log(pt[2])))),
            "Tpdf": float(0.5 * np.sum(np.abs(hs - ht)) * (BINS[1] - BINS[0])),
        }
    return out


def print_summary(summ):
    cols = [("cooling", "cooling \\|ln\\|"), ("cooling_bias", "cooling bias"), ("dense", "dense growth / true"),
            ("theta", "theta / true"), ("prof_rho", "prof ln rho"), ("prof_u", "prof u_x / dv"),
            ("Tpdf", "T PDF TV"), ("prof5_rho", "last 5 Myr: prof ln rho"),
            ("prof5_ux", "prof u_x"), ("prof5_uy", "prof u_y"), ("prof5_T", "prof ln T"), ("prof5_L", "prof ln L")]
    print("\n| scheme | " + " | ".join(c[1] for c in cols) + " |\n|---|" + "---|" * len(cols))
    for name, v in summ.items():
        print(f"| {LABELS[name]} | " + " | ".join(f"{v[c]:.3f}" if c in v else "-" for c, _ in cols) + " |")


def plot_timeseries(res, out):
    t = np.array(res["t"])
    fig, ax = plt.subplots(2, 3, figsize=(16, 8.5), layout="constrained")
    for i in range(3):
        a = ax[0, i]
        for name, e in res["schemes"].items():
            a.plot(t, np.array(e["terms"])[..., i].mean(0), color=COLORS[name], label=LABELS[name])
        a.set(xlabel="t [Myr]", title=f"cell-wise error {TERMS[i]}", yscale="log")
        a.grid(alpha=0.3, which="both")
    ax[0, 0].legend(fontsize=8)
    for a, key, title, log in ((ax[1, 0], "cooling", r"total cooling $\sum L$ [erg cm$^{-3}$ s$^{-1}$]", True),
                               (ax[1, 1], "dense", r"dense-gas mass $M(\rho > 0.01)$", False),
                               (ax[1, 2], "theta", "momentum thickness [pc]", False)):
        tr = np.array(res["truth"][key])
        a.plot(t, tr.mean(0), "k-", lw=2, label="truth (coarse-grained)")
        for name, e in res["schemes"].items():
            v = np.array(e[key])
            a.plot(t, v.mean(0), color=COLORS[name], label=LABELS[name])
            if v.shape[0] > 1:
                a.fill_between(t, v.min(0), v.max(0), color=COLORS[name], alpha=0.15, lw=0)
        a.set(xlabel="t [Myr]", title=title, yscale="log" if log else "linear")
        a.grid(alpha=0.3, which="both")
    ax[1, 0].legend(fontsize=8)
    fig.suptitle(f"E2: rollouts from the coarse-grained dump at t = {res['t0']:.2f} Myr "
                 f"(mean over x offsets {res['offsets']}; bands: min-max)")
    fig.savefig(out / "e2_timeseries.png", dpi=140)
    plt.close(fig)


L_FLOOR = 1e-27        # erg cm^-3 s^-1: floor of the cooling profiles (rows that do not cool)
PROFILES = (("rho", r"$\langle\rho\rangle$", True),
            ("ux", r"$\langle m_x\rangle / \langle\rho\rangle$", False),
            ("uy", r"$\langle m_y\rangle / \langle\rho\rangle$", False),
            ("T", r"$\langle\rho T\rangle / \langle\rho\rangle$ [K]", True),
            ("L", r"$\langle L\rangle$ [erg cm$^{-3}$ s$^{-1}$]", True))


def late_profiles(states, res, schemes, S, window=5.0):
    """x-averaged row profiles over the dumps of the last `window` Myr, per scheme and the truth:
    {name: {rho, ux, uy, T, L}}, each (offsets, dumps, ny).

      rho  <rho>;   ux, uy  <m_x>/<rho>, <m_y>/<rho> (mass-weighted row velocities);   T  <rho T>/<rho>, the mass-weighted temperature of the
      row, with T the temperature the scheme works with (after its k_sg split; T_U for AthenaK)
      and for the truth the Favre-mean temperature of the fine data (true k_sg);
      L  <L>, the cooling rate the scheme applies / the true <n^2 Lcut> of the fine data."""
    t = np.array(res["t"])
    late = t >= t[-1] - window
    offs = np.array(res["offsets"])
    _, Y, _ = coarse.load_dumps()
    Yl = Y[res["i0"] + 1:][late][:, offs].swapaxes(0, 1)       # (O, nl, 5, ny, nx)
    out = {}
    for name, U in states.items():
        u = U[:, late]
        rho = u[..., 0, :, :]
        if name == "truth":
            T = S.cu.T_unit * (S.c.gamma - 1.0) * kmax(u) * (1.0 - Yl[:, :, 4])
            L = np.where(np.isfinite(Yl[:, :, 0]), 10**Yl[:, :, 0], 0.0)
        else:
            cfg, theta = schemes[name]
            d = diagnostics(cfg, theta, S, u.reshape(-1, *u.shape[2:]))
            T, L = d["T"].reshape(rho.shape), d["sink"].reshape(rho.shape)
        out[name] = {"rho": rho.mean(-1), "ux": u[..., 1, :, :].mean(-1) / rho.mean(-1),
                     "uy": u[..., 2, :, :].mean(-1) / rho.mean(-1),
                     "T": (rho * T).sum(-1) / rho.sum(-1), "L": L.mean(-1)}
    return out, t[late]


def profile_errors(prof):
    """Time-mean over the window of the y-mean profile error against the truth, with the
    profiles averaged over offsets per dump: |ln| for rho, T, L (L floored), |.| / dv-free for ux."""
    tr = prof["truth"]
    f = lambda k, v: np.log(np.maximum(v, L_FLOOR)) if k == "L" else (v if k in ("ux", "uy") else np.log(v))
    return {name: {f"prof5_{k}": float(np.mean(np.abs(f(k, p[k].mean(0)) - f(k, tr[k].mean(0)))))
                   for k in ("rho", "ux", "uy", "T", "L")}
            for name, p in prof.items() if name != "truth"}


def plot_profiles(prof, tl, res, out):
    """One figure per quantity: mean and +-1 std of the row profile over the dumps of the window
    and the x offsets (log quantities in log10, shown as 10^(mean +- std))."""
    y = -10 + DX * (np.arange(32) + 0.5)
    for key, label, log in PROFILES:
        fig, a = plt.subplots(figsize=(7.5, 5), layout="constrained")
        for name, p in prof.items():
            v = p[key].reshape(-1, len(y))                    # (offsets x dumps, ny)
            v = np.log10(np.maximum(v, L_FLOOR)) if key == "L" else (np.log10(v) if log else v)
            m, s = v.mean(0), v.std(0)
            lo, mid, hi = (10**x for x in (m - s, m, m + s)) if log else (m - s, m, m + s)
            c = "k" if name == "truth" else COLORS[name]
            a.plot(y, mid, color=c, lw=2.2 if name == "truth" else 1.5,
                   label="truth (coarse-grained)" if name == "truth" else LABELS[name])
            a.fill_between(y, lo, hi, color=c, alpha=0.12 if name == "truth" else 0.18, lw=0)
        a.set(xlabel="y [pc]", ylabel=label, yscale="log" if log else "linear",
              title=f"mean $\\pm$ 1 std over t = {tl[0]:.1f}-{tl[-1]:.1f} Myr\n"
                    f"(x offsets {res['offsets']}; rollouts from t = {res['t0']:.2f} Myr)")
        if key == "L":
            a.set_ylim(bottom=L_FLOOR)
        a.grid(alpha=0.3, which="both")
        a.legend(fontsize=8)
        fig.savefig(out / f"e2_profile_{key}.png", dpi=140)
        plt.close(fig)


def plot_tpdf(states, res, S, out):
    t = np.array(res["t"])
    fig, a = plt.subplots(figsize=(6, 4.5), layout="constrained")
    late = t >= t[-1] - 2.0
    for name, U in states.items():
        h = tpdf(U[:, late], S)
        kw = dict(color="k", lw=2) if name == "truth" else dict(color=COLORS[name])
        a.step(BINS[:-1], h, where="post", label="truth" if name == "truth" else LABELS[name], **kw)
    a.set(xlabel=r"$\log_{10} T_U$ [K]", ylabel="mass-weighted PDF", yscale="log",
          title=f"coarse-cell temperature, t >= {t[-1] - 2:.0f} Myr")
    a.legend(fontsize=8)
    fig.savefig(out / "e2_Tpdf.png", dpi=140)
    plt.close(fig)


def plot_weights(res, out):
    learned = [n for n, e in res["schemes"].items() if "weights" in e]
    if not learned:
        return
    t = np.array(res["t"])
    fig, ax = plt.subplots(len(learned) * 3, len(recon.NETS), figsize=(4 * len(recon.NETS), 2.6 * 3 * len(learned)),
                           layout="constrained", sharex=True, sharey=True, squeeze=False)
    cols = plt.cm.viridis(np.linspace(0, 0.9, len(recon.CANDIDATES)))
    for a_, name in enumerate(learned):
        for j, net in enumerate(recon.NETS):
            w = np.nanmean(np.array(res["schemes"][name]["weights"][net]), axis=0)   # (n, 3, 5), NaN: no cells
            for ph in range(3):
                a = ax[3 * a_ + ph, j]
                for c, lab in enumerate(recon.CANDIDATES):
                    a.plot(t, w[:, ph, c], color=cols[c], label=lab)
                a.set_title(f"{LABELS[name]}: {net}, {PHASES[ph]}", fontsize=8)
                a.set_ylim(0, 1)
    ax[0, 0].legend(fontsize=7)
    for a in ax[-1]:
        a.set_xlabel("t [Myr]")
    fig.savefig(out / "e2_weights.png", dpi=120)
    plt.close(fig)


def animate(states, res, out, fps=8):
    t = np.array(res["t"])
    names = list(states)
    fig, axes = plt.subplots(1, len(names), figsize=(2.6 * len(names) + 1, 6.5), layout="constrained")
    ims = []
    for a, name in zip(axes, names):
        ims.append(a.imshow(np.log10(states[name][0, 0, 0]), origin="lower", extent=(-5, 5, -10, 10),
                            vmin=-3, vmax=-1, cmap="viridis", interpolation="nearest"))
        a.set_title("truth" if name == "truth" else LABELS[name], fontsize=8)
        a.set_xticks([])
    plt.colorbar(ims[-1], ax=axes, shrink=0.7, label=r"$\log_{10}\rho$")
    title = fig.suptitle("")

    def update(i):
        for im, name in zip(ims, names):
            im.set_data(np.log10(states[name][0, i, 0]))
        title.set_text(f"t = {t[i]:.2f} Myr (x offset {res['offsets'][0]})")
        return ims

    FuncAnimation(fig, update, frames=len(t), blit=False).save(out / "e2_maps.mp4", fps=fps, dpi=100)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--phase1", default="")
    parser.add_argument("--phase2", default="")
    parser.add_argument("--offsets", type=int, nargs="+", default=[0, 8, 16, 24])
    parser.add_argument("--n-max", type=int, default=96)
    parser.add_argument("--start-time", type=float, default=2.5,
                        help="start from the dump nearest this time [Myr] (0: the onset as well)")
    parser.add_argument("--out", required=True)
    parser.add_argument("--replot", action="store_true",
                        help="redraw the figures from e2.json and states.npz of an earlier run")
    parser.add_argument("--add", nargs="+", default=[],
                        help="run only these schemes and merge them into e2.json / states.npz of an earlier run")
    parser.add_argument("--no-anim", action="store_true", help="skip the map animation")
    args = parser.parse_args()
    out = Path(args.out) / f"e2_t{args.start_time:g}"
    out.mkdir(parents=True, exist_ok=True)
    if args.replot:
        with open(out / "e2.json") as f:
            res = json.load(f)
        with np.load(out / "states.npz") as d:
            states = {k: d[k] for k in d.files}
    elif args.add:
        with open(out / "e2.json") as f:
            res = json.load(f)
        with np.load(out / "states.npz") as d:
            states = {k: d[k] for k in d.files}
        res, states, S = run(args, args.add, res, states)
        res["summary"] = summary(res, states, S)
        np.savez_compressed(out / "states.npz", **states)
    else:
        res, states, S = run(args)
        res["summary"] = summary(res, states, S)
        np.savez_compressed(out / "states.npz", **states)
    schemes, S = load_schemes(args.phase1, args.phase2)
    prof, tl = late_profiles(states, res, schemes, S)
    for name, v in profile_errors(prof).items():
        res["summary"][name].update(v)
    with open(out / "e2.json", "w") as f:
        json.dump(res, f)
    print_summary(res["summary"])
    plot_timeseries(res, out)
    plot_profiles(prof, tl, res, out)
    plot_tpdf(states, res, S, out)
    plot_weights(res, out)
    if not args.no_anim:
        animate(states, res, out)
    print(f"saved the E2 outputs in {out}")
