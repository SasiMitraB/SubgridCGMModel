"""
The "AthenaK PLM (no subgrid)" scheme of E2 (benchmarking/ml_iles_e2.py) run with the real
AthenaK binary and with the AthenaJAX driver, compared with each other and with the E2 run.

The E2 scheme is the ML_ILES solver with Config("plm", False, "athenak"): AthenaJAX kernels,
but each rollout clips its last step to land exactly on every dump time. AthenaK (and the
AthenaJAX driver, which mirrors Driver::Execute) never clip: their outputs land on the first
cycle past each output time. This script:

  1. writes the coarse-grained dump i0 (E2's start, offsets --offsets) as KHCONSIC ICs
     (data/make_coarse_ic.py format; nscalars = 0, m_z = 0)
  2. runs builds/kh2d_gpu/src/athena (--fmad=false) on the 16x32 mesh, one MeshBlock,
     nghost = 3, from the IC at t0 to 10 Myr, restart files every 0.08 Myr
  3. replays every run with athenajax.Solver from its first restart file and checks the
     state, time and dt at every later restart file bit for bit
  4. compares the AthenaK states with the E2 PLM states and the coarse-grained truth at the
     dump times (each restart file is matched to the nearest dump; the time offsets are
     reported), with E2's cell-wise error terms and its summary statistics

Outputs in --out (default <bench>/e2_t2.5/athenak_bin): the runs, compare.json and
athenak_vs_e2.png.

  python benchmarking/athenak_vs_athenajax_e2.py --bench outputs/ml_iles_<ts>/bench/e2_t2.5
"""

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import athenajax  # noqa: E402
from athenajax.mesh import blocks_to_global  # noqa: E402
from athenajax.rst import read_rst  # noqa: E402
from benchmarking.ml_iles_common import load_schemes, terms_per_dump, diagnostics, TERMS  # noqa: E402
from benchmarking import ml_iles_e2 as e2  # noqa: E402
from data.make_coarse_ic import write_ic  # noqa: E402
from ML_ILES import coarse  # noqa: E402

ATHENA = ROOT / "builds/kh2d_gpu/src/athena"


def athinput(t0, ic):
    """kh2d_cool.athinput on the coarse 16x32 mesh started from the IC file."""
    s = coarse.ATHINPUT.read_text()

    def setv(block, key, val):
        nonlocal s
        pat = re.compile(rf"(<{block}>.*?\n){key}(\s*)=\s*\S+", re.S)
        if pat.search(s):
            s = pat.sub(lambda m: f"{m.group(1)}{key}{m.group(2)}= {val}", s, count=1)
        else:
            s = s.replace(f"<{block}>\n", f"<{block}>\n{key} = {val}\n", 1)

    for blk, k, v in (("mesh", "nx1", coarse.NX1), ("mesh", "nx2", coarse.NX2),
                      ("mesh", "nghost", coarse.NG), ("meshblock", "nx1", coarse.NX1),
                      ("meshblock", "nx2", coarse.NX2), ("hydro", "nscalars", 0),
                      ("time", "start_time", repr(float(t0))), ("problem", "ic_file", ic),
                      ("output3", "dt", 0.08)):
        setv(blk, k, v)
    return re.sub(r"<output2>.*?(?=<output3>)", "", s, count=1, flags=re.S)   # no hydro_w dumps


def run_athenak(U4, t0, d):
    d.mkdir(parents=True, exist_ok=True)
    U = np.stack([U4[0], U4[1], U4[2], np.zeros_like(U4[0]), U4[3]])[:, None]   # (5, 1, ny, nx)
    write_ic(d / "ic.bin", U, t0)
    (d / "kh2d_coarse.athinput").write_text(athinput(t0, str(d / "ic.bin")))
    with open(d / "athena.log", "w") as log:
        subprocess.run([str(ATHENA), "-i", "kh2d_coarse.athinput", "-d", str(d)], cwd=d,
                       stdout=log, stderr=subprocess.STDOUT, check=True)
    return sorted((d / "rst").glob("KH.*.rst"))


def bits(a, b):
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    return int((a.view(np.int64) != b.view(np.int64)).sum())


def replay(files):
    """AthenaJAX driver from the first restart file; per later file (bit-identical?, the
    number of differing u0 values, max rel diff)."""
    solver, state = athenajax.Solver.from_rst(files[0])
    out = []
    for f in files[1:]:
        tg = read_rst(f)
        state = solver.run_until_cycle(state, tg.ncycle - 1)
        dt_bad = bits(state.dt, tg.dt)
        state = solver.cycle(state)
        if tg.time >= solver.params.tlim:
            dt_bad = bits(state.dt, tg.dt)
        u = np.asarray(state.u0)
        nb = bits(u, tg.u0)
        rel = float(np.max(np.abs(u - tg.u0) / np.maximum(np.abs(tg.u0), 1e-300)))
        out.append({"file": f.name, "time": tg.time, "ncycle": tg.ncycle, "u0_bits": nb,
                    "time_bits": bits(state.time, tg.time), "dt_bits": dt_bad, "max_rel": rel})
    return solver.mesh, out


def u4(rst, mesh):
    g = blocks_to_global(rst.u0, mesh)
    return np.stack([g[0], g[1], g[2], g[4]])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bench", required=True, help="the E2 output directory (e2.json, states.npz)")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    bench = Path(args.bench)
    out = (Path(args.out) if args.out else bench / "athenak_bin").resolve()
    res = json.loads((bench / "e2.json").read_text())
    with np.load(bench / "states.npz") as d:
        truth, plm = d["truth"], d["athenak"]
    offs, i0, t0 = res["offsets"], res["i0"], res["t0"]
    X, _, t_all = coarse.load_dumps()
    t = np.array(res["t"])

    ath = np.full_like(plm, np.nan)
    tmatch = np.full((len(offs), len(t)), np.nan)
    report = {"offsets": offs, "t0": t0, "replay": {}}
    for o, off in enumerate(offs):
        d = out / f"offset_{off:02d}"
        files = run_athenak(X[i0, off], t_all[i0], d)
        mesh, rep = replay(files)
        report["replay"][off] = rep
        nid = sum(r["u0_bits"] == 0 and r["time_bits"] == 0 and r["dt_bits"] == 0 for r in rep)
        print(f"offset {off:2d}: {len(files)} restart files, AthenaJAX driver bit-identical at "
              f"{nid}/{len(rep)} (last: t = {rep[-1]['time']:.4f}, cycle {rep[-1]['ncycle']})", flush=True)
        for f in files[1:]:
            r = read_rst(f)
            n = int(np.argmin(np.abs(t - r.time)))
            if abs(t[n] - r.time) < 0.04 and np.isnan(tmatch[o, n]):
                ath[o, n], tmatch[o, n] = u4(r, mesh), r.time
    ok = np.isfinite(tmatch).all(axis=0)
    dtm = np.abs(tmatch - t[None])[:, ok]
    print(f"{ok.sum()}/{len(t)} dumps matched; |t_AthenaK - t_dump| mean {dtm.mean():.2e}, max {dtm.max():.2e} Myr")

    schemes, S = load_schemes()
    dv = float(S.p.vx_hot - S.p.vx_cold)
    a, p_, tr, tt = ath[:, ok], plm[:, ok], truth[:, ok], t[ok]
    terms = {"AthenaK vs truth": terms_per_dump(a, tr, dv), "E2 PLM vs truth": terms_per_dump(p_, tr, dv),
             "AthenaK vs E2 PLM": terms_per_dump(a, p_, dv)}
    for k, v in terms.items():
        print(f"  {k:18s} terms (mean over dumps, offsets): " + " ".join(f"{x:.3e}" for x in v.mean((0, 1))))
    report["terms"] = {k: v.mean(0).tolist() for k, v in terms.items()}
    report["t"] = tt.tolist()
    report["dt_match"] = {"mean": float(dtm.mean()), "max": float(dtm.max())}

    # E2 summary statistics of the AthenaK states, computed as for every E2 scheme
    cfg, theta = schemes["athenak"]
    rs = {"t": tt.tolist(), "t0": t0, "offsets": offs, "dense0": res["dense0"],
          "truth": {**{k: v.tolist() for k, v in e2.stats(tr, S.p).items()},
                    "cooling": np.array(res["truth"]["cooling"])[:, ok].tolist()},
          "schemes": {}}
    st = {"truth": tr}
    for name, U in (("athenak", p_), ("athenak_bin", a)):
        dg = diagnostics(cfg, theta, S, U.reshape(-1, *U.shape[2:]))
        rs["schemes"][name] = {"cooling": dg["sink"].reshape(*U.shape[:2], -1).sum(-1).tolist(),
                               **{k: v.tolist() for k, v in e2.stats(U, S.p).items()}}
        st[name] = U
    summ = e2.summary(rs, st, S)
    report["summary"] = summ
    cols = ["cooling", "cooling_bias", "dense", "theta", "prof_rho", "prof_u", "prof_k", "Tpdf"]
    print("\n| run | " + " | ".join(cols) + " |\n|---|" + "---|" * len(cols))
    for name, lab in (("athenak", "E2 PLM (ML_ILES solver, dt clipped to dumps)"), ("athenak_bin", "AthenaK binary")):
        print(f"| {lab} | " + " | ".join(f"{summ[name][c]:.3f}" for c in cols) + " |")
    (out / "compare.json").write_text(json.dumps(report, indent=1))

    fig, ax = plt.subplots(2, 3, figsize=(16, 8.5), layout="constrained")
    styles = {"AthenaK vs truth": dict(color="tab:red"), "E2 PLM vs truth": dict(color="tab:red", ls="--"),
              "AthenaK vs E2 PLM": dict(color="k")}
    for i in range(3):
        for k, v in terms.items():
            ax[0, i].plot(tt, v[..., i].mean(0), label=k, **styles[k])
        ax[0, i].set(xlabel="t [Myr]", title=f"cell-wise {TERMS[i]}", yscale="log")
        ax[0, i].grid(alpha=0.3, which="both")
    ax[0, 0].legend(fontsize=8)
    for a_, key, title, log in ((ax[1, 0], "cooling", r"total cooling $\sum L$", True),
                                (ax[1, 1], "dense", r"dense-gas mass $M(\rho > 0.01)$", False),
                                (ax[1, 2], "theta", "momentum thickness [pc]", False)):
        a_.plot(tt, np.array(rs["truth"][key]).mean(0), "k-", lw=2, label="truth")
        a_.plot(tt, np.array(rs["schemes"]["athenak_bin"][key]).mean(0), color="tab:red", label="AthenaK binary")
        a_.plot(tt, np.array(rs["schemes"]["athenak"][key]).mean(0), color="tab:red", ls="--",
                label="E2 PLM (JAX, dt clipped)")
        a_.set(xlabel="t [Myr]", title=title, yscale="log" if log else "linear")
        a_.grid(alpha=0.3, which="both")
    ax[1, 0].legend(fontsize=8)
    fig.suptitle(f"AthenaK binary vs the E2 PLM rollouts from t = {t0:.2f} Myr (mean over x offsets {offs})")
    fig.savefig(out / "athenak_vs_e2.png", dpi=140)
    print(f"saved {out}")


if __name__ == "__main__":
    main()
