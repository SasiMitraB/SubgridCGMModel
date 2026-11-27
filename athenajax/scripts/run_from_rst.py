#!/usr/bin/env python
"""Run AthenaJAX from the first restart file of a 2D_outputs run and compare it with every
later AthenaK restart file, bit for bit.

Usage: python athenajax/scripts/run_from_rst.py [--run kh2d_64x128] [--until 10]
                                                [--plot out.png]
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import athenajax  # noqa: E402
from athenajax.config import IDN  # noqa: E402
from athenajax.mesh import blocks_to_global  # noqa: E402
from athenajax.rst import read_rst  # noqa: E402


def compare(a, b):
    """(identical?, number of differing values, max relative difference)."""
    a, b = np.asarray(a), np.asarray(b)
    bad = a.view(np.int64) != b.view(np.int64)
    rel = np.max(np.abs(a - b) / np.maximum(np.abs(b), 1e-300)) if bad.any() else 0.0
    return not bad.any(), int(bad.sum()), float(rel)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", default="kh2d_64x128", help="directory in 2D_outputs")
    ap.add_argument("--until", type=float, default=10.0, help="last snapshot time [Myr]")
    ap.add_argument("--plot", default=None, help="save a density comparison to this PNG")
    args = ap.parse_args()

    rst_dir = ROOT / "simulation_outputs" / "2D_outputs" / args.run / "rst"
    files = sorted(rst_dir.glob("KH.*.rst"))
    print(f"{args.run}: initial condition {files[0].name}")
    t0 = time.perf_counter()
    solver, state = athenajax.Solver.from_rst(files[0])
    m = solver.mesh
    print(f"  {m.nx1}x{m.nx2} cells, {m.nmb} MeshBlocks of {m.nb1}x{m.nb2}, "
          f"setup {time.perf_counter() - t0:.1f} s")

    print(f"  {'file':12s} {'time':>10s} {'cycle':>7s} {'wall [s]':>9s}  u0 vs AthenaK")
    total_cycles, wall = 0, 0.0
    target = None
    for f in files[1:]:
        target = read_rst(f)
        if target.time > args.until + 1e-9:
            break
        n = target.ncycle - int(state.ncycle)
        t1 = time.perf_counter()
        state = solver.run_until_cycle(state, target.ncycle - 1)
        # restart files written during the run store the dt of the cycle that just ended;
        # the one written by Driver::Finalize at tlim stores the next dt
        dt_ok = compare(state.dt, target.dt)[0]
        state = solver.cycle(state)
        state.u0.block_until_ready()
        if target.time >= solver.params.tlim:
            dt_ok = compare(state.dt, target.dt)[0]
        w = time.perf_counter() - t1
        total_cycles, wall = total_cycles + n, wall + w
        same, nbad, rel = compare(state.u0, target.u0)
        t_ok = compare(state.time, target.time)[0]
        verdict = "bit-identical" if (same and dt_ok and t_ok) else \
            f"DIFFERENT: {nbad} values, max rel {rel:.2e}, time {t_ok}, dt {dt_ok}"
        print(f"  {f.name:12s} {float(state.time):10.6f} {int(state.ncycle):7d} {w:9.2f}  "
              f"{verdict}")
    print(f"  {total_cycles} cycles in {wall:.1f} s "
          f"({total_cycles * m.nx1 * m.nx2 / wall:.3g} zone-cycles/s, incl. compilation)")

    if args.plot and target is not None:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        d_jax = blocks_to_global(np.asarray(state.u0), m)[IDN]
        d_ath = blocks_to_global(target.u0, m)[IDN]
        ext = (-5, 5, -10, 10)
        fig, ax = plt.subplots(1, 3, figsize=(10, 6), constrained_layout=True)
        for a, img, title in ((ax[0], d_ath, "AthenaK (GPU)"), (ax[1], d_jax, "AthenaJAX")):
            im = a.imshow(np.log10(img), origin="lower", extent=ext, cmap="viridis")
            a.set_title(f"{title}\nlog10 density, t = {float(state.time):.3f} Myr")
        fig.colorbar(im, ax=ax[:2], shrink=0.8)
        diff = d_jax - d_ath
        lim = max(np.abs(diff).max(), 1e-300)
        im = ax[2].imshow(diff, origin="lower", extent=ext, cmap="RdBu_r", vmin=-lim, vmax=lim)
        ax[2].set_title(f"difference\nmax |diff| = {np.abs(diff).max():.1e}")
        fig.colorbar(im, ax=ax[2], shrink=0.8)
        for a in ax:
            a.set_xlabel("x [pc]")
        ax[0].set_ylabel("y [pc]")
        fig.savefig(args.plot, dpi=110)
        print(f"  figure: {args.plot}")


if __name__ == "__main__":
    main()
