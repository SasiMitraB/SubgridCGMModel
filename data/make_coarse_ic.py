"""
Initial condition for a coarse AthenaK run from a snapshot of a high-resolution one: the
fine conserved variables block-averaged to the coarse mesh (the finite-volume state a
coarse run would hold, as models/conserved/conserved.py coarse-grains the training data),
written in the KHCONSIC format that kh_radiative_cooling.cpp reads with <problem>/ic_file.

    U_c = < rho, rho v, e_int + rho v^2 / 2, rho s >_block

E_c therefore includes the unresolved kinetic energy rho_c k_sg (E_c - m_c^2 / 2 rho_c =
<e_int> + rho_c k_sg); a subgrid run splits it off again with its predicted k_sg
(SubgridConToPrim), while plain Hydro puts it all into e_int.

File (little endian): char[8] "KHCONSIC", int64 nx1, nx2, nx3, nvar, float64 time,
float64 U[nvar][nx3][nx2][nx1], U in (rho, m1, m2, m3, E, rho s_0, ...) order.

  python data/make_coarse_ic.py <frame> <out.bin>        # frame number of the 256 run
  python data/make_coarse_ic.py --time 2.5 <out.bin>     # the frame nearest a time
      [--run <dir with bin/ and *.athinput>] [--block 16]
"""

import argparse
import struct
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from data.coarse_grain_utils import block_mean
from vis_athenak import SimulationData

RUN = "/data/sasi/simulation_outputs/kh3d_256x1024x256"


def coarse_conserved(frame, b):
    """Block means (nvar, nz/b, ny/b, nx/b) of the fine conserved variables of a loaded
    hydro_w frame, accumulated in float64."""
    f = lambda k: np.asarray(frame[k], dtype=np.float64)
    rho = f("dens")
    v = [f(k) for k in ("velx", "vely", "velz")]
    U = [block_mean(rho, b), *(block_mean(rho * vi, b) for vi in v),
         block_mean(f("eint") + 0.5 * rho * sum(vi * vi for vi in v), b)]
    scalars = sorted(k for k in frame.fields if k.startswith("s_"))
    U += [block_mean(rho * f(s), b) for s in scalars]
    return np.stack(U), scalars


def write_ic(path, U, time):
    nvar, nz, ny, nx = U.shape
    with open(path, "wb") as fp:
        fp.write(b"KHCONSIC")
        fp.write(struct.pack("<4qd", nx, ny, nz, nvar, time))
        fp.write(np.ascontiguousarray(U, dtype="<f8").tobytes())


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("frame", nargs="?", type=int, help="frame index of the run")
    p.add_argument("out", type=Path)
    p.add_argument("--time", type=float, help="use the frame nearest this time instead")
    p.add_argument("--run", default=RUN)
    p.add_argument("--block", type=int, default=16, help="coarse-graining block size")
    a = p.parse_args()
    run = Path(a.run)
    sim = SimulationData(str(next(run.glob("*.athinput"))), str(run / "bin"))
    if a.time is not None:
        i = int(np.argmin([abs(sim[n].time - a.time) for n in range(len(sim))]))
    elif a.frame is not None:
        i = a.frame
    else:
        p.error("give a frame or --time")
    frame = sim[i]
    print(f"{run.name} frame {i} (t = {frame.time:.10g}), block {a.block}")
    frame.load(["dens", "velx", "vely", "velz", "eint"]
               + [k for k in frame.fields if k.startswith("s_")])
    U, scalars = coarse_conserved(frame, a.block)
    write_ic(a.out, U, frame.time)
    names = ["rho", "m1", "m2", "m3", "E"] + [f"rho {s}" for s in scalars]
    print(f"wrote {a.out}: {U.shape[3]}x{U.shape[2]}x{U.shape[1]}, t = {frame.time:.10g}")
    for n, u in zip(names, U):
        print(f"  {n:10s} min {u.min():+.6e}  max {u.max():+.6e}  sum {u.sum():+.10e}")


if __name__ == "__main__":
    main()
