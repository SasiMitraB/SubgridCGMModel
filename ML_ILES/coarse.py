"""
The coarse problem: AthenaJAX parameters, mesh and constants of a single-MeshBlock 16x32 grid
of the kh2d run, and the coarse-grained dumps of kh2d_512x1024 (b = 32, every x offset) that
the rollouts start from and are compared with.

The coarse-grained dumps are the cache of models/model_2d/cooling_model.py: per frame
X (32 offsets, 4, 32, 16) = coarse (rho, m_x, m_y, E) and Y (32, 5, 32, 16) = log10 L,
log10 n^2 Lfull(T_U), log10 n^2 Lcut(T_U), log10 n^2 Lcut(T_CG), f (true k_sg / k_max), and
the dump time from the header (the first fine cycle past 0.08 n Myr).
"""

import dataclasses
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from athenajax import Params, build_mesh, make_consts  # noqa: E402

RUN = ROOT / "simulation_outputs/2D_outputs/kh2d_512x1024"
ATHINPUT = ROOT / "athinputs/kh2d_cool.athinput"
CACHE = ROOT / "models/model_2d/cooling2d_dataset_kh2d_512x1024_b32"
NX1, NX2, NG = 16, 32, 3
BLOCK = 10          # dumps per split block
VAL_MOD = 4         # blocks with index % VAL_MOD == VAL_MOD - 1 are validation


def setup(nx1=NX1, nx2=NX2, ng=NG):
    """(params, mesh, consts) of the coarse grid: one MeshBlock, nghost = ng, no scalars."""
    p = Params.from_athinput(ATHINPUT)
    p = dataclasses.replace(p, nx1=nx1, nx2=nx2, mb_nx1=nx1, mb_nx2=nx2, nghost=ng, nscalars=0)
    mesh = build_mesh(p, np.zeros((1, 2), dtype=np.int64))
    return p, mesh, make_consts(p, mesh)


def load_dumps(cache=CACHE):
    """X (frames, 32, 4, ny, nx) float64, Y (frames, 32, 5, ny, nx) float64, t (frames)."""
    files = sorted(Path(cache).glob("frame_*.npz"))
    X, Y, t = [], [], []
    for f in files:
        with np.load(f) as d:
            X.append(d["X"])
            Y.append(d["Y"])
            t.append(float(d["time"]))
    return (np.stack(X).astype(np.float64), np.stack(Y).astype(np.float64),
            np.array(t, dtype=np.float64))


def is_val(n_frames):
    """Validation flag per dump: blocks of BLOCK dumps, every VAL_MOD-th block."""
    return (np.arange(n_frames) // BLOCK) % VAL_MOD == VAL_MOD - 1


def windows(n_frames, k, split):
    """Start dumps i whose window i..i+k lies entirely in split ("train" / "val")."""
    val = is_val(n_frames)
    ok = val if split == "val" else ~val
    return np.array([i for i in range(n_frames - k) if ok[i:i + k + 1].all()], dtype=np.int64)
