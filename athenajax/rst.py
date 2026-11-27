"""Reader for AthenaK restart files (outputs/restart.cpp), hydro-only, single file."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class RestartFile:
    params_text: str          # parameter dump at the head of the file
    nmb_total: int
    root_level: int
    mesh_size: np.ndarray     # RegionSize: x1min,x2min,x3min,x1max,x2max,x3max,dx1,dx2,dx3
    mesh_indcs: np.ndarray    # RegionIndcs (19 ints)
    mb_indcs: np.ndarray
    time: float
    dt: float
    ncycle: int
    lloc: np.ndarray          # (nmb, 4): lx1, lx2, lx3, level
    cost: np.ndarray          # (nmb,) float32
    u0: np.ndarray            # (nmb, nvar, nj, ni) conserved variables incl. ghost zones


def read_rst(path) -> RestartFile:
    """Read a single-file AthenaK restart file with hydro data only."""
    buf = open(path, "rb").read()
    end = buf.index(b"<par_end>")
    end = buf.index(b"\n", end) + 1
    text = buf[:end].decode()
    off = end

    def take(dtype, count=1):
        nonlocal off
        a = np.frombuffer(buf, dtype=dtype, count=count, offset=off)
        off += a.nbytes
        return a

    nmb_total = int(take("<i4")[0])
    root_level = int(take("<i4")[0])
    mesh_size = take("<f8", 9).copy()
    mesh_indcs = take("<i4", 19).copy()
    mb_indcs = take("<i4", 19).copy()
    time = float(take("<f8")[0])
    dt = float(take("<f8")[0])
    ncycle = int(take("<i4")[0])
    lloc = take("<i4", 4 * nmb_total).reshape(nmb_total, 4).copy()
    cost = take("<f4", nmb_total).copy()
    data_size = int(take("<u8")[0])

    ng, nx1, nx2, nx3 = (int(v) for v in mb_indcs[:4])
    ni, nj = nx1 + 2 * ng, (nx2 + 2 * ng) if nx2 > 1 else 1
    nk = (nx3 + 2 * ng) if nx3 > 1 else 1
    if nk != 1:
        raise NotImplementedError("only 2D restart files are supported")
    nvar = data_size // (8 * ni * nj * nk)
    if nvar * 8 * ni * nj * nk != data_size:
        raise ValueError("restart file has non-hydro data; not supported")
    u0 = take("<f8", nmb_total * nvar * nj * ni).reshape(nmb_total, nvar, nj, ni).copy()
    if off != len(buf):
        raise ValueError(f"{len(buf) - off} unread bytes at the end of {path}")
    return RestartFile(params_text=text, nmb_total=nmb_total, root_level=root_level,
                       mesh_size=mesh_size, mesh_indcs=mesh_indcs, mb_indcs=mb_indcs,
                       time=time, dt=dt, ncycle=ncycle, lloc=lloc, cost=cost, u0=u0)
