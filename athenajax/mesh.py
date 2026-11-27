"""MeshBlock layout of a uniform 2D AthenaK mesh: sizes, grid spacings, boundary flags and
the gather indices of the ghost-zone exchange (static, numpy)."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


def left_edge_x(ith: int, n: int, xmin: float, xmax: float) -> float:
    """LeftEdgeX of coordinates/cell_locations.hpp (host, double)."""
    x = float(ith) / float(n)
    return (x * xmax - x * xmin) - (0.5 * xmax - 0.5 * xmin) + (0.5 * xmin + 0.5 * xmax)


def cell_center_x(ith: int, n: int, xmin: float, xmax: float) -> float:
    """CellCenterX of coordinates/cell_locations.hpp."""
    x = (float(ith) + 0.5) / float(n)
    return (x * xmax - x * xmin) - (0.5 * xmax - 0.5 * xmin) + (0.5 * xmin + 0.5 * xmax)


@dataclass(frozen=True, eq=False)
class MeshInfo:
    """Static description of the MeshBlocks (one MeshBlockPack, uniform mesh, 2D).

    Arrays are indexed by MeshBlock id m (AthenaK gid order). Cell arrays have shape
    (nmb, nvar, nj, ni) with nj = nb2 + 2 ng, ni = nb1 + 2 ng."""
    ng: int
    nx1: int            # mesh cells
    nx2: int
    nb1: int            # MeshBlock active cells
    nb2: int
    nmbx1: int          # MeshBlocks per direction
    nmbx2: int
    lloc: np.ndarray    # (nmb, 2) logical location (lx1, lx2)
    x1min: np.ndarray   # (nmb,) MeshBlock extents (mesh/meshblock.cpp)
    x1max: np.ndarray
    x2min: np.ndarray
    x2max: np.ndarray
    dx1: np.ndarray     # (nmb,)
    dx2: np.ndarray
    inner_x2_reflect: np.ndarray  # (nmb,) bool: mb_bcs(m, inner_x2) == reflect
    outer_x2_reflect: np.ndarray
    inner_x2_user: np.ndarray     # mb_bcs(m, inner_x2) == user
    outer_x2_user: np.ndarray
    exch_index: np.ndarray        # (nmb, nj, ni) int: flat index of the source cell in
                                  # the stacked active cells, -1 if not filled by exchange

    @property
    def nmb(self) -> int:
        return self.lloc.shape[0]

    @property
    def ni(self) -> int:
        return self.nb1 + 2 * self.ng

    @property
    def nj(self) -> int:
        return self.nb2 + 2 * self.ng

    @property
    def is_(self) -> int:
        return self.ng

    @property
    def ie(self) -> int:
        return self.ng + self.nb1 - 1

    @property
    def js(self) -> int:
        return self.ng

    @property
    def je(self) -> int:
        return self.ng + self.nb2 - 1


def _extent(lx: int, nmbx: int, xmin: float, xmax: float) -> tuple[float, float]:
    """MeshBlock extent in one direction (MeshBlock::MeshBlock, mesh/meshblock.cpp)."""
    lo = xmin if lx == 0 else left_edge_x(lx, nmbx, xmin, xmax)
    hi = xmax if lx == nmbx - 1 else left_edge_x(lx + 1, nmbx, xmin, xmax)
    return lo, hi


def build_mesh(params, lloc: np.ndarray) -> MeshInfo:
    """Build the MeshInfo for params. lloc (nmb, >=2) gives the logical location
    (lx1, lx2, ...) of each MeshBlock in gid order, as stored in a restart file."""
    lloc = np.asarray(lloc)[:, :2].astype(np.int64)
    ng, nb1, nb2 = params.nghost, params.mb_nx1, params.mb_nx2
    if params.nx1 % nb1 or params.nx2 % nb2:
        raise ValueError("mesh size must be a multiple of the MeshBlock size")
    nmbx1, nmbx2 = params.nx1 // nb1, params.nx2 // nb2
    if lloc.shape[0] != nmbx1 * nmbx2:
        raise ValueError("only uniform (unrefined) meshes are supported")
    for face, bc in (("ix1", params.ix1_bc), ("ox1", params.ox1_bc)):
        if bc != "periodic":
            raise NotImplementedError(f"{face}_bc = {bc}: only periodic x1 is implemented")
    for face, bc in (("ix2", params.ix2_bc), ("ox2", params.ox2_bc)):
        if bc not in ("reflect", "user"):
            raise NotImplementedError(f"{face}_bc = {bc}: only reflect/user x2 implemented")

    nmb = lloc.shape[0]
    x1 = np.array([_extent(int(l), nmbx1, params.x1min, params.x1max) for l in lloc[:, 0]])
    x2 = np.array([_extent(int(l), nmbx2, params.x2min, params.x2max) for l in lloc[:, 1]])
    # dx = (xmax - xmin)/static_cast<Real>(nx), per MeshBlock
    dx1 = np.array([(hi - lo) / float(nb1) for lo, hi in x1])
    dx2 = np.array([(hi - lo) / float(nb2) for lo, hi in x2])
    bottom, top = lloc[:, 1] == 0, lloc[:, 1] == nmbx2 - 1

    # ghost-zone exchange: source cell of every cell, as a flat index into the stacked
    # active cells (nmb, nb2, nb1); -1 where no neighbour exists (beyond the x2 faces)
    block_of = {(int(a), int(b)): m for m, (a, b) in enumerate(lloc)}
    nj, ni = nb2 + 2 * ng, nb1 + 2 * ng
    jj, ii = np.meshgrid(np.arange(nj), np.arange(ni), indexing="ij")
    exch = np.empty((nmb, nj, ni), dtype=np.int64)
    for m, (lx1, lx2) in enumerate(lloc):
        gj = lx2 * nb2 + (jj - ng)
        gi = (lx1 * nb1 + (ii - ng)) % params.nx1           # periodic in x1
        valid = (gj >= 0) & (gj < params.nx2)
        gjc = np.clip(gj, 0, params.nx2 - 1)
        src = np.vectorize(lambda a, b: block_of[(a, b)])(gi // nb1, gjc // nb2)
        flat = (src * nb2 + gjc % nb2) * nb1 + gi % nb1
        exch[m] = np.where(valid, flat, -1)

    return MeshInfo(
        ng=ng, nx1=params.nx1, nx2=params.nx2, nb1=nb1, nb2=nb2, nmbx1=nmbx1, nmbx2=nmbx2,
        lloc=lloc, x1min=x1[:, 0], x1max=x1[:, 1], x2min=x2[:, 0], x2max=x2[:, 1],
        dx1=dx1, dx2=dx2,
        inner_x2_reflect=bottom & (params.ix2_bc == "reflect"),
        outer_x2_reflect=top & (params.ox2_bc == "reflect"),
        inner_x2_user=bottom & (params.ix2_bc == "user"),
        outer_x2_user=top & (params.ox2_bc == "user"),
        exch_index=exch,
    )


def blocks_to_global(a: np.ndarray, mesh: MeshInfo) -> np.ndarray:
    """Assemble the active cells of per-MeshBlock arrays (nmb, nvar, nj, ni) into a global
    (nvar, nx2, nx1) array."""
    a = np.asarray(a)
    out = np.empty((a.shape[1], mesh.nx2, mesh.nx1), dtype=a.dtype)
    for m, (lx1, lx2) in enumerate(mesh.lloc):
        out[:, lx2 * mesh.nb2:(lx2 + 1) * mesh.nb2, lx1 * mesh.nb1:(lx1 + 1) * mesh.nb1] = \
            a[m, :, mesh.js:mesh.je + 1, mesh.is_:mesh.ie + 1]
    return out
