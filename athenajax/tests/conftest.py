"""Shared fixtures of the AthenaJAX test suite.

Reference data come from the C++ programs in athenajax/reference (built against the
AthenaK build builds/kh2d_gpu) and from the AthenaK runs in simulation_outputs/2D_outputs.
They are generated on first use and cached in tests/_refdata (delete it to regenerate;
it is also regenerated when the AthenaK binary or the reference sources change)."""
from __future__ import annotations

import os
import subprocess
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pytest

import athenajax  # noqa: F401  (enables float64)
import jax.numpy as jnp

ROOT = Path(__file__).resolve().parents[2]
REF_DIR = ROOT / "athenajax" / "reference"
REF_BUILD = REF_DIR / "build"
ATHENA = ROOT / "builds" / "kh2d_gpu" / "src" / "athena"
RUNS = ROOT / "simulation_outputs" / "2D_outputs"
DATA = Path(__file__).resolve().parent / "_refdata"

# AthenaK enum class BoundaryFlag (bvals/bvals.hpp)
BF_BLOCK, BF_REFLECT, BF_INFLOW, BF_OUTFLOW, BF_DIODE, BF_USER, BF_PERIODIC = range(7)


# ------------------------------------------------------------------------- comparison
def _ordered(x):
    i = np.ascontiguousarray(x, dtype=np.float64).view(np.int64)
    return np.where(i < 0, np.int64(-0x8000000000000000) - i, i)


def assert_bitwise(actual, expected, what: str = ""):
    """Assert that two float64 arrays are bit-for-bit identical (NaNs must match too)."""
    a = np.asarray(actual, dtype=np.float64)
    e = np.asarray(expected, dtype=np.float64)
    assert a.shape == e.shape, f"{what}: shape {a.shape} != expected {e.shape}"
    ai, ei = a.view(np.int64), e.view(np.int64)
    bad = ai != ei
    if bad.any():
        with np.errstate(over="ignore"):
            ulp = np.abs(_ordered(a) - _ordered(e))
        idx = np.unravel_index(np.flatnonzero(bad)[0], a.shape)
        raise AssertionError(
            f"{what}: {int(bad.sum())} of {a.size} values differ (max {int(ulp[bad].max())} "
            f"ULP); first at {tuple(int(k) for k in idx)}: {a[idx]!r} != {e[idx]!r}")


# ---------------------------------------------------------------------- reference build
def _newest_mtime(paths):
    return max(p.stat().st_mtime for p in paths)


@pytest.fixture(scope="session")
def ref_bins():
    """Build athenajax/reference (ref_kernels, ref_tasks) if missing or stale."""
    if not ATHENA.exists():
        pytest.skip(f"AthenaK build {ATHENA} not found")
    bins = [REF_BUILD / "ref_kernels", REF_BUILD / "ref_tasks"]
    sources = list(REF_DIR.glob("*.cpp")) + list(REF_DIR.glob("*.hpp")) + [ATHENA]
    if not all(b.exists() for b in bins) or \
            min(b.stat().st_mtime for b in bins) < _newest_mtime(sources):
        subprocess.run([str(REF_DIR / "build.sh")], check=True,
                       stdout=subprocess.DEVNULL)
    return {b.name: b for b in bins}


# ------------------------------------------------------------------------ task dumps
@dataclass(frozen=True)
class Case:
    name: str
    run: str          # directory under simulation_outputs/2D_outputs
    rst: str          # restart file name
    ncycles: int

    @property
    def rst_path(self) -> Path:
        return RUNS / self.run / "rst" / self.rst


CASES = [
    Case("8x16_t3", "kh2d_8x16", "KH.00003.rst", 2),      # 1 MeshBlock (self-neighbour)
    Case("16x32_t0", "kh2d_16x32", "KH.00000.rst", 2),    # 2x2 MeshBlocks, initial state
    Case("16x32_t5", "kh2d_16x32", "KH.00005.rst", 2),    # developed mixing layer
    Case("64x128_t5", "kh2d_64x128", "KH.00005.rst", 2),  # 4x4 MeshBlocks
]


class RefData:
    """Arrays written by ref_tasks for one case."""

    def __init__(self, case: Case, path: Path):
        self.case, self.path = case, path

    def __call__(self, name: str) -> np.ndarray:
        return np.load(self.path / f"{name}.npy")

    def scalar(self, name: str) -> float:
        return float(self(name)[0])

    def dt_of_cycle(self, c: int) -> float:
        """Time step used in cycle c."""
        return self.scalar("init_dt") if c == 0 else self.scalar(f"c{c - 1}_dt")

    def time_of_cycle(self, c: int) -> float:
        """Time at the start of cycle c."""
        return self.scalar("rst_time") if c == 0 else self.scalar(f"c{c - 1}_time")


def _ref_data(case: Case, ref_bins) -> RefData:
    if not case.rst_path.exists():
        pytest.skip(f"{case.rst_path} not found")
    out = DATA / case.name
    stamp = out / "stamp"
    key = f"{case.rst_path.stat().st_mtime} {ref_bins['ref_tasks'].stat().st_mtime} " \
          f"{case.ncycles}"
    if not stamp.exists() or stamp.read_text() != key:
        out.mkdir(parents=True, exist_ok=True)
        for f in out.glob("*.npy"):
            f.unlink()
        subprocess.run([str(ref_bins["ref_tasks"]), "-r", str(case.rst_path), "-o", str(out),
                        "-n", str(case.ncycles)], check=True, stdout=subprocess.DEVNULL,
                       stderr=subprocess.DEVNULL)
        stamp.write_text(key)
    return RefData(case, out)


@pytest.fixture(scope="session", params=CASES, ids=[c.name for c in CASES])
def ref(request, ref_bins) -> RefData:
    return _ref_data(request.param, ref_bins)


@dataclass
class Setup:
    params: "athenajax.Params"
    mesh: "athenajax.MeshInfo"
    consts: "athenajax.Consts"
    rst: "athenajax.RestartFile"


@pytest.fixture(scope="session")
def setup(ref) -> Setup:
    """Params, MeshInfo and Consts of a case, built by AthenaJAX from its restart file."""
    rst = athenajax.read_rst(ref.case.rst_path)
    params = athenajax.Params.from_blocks(athenajax.config.parse_parameter_text(
        rst.params_text))
    mesh = athenajax.build_mesh(params, rst.lloc)
    consts = athenajax.make_consts(params, mesh)
    return Setup(params, mesh, consts, rst)


def kernel_consts(gamma: float, dfloor: float, pfloor: float, tfloor: float,
                  sfloor: float):
    """Consts for the point-function tests (only EOS and cooling-curve fields matter)."""
    from athenajax.config import Consts
    z = jnp.float64(0.0)
    vals = {f: z for f in Consts._fields}
    vals.update(gamma=jnp.float64(gamma), dfloor=jnp.float64(dfloor),
                pfloor=jnp.float64(pfloor), tfloor=jnp.float64(tfloor),
                sfloor=jnp.float64(sfloor), inv_ln10=jnp.float64(1.0 / np.log(10.0)),
                gam0=jnp.zeros(1), gam1=jnp.zeros(1), beta=jnp.zeros(1),
                dx1=jnp.ones(1), dx2=jnp.ones(1))
    return Consts(**vals)
