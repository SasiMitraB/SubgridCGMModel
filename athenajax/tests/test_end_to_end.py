"""End-to-end checks.

* The task-level reference (ref_tasks) equals a real `athena -r` run, so the per-task
  comparisons in test_tasks.py compare against what AthenaK actually executes.
* AthenaJAX started from restart file KH.00000.rst of the GPU sweep in
  simulation_outputs/2D_outputs reproduces KH.00001.rst (t ~ 1 Myr, hundreds to thousands
  of cycles) bit-for-bit, ghost zones included."""
from __future__ import annotations

import subprocess

import numpy as np
import pytest

import athenajax
from athenajax.rst import read_rst

from conftest import ATHENA, CASES, RUNS, assert_bitwise


def test_reference_matches_athena(ref, tmp_path):
    """ref_tasks after n cycles == `athena -r <rst> time/nlim=n` (final restart file)."""
    case = ref.case
    rst0 = read_rst(case.rst_path)
    subprocess.run([str(ATHENA), "-r", str(case.rst_path), "-d", str(tmp_path),
                    f"time/nlim={rst0.ncycle + case.ncycles}"], check=True, cwd=tmp_path,
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    final = read_rst(sorted((tmp_path / "rst").glob("*.rst"))[-1])
    assert final.ncycle == rst0.ncycle + case.ncycles
    assert_bitwise(final.u0, ref("final_u0"), "athena -r final u0 vs ref_tasks")
    assert_bitwise(final.time, ref.scalar(f"c{case.ncycles - 1}_time"), "final time")


@pytest.mark.parametrize("run", ["kh2d_8x16", "kh2d_16x32", "kh2d_32x64", "kh2d_64x128"])
def test_rst0_to_rst1(run):
    """Continue from KH.00000.rst exactly like the original run and compare KH.00001.rst.
    A restart file stores the dt of the cycle that ended at its time."""
    r0, r1 = RUNS / run / "rst" / "KH.00000.rst", RUNS / run / "rst" / "KH.00001.rst"
    if not r1.exists():
        pytest.skip(f"{r1} not found")
    solver, state = athenajax.Solver.from_rst(r0)
    target = read_rst(r1)
    state = solver.run_until_cycle(state, target.ncycle - 1)
    assert_bitwise(state.dt, target.dt, f"{run}: dt of the last cycle before KH.00001")
    state = solver.cycle(state)
    assert int(state.ncycle) == target.ncycle
    assert_bitwise(state.time, target.time, f"{run}: time at KH.00001")
    assert_bitwise(np.asarray(state.u0), target.u0, f"{run}: u0 at KH.00001")
