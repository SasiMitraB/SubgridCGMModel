"""Restart reader, parameters, units, MeshBlock layout and constants vs what AthenaK
(reference/ref_tasks.cpp) loads from the same restart file."""
from __future__ import annotations

import numpy as np

from athenajax.config import Params, parse_parameter_text
from athenajax.units import Units

from conftest import BF_PERIODIC, BF_REFLECT, BF_USER, assert_bitwise


def test_read_rst(ref, setup):
    rst = setup.rst
    assert_bitwise(rst.u0, ref("loaded_u0")[:, :, :, :], "restart u0")
    assert_bitwise(rst.time, ref.scalar("rst_time"), "restart time")
    assert_bitwise(rst.dt, ref.scalar("rst_dt"), "restart dt")
    assert rst.ncycle == int(ref.scalar("rst_ncycle"))
    assert rst.nmb_total == ref("mesh_lloc").shape[0]
    np.testing.assert_array_equal(rst.lloc, ref("mesh_lloc"))


def test_params(setup):
    p = setup.params
    assert p.integrator == "rk2" and p.nstages == 2
    assert p.gamma == 1.666667 and p.cfl_number == 0.4 and p.tlim == 10.0
    assert p.nscalars == 1 and p.nvar == 6 and p.nghost == 2
    assert (p.ix1_bc, p.ox1_bc, p.ix2_bc, p.ox2_bc) == ("periodic", "periodic", "reflect",
                                                        "user")
    assert p.ism_cooling and p.hrate == 0.0
    # `athena -r` re-reads the floors as printed in the restart header ...
    assert p.dfloor == p.pfloor == p.tfloor == p.sfloor == 1.17549e-38
    # ... while the original run used AthenaK's exact default FLT_MIN
    blocks = parse_parameter_text(setup.rst.params_text, drop_runtime_defaults=True)
    q = Params.from_blocks(blocks)
    assert q.dfloor == q.pfloor == q.tfloor == q.sfloor == float(np.finfo(np.float32).tiny)
    assert q.y0 == q.y1 == 0.5 and q.gamma == p.gamma


def test_units(ref, setup):
    p = setup.params
    u = Units(p.length_cgs, p.mass_cgs, p.time_cgs, p.mu)
    expected = ref("units")
    got = np.array([u.temperature_cgs(), u.n_unit(), u.cooling_unit(), u.heating_unit()])
    assert_bitwise(got, expected, "temp_unit, n_unit, cooling_unit, heating_unit")


def test_mesh(ref, setup):
    m = setup.mesh
    size = ref("mesh_size")   # x1min,x2min,x3min,x1max,x2max,x3max,dx1,dx2,dx3
    bcs = ref("mesh_bcs")     # inner/outer x1, x2, x3
    np.testing.assert_array_equal(m.lloc, ref("mesh_lloc")[:, :2])
    assert_bitwise(m.x1min, size[:, 0], "MeshBlock x1min")
    assert_bitwise(m.x2min, size[:, 1], "MeshBlock x2min")
    assert_bitwise(m.x1max, size[:, 3], "MeshBlock x1max")
    assert_bitwise(m.x2max, size[:, 4], "MeshBlock x2max")
    assert_bitwise(m.dx1, size[:, 6], "MeshBlock dx1")
    assert_bitwise(m.dx2, size[:, 7], "MeshBlock dx2")
    np.testing.assert_array_equal(m.inner_x2_reflect, bcs[:, 2] == BF_REFLECT)
    np.testing.assert_array_equal(m.outer_x2_reflect, bcs[:, 3] == BF_REFLECT)
    np.testing.assert_array_equal(m.inner_x2_user, bcs[:, 2] == BF_USER)
    np.testing.assert_array_equal(m.outer_x2_user, bcs[:, 3] == BF_USER)
    # periodic x1: only blocks on the mesh edge carry the periodic flag
    lx1 = m.lloc[:, 0]
    assert np.all((bcs[:, 0] == BF_PERIODIC) == (lx1 == 0))
    assert np.all((bcs[:, 1] == BF_PERIODIC) == (lx1 == m.nmbx1 - 1))
    assert setup.rst.u0.shape == (m.nmb, setup.params.nvar, m.nj, m.ni)


def test_consts(ref, setup):
    c, m = setup.consts, setup.mesh
    assert_bitwise(c.dx1, m.dx1, "consts dx1")
    assert_bitwise(c.dx2, m.dx2, "consts dx2")
    units = ref("units")
    assert_bitwise(c.temp_unit, units[0], "consts temp_unit")
    assert_bitwise(c.cooling_unit, units[2], "consts cooling_unit")
    assert_bitwise(c.heating_unit, units[3], "consts heating_unit")
    assert_bitwise(c.gam0, [0.0, 0.5], "rk2 gam0")
    assert_bitwise(c.gam1, [1.0, 0.5], "rk2 gam1")
    assert_bitwise(c.beta, [1.0, 0.5], "rk2 beta")
