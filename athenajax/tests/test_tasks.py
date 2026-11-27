"""Every task of the AthenaK hydro task list vs AthenaJAX, bit-for-bit, on the arrays that
reference/ref_tasks.cpp records before and after each task (several cases, cycles and
both RK stages)."""
from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from athenajax import bvals, cooling, driver, eos, fluxes, timestep, update
from athenajax.config import NHYDRO

from conftest import assert_bitwise

NCYCLES = 2
STAGES = [1, 2]


def cycle_stage_ids():
    return [(c, s) for c in range(NCYCLES) for s in STAGES]


CS = pytest.mark.parametrize("c, s", cycle_stage_ids(), ids=lambda v: str(v))


def face_slices(mesh):
    """Index ranges of the faces computed by CalculateFluxes, in the full flux arrays."""
    js, je, is_, ie = mesh.js, mesh.je, mesh.is_, mesh.ie
    return ((Ellipsis, slice(js, je + 1), slice(is_, ie + 2)),
            (Ellipsis, slice(js, je + 2), slice(is_, ie + 1)))


def test_initialize(ref, setup):
    p, m, c = setup.params, setup.mesh, setup.consts
    u0 = ref("loaded_u0")
    st = jax.jit(lambda u0, w0, t, dt, n, c: driver.initialize(u0, w0, t, dt, n, c, p, m))(
        u0, jnp.zeros_like(u0), ref.scalar("rst_time"), ref.scalar("rst_dt"),
        int(ref.scalar("rst_ncycle")), c)
    assert_bitwise(st.u0, ref("init_u0"), "initialize u0")
    assert_bitwise(st.w0, ref("init_w0"), "initialize w0")
    assert_bitwise(st.dt, ref.scalar("init_dt"), "initialize dt")
    assert_bitwise(st.time, ref.scalar("rst_time"), "initialize time")


def test_initial_newdt(ref, setup):
    m, c = setup.mesh, setup.consts
    w0 = ref("init_w0")
    assert_bitwise(jax.jit(timestep.hydro_newdt, static_argnums=2)(w0, c, m),
                   ref.scalar("init_dtnew_hydro"), "Hydro::NewTimeStep at init")
    assert_bitwise(jax.jit(cooling.cooling_newdt, static_argnums=2)(w0, c, m),
                   ref.scalar("init_dtnew_src"), "SourceTerms::NewTimeStep at init")


@CS
def test_fluxes(ref, setup, c, s):
    m, k = setup.mesh, setup.consts
    tag = f"c{c}s{s}_"
    x1f, x2f = jax.jit(fluxes.calculate_fluxes, static_argnums=(2, 3))(
        ref(tag + "w0_start"), k, m, NHYDRO)
    f1, f2 = face_slices(m)
    nvar = setup.params.nvar
    for n in range(nvar):
        assert_bitwise(x1f[:, n], ref(tag + "x1f")[f1][:, n], f"x1 flux n={n}")
        assert_bitwise(x2f[:, n], ref(tag + "x2f")[f2][:, n], f"x2 flux n={n}")


@CS
def test_rk_update(ref, setup, c, s):
    m, k = setup.mesh, setup.consts
    tag = f"c{c}s{s}_"
    f1, f2 = face_slices(m)
    dt = ref.dt_of_cycle(c)

    def f(u0, u1, x1f, x2f, dt, k):
        return update.rk_update(u0, u1, x1f, x2f, k.gam0[s - 1], k.gam1[s - 1],
                                k.beta[s - 1] * dt, k, m)
    u0 = jax.jit(f)(ref(tag + "u0_start"), ref(tag + "u1"), ref(tag + "x1f")[f1],
                    ref(tag + "x2f")[f2], dt, k)
    assert_bitwise(u0, ref(tag + "u0_update"), "RKUpdate u0")


@CS
def test_copy_cons(ref, c, s):
    """CopyCons (rk2): u1 = u0 at stage 1, unchanged at stage 2."""
    tag = f"c{c}s{s}_"
    expected = ref(tag + "u0_start") if s == 1 else ref(f"c{c}s1_u1")
    assert_bitwise(ref(tag + "u1"), expected, "CopyCons u1")


@CS
def test_ism_cooling(ref, setup, c, s):
    m, k = setup.mesh, setup.consts
    tag = f"c{c}s{s}_"
    dt = ref.dt_of_cycle(c)
    u0 = jax.jit(lambda w0, u0, dt, k: cooling.ism_cooling(w0, u0, k.beta[s - 1] * dt, k, m))(
        ref(tag + "w0_start"), ref(tag + "u0_update"), dt, k)
    assert_bitwise(u0, ref(tag + "u0_src"), "ISMCooling u0")


@CS
def test_exchange(ref, setup, c, s):
    tag = f"c{c}s{s}_"
    u0 = jax.jit(bvals.exchange, static_argnums=1)(ref(tag + "u0_src"), setup.mesh)
    assert_bitwise(u0, ref(tag + "u0_exch"), "SendU/RecvU u0")


@CS
def test_physical_bcs(ref, setup, c, s):
    m, k = setup.mesh, setup.consts
    tag = f"c{c}s{s}_"
    u0, w0 = jax.jit(bvals.apply_physical_bcs, static_argnums=(3, 4))(
        ref(tag + "u0_exch"), ref(tag + "w0_start"), k, m, NHYDRO)
    assert_bitwise(u0, ref(tag + "u0_bcs"), "ApplyPhysicalBCs u0")
    assert_bitwise(w0, ref(tag + "w0_bcs"), "ApplyPhysicalBCs w0")


@CS
def test_cons_to_prim(ref, setup, c, s):
    k = setup.consts
    tag = f"c{c}s{s}_"
    u0, w0 = jax.jit(eos.cons_to_prim, static_argnums=3)(
        ref(tag + "u0_bcs"), ref(tag + "w0_bcs"), k, NHYDRO)
    assert_bitwise(u0, ref(tag + "u0_c2p"), "ConToPrim u0")
    assert_bitwise(w0, ref(tag + "w0_c2p"), "ConToPrim w0")


@pytest.mark.parametrize("c", range(NCYCLES))
def test_newdt(ref, setup, c):
    m, k = setup.mesh, setup.consts
    w0 = ref(f"c{c}s{STAGES[-1]}_w0_c2p")
    dth = jax.jit(timestep.hydro_newdt, static_argnums=2)(w0, k, m)
    dts = jax.jit(cooling.cooling_newdt, static_argnums=2)(w0, k, m)
    assert_bitwise(dth, ref.scalar(f"c{c}_dtnew_hydro"), "Hydro::NewTimeStep")
    assert_bitwise(dts, ref.scalar(f"c{c}_dtnew_src"), "SourceTerms::NewTimeStep")
    dt = jax.jit(timestep.mesh_newdt)(ref.dt_of_cycle(c), dth, dts, ref.scalar(f"c{c}_time"), k)
    assert_bitwise(dt, ref.scalar(f"c{c}_dt"), "Mesh::NewTimeStep")


@CS
def test_stage(ref, setup, c, s):
    p, m, k = setup.params, setup.mesh, setup.consts
    tag = f"c{c}s{s}_"
    u1 = ref(f"c{c}s1_u1") if s > 1 else jnp.zeros_like(ref(tag + "u0_start"))
    u0, u1_out, w0 = jax.jit(lambda u0, u1, w0, dt, k: driver.stage(u0, u1, w0, dt, s, k, p, m))(
        ref(tag + "u0_start"), u1, ref(tag + "w0_start"), ref.dt_of_cycle(c), k)
    assert_bitwise(u0, ref(tag + "u0_c2p"), "stage u0")
    assert_bitwise(w0, ref(tag + "w0_c2p"), "stage w0")
    assert_bitwise(u1_out, ref(tag + "u1"), "stage u1")


@pytest.mark.parametrize("c", range(NCYCLES))
def test_cycle(ref, setup, c):
    p, m, k = setup.params, setup.mesh, setup.consts
    s0 = f"c{c}s1_"
    st = driver.State(jnp.asarray(ref(s0 + "u0_start")), jnp.asarray(ref(s0 + "w0_start")),
                      jnp.float64(ref.time_of_cycle(c)), jnp.float64(ref.dt_of_cycle(c)),
                      jnp.int32(int(ref.scalar("rst_ncycle")) + c))
    out = jax.jit(lambda st, k: driver.cycle(st, k, p, m))(st, k)
    last = f"c{c}s{STAGES[-1]}_"
    assert_bitwise(out.u0, ref(last + "u0_c2p"), "cycle u0")
    assert_bitwise(out.w0, ref(last + "w0_c2p"), "cycle w0")
    assert_bitwise(out.time, ref.scalar(f"c{c}_time"), "cycle time")
    assert_bitwise(out.dt, ref.scalar(f"c{c}_dt"), "cycle dt")
    assert int(out.ncycle) == int(ref.scalar(f"c{c}_ncycle"))


def test_run(ref, setup):
    """initialize + run over all recorded cycles."""
    p, m, k = setup.params, setup.mesh, setup.consts
    u0 = ref("loaded_u0")

    def f(u0, t, dt, n, k):
        st = driver.initialize(u0, jnp.zeros_like(u0), t, dt, n, k, p, m)
        return driver.run(st, NCYCLES, k, p, m)
    st = jax.jit(f)(u0, ref.scalar("rst_time"), ref.scalar("rst_dt"),
                    int(ref.scalar("rst_ncycle")), k)
    assert_bitwise(st.u0, ref("final_u0"), "run u0")
    assert_bitwise(st.w0, ref("final_w0"), "run w0")
    assert_bitwise(st.time, ref.scalar(f"c{NCYCLES - 1}_time"), "run time")
