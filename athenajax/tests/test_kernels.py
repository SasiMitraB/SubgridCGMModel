"""Point functions of AthenaJAX vs AthenaK's inline functions (reference/ref_kernels.cpp),
on random inputs that also exercise limiter ties, shocks, floors and the branch points of
the cooling curve. Everything is compared bit-for-bit."""
from __future__ import annotations

import subprocess

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from athenajax import cooling, eos, mesh as amesh, reconstruct, riemann
from athenajax.config import IVX, IVY

from conftest import DATA, assert_bitwise, kernel_consts

N = 1 << 20
GAMMA = 1.666667   # as in athinputs/kh2d_cool.athinput

# floors: AthenaK's defaults (FLT_MIN) and large ones that trigger every floor branch
FLT_MIN = float(np.finfo(np.float32).tiny)
FLOORS = {
    "default_floors": (FLT_MIN, FLT_MIN, FLT_MIN, FLT_MIN),
    "large_floors": (1.0e-2, 1.0e-1, 5.0e1, 2.0e2),
}


def _inputs(seed: int) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    gm1 = GAMMA - 1.0

    def logu(lo, hi, n=N):
        return 10.0 ** rng.uniform(lo, hi, n)

    # PLM: smooth data with exact ties (dql = 0, dqr = 0, dql = -dqr, both 0)
    q1 = rng.normal(0, 1, N) * logu(-3, 3)
    q0 = q1 + rng.normal(0, 0.1, N) * np.abs(q1)
    q2 = q1 + rng.normal(0, 0.1, N) * np.abs(q1)
    m = rng.random(N)
    q0 = np.where(m < 0.05, q1, q0)
    q2 = np.where((m >= 0.05) & (m < 0.10), q1, q2)
    q2 = np.where((m >= 0.10) & (m < 0.15), 2.0 * q1 - q0, q2)
    q0 = np.where((m >= 0.15) & (m < 0.17), q1, q0)
    q2 = np.where((m >= 0.15) & (m < 0.17), q1, q2)

    # HLLC: KH-like states plus shocks, equal states and near-vacuum states
    def prim():
        d = logu(-4, 0)
        p = logu(-1, 2)
        return np.stack([d, rng.normal(0, 60, N), rng.normal(0, 60, N),
                         rng.normal(0, 5, N), p / gm1])
    wl, wr = prim(), prim()
    k = rng.random(N)
    wr = np.where(k < 0.05, wl, wr)                                      # equal states
    wr[4] = np.where((k >= 0.05) & (k < 0.15), wl[4] * logu(2, 5), wr[4])  # shocks
    wl[1] = np.where((k >= 0.15) & (k < 0.2), 0.0, wl[1])                # exact zeros
    wl[0] = np.where((k >= 0.2) & (k < 0.22), 1.0e-30, wl[0])           # near vacuum

    # C2P: conserved states from random primitives, some below every floor
    w = prim()
    u = np.stack([w[0], w[0] * w[1], w[0] * w[2], w[0] * w[3],
                  w[4] + 0.5 * w[0] * (w[1] ** 2 + w[2] ** 2 + w[3] ** 2)])
    k = rng.random(N)
    u[0] = np.where(k < 0.05, logu(-40, -3), u[0])
    u[4] = np.where((k >= 0.05) & (k < 0.10), u[4] - w[4] * logu(-1, 1), u[4])
    u[4] = np.where((k >= 0.10) & (k < 0.12), -u[4], u[4])

    # cooling curve: wide range plus the branch points
    t = logu(1, 10)
    edges = np.array([1.05e4, 0.95e6, 10 ** 4.2, 10 ** 8.15, 10 ** 4.12])
    nn = N // 10
    t[:nn] = rng.choice(edges, nn) * (1.0 + rng.normal(0, 1e-12, nn))

    # cell locations: (ith, n, xmin, xmax)
    ns = rng.choice([1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024], 20000)
    ith = np.floor(rng.random(20000) * (ns + 1))
    lims = rng.choice([(-5.0, 5.0), (-10.0, 10.0), (-0.5, 0.5), (0.0, 1.0)], 20000)
    lo = np.where(rng.random(20000) < 0.8, lims[:, 0], rng.uniform(-100, 0, 20000))
    hi = np.where(rng.random(20000) < 0.8, lims[:, 1], rng.uniform(0, 100, 20000))
    return {
        "plm": np.stack([q0, q1, q2]), "hllc_wl": wl, "hllc_wr": wr, "c2p": u,
        "p2c": prim(), "eos": np.stack([logu(-4, 0), logu(-1, 3)]), "cool": t,
        "edges": np.stack([ith, ns, lo, hi]).astype(np.float64),
    }


@pytest.fixture(scope="module", params=list(FLOORS), ids=list(FLOORS))
def kern(request, ref_bins):
    """Inputs, AthenaK outputs and Consts for one floor setting."""
    floors = FLOORS[request.param]
    d = DATA / f"kernels_{request.param}"
    d.mkdir(parents=True, exist_ok=True)
    inp = _inputs(seed=1 if request.param == "default_floors" else 2)
    for k, v in inp.items():
        np.save(d / f"in_{k}.npy", np.ascontiguousarray(v))
    np.save(d / "in_params.npy", np.array([GAMMA, *floors]))
    subprocess.run([str(ref_bins["ref_kernels"]), str(d)], check=True,
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    out = {f.stem[4:]: np.load(f) for f in d.glob("out_*.npy")}
    return inp, out, kernel_consts(GAMMA, *floors)


def test_plm(kern):
    inp, out, _ = kern
    ql, qr = jax.jit(reconstruct.plm)(*inp["plm"])
    assert_bitwise(ql, out["plm"][0], "PLM ql_ip1")
    assert_bitwise(qr, out["plm"][1], "PLM qr_i")


@pytest.mark.parametrize("ivx, key", [(IVX, "hllc_x1"), (IVY, "hllc_x2")])
def test_hllc(kern, ivx, key):
    inp, out, c = kern
    f = jax.jit(lambda l, r, c: jnp.stack(riemann.hllc_dir(tuple(l), tuple(r), ivx, c)))
    res = np.asarray(f(inp["hllc_wl"], inp["hllc_wr"], c))
    for n, name in enumerate(["IDN", "IM1", "IM2", "IM3", "IEN"]):
        assert_bitwise(res[n], out[key][n], f"HLLC<{ivx}> flux {name}")


def test_scalar_flux():
    """Upwind scalar flux, checked against its definition (sign of the mass flux)."""
    rng = np.random.default_rng(3)
    fd, sl, sr = rng.normal(size=(3, 10000))
    fd[:100] = 0.0
    fd[100:200] = -0.0
    res = np.asarray(jax.jit(riemann.scalar_flux)(fd, sl, sr))
    assert_bitwise(res, np.where(fd >= 0.0, fd * sl, fd * sr), "scalar flux")


def test_single_c2p(kern):
    inp, out, c = kern
    f = jax.jit(lambda u, c: [jnp.stack(x) for x in eos.single_c2p(tuple(u), c)])
    u_out, w = f(inp["c2p"], c)
    for n in range(5):
        assert_bitwise(u_out[n], out["c2p_u"][n], f"SingleC2P_IdealHyd u[{n}]")
        assert_bitwise(w[n], out["c2p_w"][n], f"SingleC2P_IdealHyd w[{n}]")


def test_single_p2c(kern):
    inp, out, _ = kern
    u = jax.jit(lambda w: jnp.stack(eos.single_p2c(tuple(w))))(inp["p2c"])
    for n in range(5):
        assert_bitwise(u[n], out["p2c"][n], f"SingleP2C_IdealHyd u[{n}]")


def test_eos(kern):
    inp, out, c = kern
    d, e = inp["eos"]
    p = jax.jit(eos.ideal_gas_pressure)(e, c)
    cs = jax.jit(eos.sound_speed)(d, p, c)
    assert_bitwise(p, out["eos"][0], "IdealGasPressure")
    assert_bitwise(cs, out["eos"][1], "IdealHydroSoundSpeed")


def test_cooling_curve(kern):
    inp, out, c = kern
    t = inp["cool"]
    assert_bitwise(jax.jit(cooling.log10_xla)(t, c), out["cool"][0], "Log10Xla")
    assert_bitwise(jax.jit(cooling.ism_cool_fn_full)(t, c), out["cool"][1], "ISMCoolFnFull")
    assert_bitwise(jax.jit(cooling.ism_cool_fn)(t, c), out["cool"][2], "ISMCoolFn")


def test_cell_locations(kern):
    inp, out, _ = kern
    ith, n, lo, hi = inp["edges"]
    le = np.array([amesh.left_edge_x(int(a), int(b), x, y) for a, b, x, y in zip(ith, n, lo, hi)])
    cc = np.array([amesh.cell_center_x(int(a), int(b), x, y)
                   for a, b, x, y in zip(ith, n, lo, hi)])
    assert_bitwise(le, out["edges"][0], "LeftEdgeX")
    assert_bitwise(cc, out["edges"][1], "CellCenterX")
