"""
Checks of the ML-ILES solver:

  test_plm_matches_athenajax   recon = plm, no k_sg, AthenaK cooling: 20 cycles bit-for-bit
                               equal to athenajax's own stages from the same coarse dump
  test_rollout_reaches_dumps   every configuration reaches the next dump time and stays finite
  test_gradient                jax.grad of the k = 1 rollout loss against central finite
                               differences, for a few reconstruction / k_sg / cooling parameters

  python -m pytest ML_ILES/tests -q      (or python ML_ILES/tests/test_solver.py)
"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402

from athenajax.driver import stage as ajx_stage  # noqa: E402
from ML_ILES import coarse, recon, subgrid  # noqa: E402
from ML_ILES import loss as L  # noqa: E402
from ML_ILES import solver as sv  # noqa: E402

KSG = coarse.ROOT / "outputs/ksg2d_20261126_020223/ksg_model.pkl"
COOL = coarse.ROOT / "outputs/cooling2d_20261126_003437/cooling_model.pkl"


def _setup():
    p, mesh, c = coarse.setup()
    kp, km = subgrid.load_net(KSG)
    cp, cm = subgrid.load_net(COOL)
    S = sv.Static(p, mesh, c, km, cm)
    theta = {"recon": recon.init_params(jax.random.PRNGKey(0)), "ksg": kp, "cool": cp}
    X, Y, t = coarse.load_dumps()
    return S, theta, X, Y, t


def test_plm_matches_athenajax():
    S, theta, X, _, t = _setup()
    cfg = sv.Config("plm", False, "athenak")
    st = sv.initial_state(jnp.asarray(X[40, 0]), t[40], theta, S, cfg)
    u0, w0, f = st.u0, st.w0, st.f
    a0, aw = u0, w0
    dt = st.dt
    mine = jax.jit(lambda u0, w0, f, dt: sv.cycle(u0, w0, f, dt, theta, S, cfg)[:2])

    @jax.jit
    def theirs(u0, w0, dt):
        u1 = u0
        for s in (1, 2):
            u0, u1, w0 = ajx_stage(u0, u1, w0, dt, s, S.c, S.p, S.mesh)
        return u0, w0

    for _ in range(20):
        u0, w0 = mine(u0, w0, f, dt)
        a0, aw = theirs(a0, aw, dt)
        assert np.array_equal(np.asarray(u0), np.asarray(a0))
        assert np.array_equal(np.asarray(w0), np.asarray(aw))


def test_rollout_reaches_dumps():
    S, theta, X, _, t = _setup()
    for cfg in (sv.Config("plm", False, "athenak"), sv.Config("plm", True, "model"),
                sv.Config("learned", True, "model")):
        Us, ts = jax.jit(lambda U, t0, tt: sv.rollout(U, t0, tt, theta, S, cfg, 96))(
            jnp.asarray(X[40, 0]), t[40], jnp.asarray(t[41:43]))
        assert np.allclose(np.asarray(ts), t[41:43], rtol=0, atol=0), (cfg, ts, t[41:43])
        assert np.isfinite(np.asarray(Us)).all(), cfg


def test_gradient():
    S, theta, X, _, t = _setup()
    cfg = sv.Config("learned", True, "model")
    dv = float(S.p.vx_hot - S.p.vx_cold)
    U0, Ut = jnp.asarray(X[40, 0]), jnp.asarray(X[41:42, 0])

    def loss(th):
        Us, _ = sv.rollout(U0, t[40], jnp.asarray(t[41:42]), th, S, cfg, 96)
        return jnp.sum(L.state_terms(Us, Ut, dv))

    g = jax.jit(jax.grad(loss))(theta)
    f = jax.jit(loss)
    rng = np.random.default_rng(0)
    for path in (("recon", "rho", 3, "b"), ("recon", "vt", 3, "w"), ("ksg", 1, "b"), ("cool", 1, "b")):
        node, gnode = theta, g
        for k in path:
            node, gnode = node[k], gnode[k]
        idx = tuple(rng.integers(0, n) for n in node.shape)
        h = 1e-6 * max(1.0, abs(float(node[idx])))

        def bump(sign):
            def go(tree, keys):
                if not keys:
                    return tree.at[idx].add(sign * h)
                k = keys[0]
                if isinstance(tree, dict):
                    return {**tree, k: go(tree[k], keys[1:])}
                return [go(v, keys[1:]) if i == k else v for i, v in enumerate(tree)]
            return go(theta, path)
        fd = (float(f(bump(+1))) - float(f(bump(-1)))) / (2 * h)
        ad = float(gnode[idx])
        print(f"{path} {idx}: grad {ad:+.6e}  finite difference {fd:+.6e}")
        assert abs(ad - fd) <= 1e-3 * max(abs(fd), abs(ad)) + 1e-9, (path, ad, fd)


if __name__ == "__main__":
    import time
    for test in (test_plm_matches_athenajax, test_rollout_reaches_dumps, test_gradient):
        t0 = time.perf_counter()
        test()
        print(f"{test.__name__}: ok ({time.perf_counter() - t0:.1f} s)")
