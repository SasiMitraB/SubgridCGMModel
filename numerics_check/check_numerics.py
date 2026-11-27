#!/usr/bin/env python
"""Bit-level comparison of floating-point ops between Kokkos (nvcc) and JAX (XLA) on the GPU.

Runs the ops in ops.cpp (AthenaK's compiler, flags and headers, built by build.sh) and the
same ops written in JAX, on identical float64 inputs, and reports per op how many results
differ and by how many ULPs, for every (Kokkos build, XLA configuration) pair.

Kokkos builds : ops_fmad (nvcc default), ops_nofmad (--fmad=false)
XLA configs   : see JAX_CONFIGS (each runs in a subprocess, since XLA_FLAGS is read at import)

Usage: python numerics_check/check_numerics.py [--n 4000000] [--seed 0] [--detail OP]
"""
import argparse
import math
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
WORK = HERE / "work"

# must match enum In in ops.cpp
INPUTS = ["a", "b", "c", "d", "xe", "xl", "xp", "temp", "q0", "q1", "q2"]
# must match enum Op in ops.cpp
OPS = ["mul_add", "mul_sub", "two_prod_sum", "div", "div_const", "mul_recip_const",
       "div_runtime_const", "sqrt", "exp", "log", "log10", "log_over_ln10", "pow10",
       "pow_general", "tanh", "sin", "log_times_inv_ln10", "plm_ql", "plm_qr",
       "ism_cool_full", "ism_cool", "cool_update"]

# runtime constants of ops.cpp; the JAX side receives them as a traced jit argument, so
# XLA cannot constant-fold a division by them into a multiplication by the reciprocal
# (third_rt, bdt, cooling_unit, gamma_heating, inv_ln10); inv_ln10 is only traced on the JAX
# side, because XLA would otherwise fold 0.45*(log(t)*inv_ln10) into log(t)*(0.45*inv_ln10)
RUNTIME_CONSTS = [3.0, 2.5e-4, 1.2345678901234e-22, 0.0, 1.0 / math.log(10.0)]

KOKKOS_BUILDS = ["fmad", "nofmad"]
JAX_CONFIGS = {
    "default": "",
    # LLVM option of XLA's NVPTX backend: 0 = never contract a*b+c into an FMA
    "nofma": "--xla_backend_extra_options=-nvptx-fma-level=0",
}

# cooling table of AthenaK's ISMCoolFnFull (src/srcterms/ismcooling.hpp); stored as float
LHD = np.array([
    -22.5977, -21.9689, -21.5972, -21.4615, -21.4789, -21.5497, -21.6211, -21.6595,
    -21.6426, -21.5688, -21.4771, -21.3755, -21.2693, -21.1644, -21.0658, -20.9778,
    -20.8986, -20.8281, -20.7700, -20.7223, -20.6888, -20.6739, -20.6815, -20.7051,
    -20.7229, -20.7208, -20.7058, -20.6896, -20.6797, -20.6749, -20.6709, -20.6748,
    -20.7089, -20.8031, -20.9647, -21.1482, -21.2932, -21.3767, -21.4129, -21.4291,
    -21.4538, -21.5055, -21.5740, -21.6300, -21.6615, -21.6766, -21.6886, -21.7073,
    -21.7304, -21.7491, -21.7607, -21.7701, -21.7877, -21.8243, -21.8875, -21.9738,
    -22.0671, -22.1537, -22.2265, -22.2821, -22.3213, -22.3462, -22.3587, -22.3622,
    -22.3590, -22.3512, -22.3420, -22.3342, -22.3312, -22.3346, -22.3445, -22.3595,
    -22.3780, -22.4007, -22.4289, -22.4625, -22.4995, -22.5353, -22.5659, -22.5895,
    -22.6059, -22.6161, -22.6208, -22.6213, -22.6184, -22.6126, -22.6045, -22.5945,
    -22.5831, -22.5707, -22.5573, -22.5434, -22.5287, -22.5140, -22.4992, -22.4844,
    -22.4695, -22.4543, -22.4392, -22.4237, -22.4087, -22.3928],
    dtype=np.float32).astype(np.float64)


# ---------------------------------------------------------------------------- inputs / io
def make_inputs(n, seed):
    rng = np.random.default_rng(seed)

    def signed_logspace(lo, hi):
        return rng.choice([-1.0, 1.0], n) * 10.0 ** rng.uniform(lo, hi, n)

    a, b, c, d = (signed_logspace(-3, 3) for _ in range(4))
    # make a*b and c comparable for half of the samples, where cancellation (and hence
    # FMA vs separate rounding) matters most
    half = n // 2
    c[:half] = -a[:half] * b[:half] * (1.0 + rng.normal(0, 1e-6, half))
    xe = rng.uniform(-700, 700, n)
    xl = 10.0 ** rng.uniform(-300, 300, n)
    xp = np.where(rng.random(n) < 0.5, rng.uniform(-30, -18, n), rng.uniform(-300, 300, n))
    # temperatures in the KH runs (~1e3 to ~1e8 K), with the branch points of
    # ISMCoolFn densely sampled around them
    temp = 10.0 ** rng.uniform(2.0, 9.0, n)
    edges = np.array([1.05e4, 0.95e6, 10**4.2, 10**8.15, 10**4.12])
    k = n // 10
    temp[:k] = rng.choice(edges, k) * (1.0 + rng.normal(0, 1e-12, k))
    # PLM: a smooth-ish profile, with exact ties (dql = 0, dqr = 0, dql = -dqr)
    q1 = 1.0 + rng.normal(0, 1, n)
    q0 = q1 + rng.normal(0, 0.1, n)
    q2 = q1 + rng.normal(0, 0.1, n)
    m = rng.random(n)
    q0 = np.where(m < 0.05, q1, q0)
    q2 = np.where((m >= 0.05) & (m < 0.10), q1, q2)
    q2 = np.where((m >= 0.10) & (m < 0.15), 2.0 * q1 - q0, q2)
    q0 = np.where((m >= 0.15) & (m < 0.17), q1, q0)
    q2 = np.where((m >= 0.15) & (m < 0.17), q1, q2)
    return np.stack([a, b, c, d, xe, xl, xp, temp, q0, q1, q2]).astype(np.float64)


def write_arrays(path, arr):
    with open(path, "wb") as f:
        np.array(arr.shape[::-1], dtype=np.int64).tofile(f)   # N, NVAR
        np.ascontiguousarray(arr, dtype=np.float64).tofile(f)


def read_arrays(path):
    with open(path, "rb") as f:
        n, nvar = np.fromfile(f, dtype=np.int64, count=2)
        return np.fromfile(f, dtype=np.float64, count=n * nvar).reshape(nvar, n)


# --------------------------------------------------------------------------------- JAX ops
def jax_ops(inp, rt):
    """The ops of ops.cpp, written in JAX the way a port of AthenaK would write them.
    Literal constants in ops.cpp are Python literals here; runtime constants come in rt."""
    import jax.numpy as jnp
    a, b, c, d, xe, xl, xp, temp, q0, q1, q2 = inp
    third_rt, bdt, cooling_unit, gamma_heating, inv_ln10 = rt
    lhd = jnp.asarray(LHD)

    def log10_xla(x):   # Log10Xla of AthenaK's ismcooling.hpp, with the constant traced
        return jnp.log(x) * inv_ln10

    def ism_cool_full(t, log10=log10_xla):
        logt = log10(t)
        low = 2.0e-19 * jnp.exp(-1.184e5 / (t + 1.0e3)) + 2.8e-28 * jnp.sqrt(t) * jnp.exp(-92.0 / t)
        high = jnp.power(10.0, 0.45 * logt - 26.065)
        ipps = (25.0 * logt).astype(jnp.int32) - 103            # static_cast<int> truncates
        ipps = jnp.where(ipps < 100, ipps, 100)
        ipps = jnp.where(ipps > 0, ipps, 0)
        x0 = 4.12 + 0.04 * ipps.astype(jnp.float64)
        dx = logt - x0
        logcool = (lhd[ipps + 1] * dx - lhd[ipps] * (dx - 0.04)) * 25.0
        mid = jnp.power(10.0, logcool)
        return jnp.where(logt <= 4.2, low, jnp.where(logt > 8.15, high, mid))

    def ism_cool(t, log10=log10_xla):
        logt = log10(t)
        cut = (logt <= log10(1.05e4)) | (logt > log10(0.95e6))
        return jnp.where(cut, 0.0, ism_cool_full(t, log10))

    dql = q1 - q0
    dqr = q2 - q1
    dq2 = dql * dqr
    dqm = jnp.where(dq2 <= 0.0, 0.0, dq2 / (dql + dqr))

    out = {
        "mul_add": a * b + c,
        "mul_sub": c * d - a,
        "two_prod_sum": a * d + b * c,
        "div": a / b,
        "div_const": a / 3.0,
        "mul_recip_const": a * (1.0 / 3.0),
        "div_runtime_const": a / third_rt,
        "sqrt": jnp.sqrt(jnp.abs(a)),
        "exp": jnp.exp(xe),
        "log": jnp.log(xl),
        "log10": jnp.log10(xl),
        "log_over_ln10": jnp.log(xl) / jnp.log(10.0),
        "pow10": jnp.power(10.0, xp),
        "pow_general": jnp.power(jnp.abs(a), b),
        "tanh": jnp.tanh(a),
        "sin": jnp.sin(a),
        "log_times_inv_ln10": jnp.log(xl) * (1.0 / math.log(10.0)),
        "plm_ql": q1 + dqm,
        "plm_qr": q1 - dqm,
        "ism_cool_full": ism_cool_full(temp),
        "ism_cool": ism_cool(temp),
        "cool_update": c - bdt * d * (d * ism_cool(temp) / cooling_unit - gamma_heating),
    }
    return jnp.stack([out[k] for k in OPS])


def jax_worker(cfg, inp_path, out_path):
    """Runs in a subprocess with XLA_FLAGS already set."""
    import jax
    jax.config.update("jax_enable_x64", True)
    import jax.numpy as jnp
    assert jax.devices()[0].platform == "gpu", jax.devices()
    inp = jnp.asarray(read_arrays(inp_path))
    rt = jnp.asarray(RUNTIME_CONSTS, dtype=jnp.float64)
    res = np.asarray(jax.jit(jax_ops)(inp, rt))
    write_arrays(out_path, res)


def run_jax(cfg, inp_path):
    out_path = WORK / f"jax_{cfg}.bin"
    env = dict(os.environ)
    env["XLA_FLAGS"] = " ".join(filter(None, [env.get("XLA_FLAGS", ""), JAX_CONFIGS[cfg]]))
    env["JAX_ENABLE_COMPILATION_CACHE"] = "false"   # flags must take effect on every run
    subprocess.run([sys.executable, __file__, "--worker", cfg, "--inp", str(inp_path),
                    "--out", str(out_path)], env=env, check=True)
    return read_arrays(out_path)


def fusion_report(inp, results, nsample=200_000):
    """For a*b+c, c*d-a and a*d+b*c: which rounding did each implementation use?"""
    a, b, c, d = (inp[j, :nsample] for j in range(4))
    variants = {
        "mul_add": {"separate": a * b + c,
                    "fma(a,b,c)": np.array([math.fma(*t) for t in zip(a, b, c)])},
        "mul_sub": {"separate": c * d - a,
                    "fma(c,d,-a)": np.array([math.fma(z, w, -x) for x, z, w in zip(a, c, d)])},
        "two_prod_sum": {"separate": a * d + b * c,
                         "fma(a,d,b*c)": np.array([math.fma(x, w, y * z) for x, y, z, w in zip(a, b, c, d)]),
                         "fma(b,c,a*d)": np.array([math.fma(y, z, x * w) for x, y, z, w in zip(a, b, c, d)])},
    }
    print(f"rounding of the multiply-add ops ({nsample:,} samples; % of results equal to each form)")
    for op, forms in variants.items():
        k = OPS.index(op)
        for name, res in results.items():
            got = res[k, :nsample]
            parts = [f"{form} {100 * np.mean(got.view(np.int64) == ref.view(np.int64)):5.1f}%"
                     for form, ref in forms.items()]
            print(f"  {op:13s} {name:15s} " + "   ".join(parts))
    print()


# ------------------------------------------------------------------------------ comparison
def ordered(x):
    """Map float64 bit patterns to integers that are monotone in the float value."""
    i = x.view(np.int64)
    return np.where(i < 0, np.int64(-0x8000000000000000) - i, i)


def compare(x, y):
    """(number of non-identical results, max ULP distance, mask). NaN vs NaN counts as equal."""
    both_nan = np.isnan(x) & np.isnan(y)
    same = (x.view(np.int64) == y.view(np.int64)) | both_nan
    with np.errstate(over="ignore"):
        ulp = np.abs(ordered(x) - ordered(y))
    ulp = np.where(same, 0, ulp)
    return int((~same).sum()), int(ulp.max()) if ulp.size else 0, ~same


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n", type=int, default=4_000_000, help="samples per op")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--detail", default=None, help="print example mismatches for this op")
    ap.add_argument("--worker", default=None, help=argparse.SUPPRESS)
    ap.add_argument("--inp", default=None, help=argparse.SUPPRESS)
    ap.add_argument("--out", default=None, help=argparse.SUPPRESS)
    args = ap.parse_args()

    if args.worker:
        jax_worker(args.worker, args.inp, args.out)
        return

    WORK.mkdir(exist_ok=True)
    inp = make_inputs(args.n, args.seed)
    inp_path = WORK / "inputs.bin"
    write_arrays(inp_path, inp)

    results = {}
    for v in KOKKOS_BUILDS:
        exe = HERE / "build" / f"ops_{v}"
        if not exe.exists():
            sys.exit(f"{exe} not found; run numerics_check/build.sh first")
        out_path = WORK / f"kokkos_{v}.bin"
        subprocess.run([str(exe), str(inp_path), str(out_path)], check=True,
                       stdout=subprocess.DEVNULL)
        results[f"kokkos:{v}"] = read_arrays(out_path)
        assert results[f"kokkos:{v}"].shape[0] == len(OPS), "OPS list does not match ops.cpp"

    for cfg in JAX_CONFIGS:
        results[f"jax:{cfg}"] = run_jax(cfg, inp_path)
        print(f"jax:{cfg:8s} XLA_FLAGS='{JAX_CONFIGS[cfg]}'")
    print()
    fusion_report(inp, results)

    pairs = [(f"kokkos:{v}", f"jax:{c}") for v in KOKKOS_BUILDS for c in JAX_CONFIGS]
    pairs.append(("kokkos:fmad", "kokkos:nofmad"))
    w = 24
    print(f"n = {args.n:,} samples per op; each cell: % of results not bit-identical / max ULP")
    print(f"{'op':20s}" + "".join(f"{(x + ' vs ' + y).replace('kokkos:', 'K:').replace('jax:', 'J:'):>{w}s}"
                                  for x, y in pairs))
    for k, op in enumerate(OPS):
        row = f"{op:20s}"
        for x, y in pairs:
            nbad, umax, _ = compare(results[x][k], results[y][k])
            cell = "identical" if nbad == 0 else f"{100 * nbad / args.n:.3g}% / {umax:.3g}"
            row += f"{cell:>{w}s}"
        print(row)

    if args.detail:
        k = OPS.index(args.detail)
        for x, y in pairs:
            _, _, bad = compare(results[x][k], results[y][k])
            idx = np.flatnonzero(bad)[:5]
            if idx.size == 0:
                continue
            print(f"\n{args.detail}: {x} vs {y}, first mismatches")
            for i in idx:
                ins = ", ".join(f"{n}={inp[j, i]:.17g}" for j, n in enumerate(INPUTS))
                print(f"  [{i}] {results[x][k, i]:.17g} vs {results[y][k, i]:.17g}\n       {ins}")


if __name__ == "__main__":
    main()
