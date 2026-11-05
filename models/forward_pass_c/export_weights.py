"""Export cooling_model.pkl to a flat binary for forward_pass.cpp, plus a reference
input/output pair computed with the JAX model (to check the C++ against).

Run with a python that has jax (the pickle holds jax-era arrays):
  python models/forward_pass_c/export_weights.py

weights.bin (little-endian):
  int32  magic 0x43474D31, stencil, n_in, n_layers
  int32  sizes[n_layers + 1]   (n_in*stencil^3 is the first conv's fan-in; sizes[0] = n_in)
  float32 x_mean[n_in], x_std[n_in]
  per layer: float32 w, b   (layer 0: w is (kz, ky, kx, n_in, hidden) row-major, i.e. DHWIO;
                             others: (in, out) row-major)
reference.bin:
  int32 nz, ny, nx;  float32 x_raw[n_in][nz][ny][nx];  float32 z[nz][ny][nx]
"""
import pickle
import sys
from pathlib import Path

import numpy as np

ROOT = Path("/Users/sasimitrabehara/Projects/SubgridCGMModel")
MODEL = ROOT / "outputs/cooling_20261023_162055/cooling_model.pkl"
OUT = ROOT / "models/forward_pass_c/data"
NZ, NY, NX = 16, 64, 16

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402


def pad(x, h):  # as models/stencil.pad: wrap in z and x, edge in y
    x = jnp.pad(x, ((0, 0), (0, 0), (h, h), (0, 0), (h, h)), mode="wrap")
    return jnp.pad(x, ((0, 0), (0, 0), (0, 0), (h, h), (0, 0)), mode="edge")


def apply(params, x):  # as models/stencil.apply (imported there with optax, avoided here)
    z = jax.lax.conv_general_dilated(x, params[0]["w"], (1, 1, 1), "VALID",
                                     dimension_numbers=("NCDHW", "DHWIO", "NDHWC"))
    z = jax.nn.gelu(z + params[0]["b"])
    for layer in params[1:-1]:
        z = jax.nn.gelu(z @ layer["w"] + layer["b"])
    return z @ params[-1]["w"] + params[-1]["b"]

with open(MODEL, "rb") as f:
    m = pickle.load(f)

params = m["params"]
x_mean = np.asarray(m["x_mean"], np.float32).reshape(-1)
x_std = np.asarray(m["x_std"], np.float32).reshape(-1)
n_in, s = len(x_mean), m["stencil"]
sizes = [n_in] + [np.asarray(l["w"]).shape[-1] for l in params]

OUT.mkdir(exist_ok=True)
with open(OUT / "weights.bin", "wb") as f:
    np.array([0x43474D31, s, n_in, len(params), *sizes], np.int32).tofile(f)
    x_mean.tofile(f)
    x_std.tofile(f)
    for l in params:
        np.ascontiguousarray(l["w"], np.float32).tofile(f)
        np.ascontiguousarray(l["b"], np.float32).tofile(f)

# reference: random raw inputs around the training statistics, binary gate channel
rng = np.random.default_rng(0)
x = x_mean[:, None, None, None] + x_std[:, None, None, None] * rng.standard_normal(
    (n_in, NZ, NY, NX)).astype(np.float32)
x[-1] = (rng.random((NZ, NY, NX)) < 0.3).astype(np.float32)  # gate
x = x.astype(np.float32)
xn = pad(jnp.asarray((x - x_mean[:, None, None, None]) / x_std[:, None, None, None])[None],
                 s // 2)
z = np.asarray(apply(m["params"], xn)[0, ..., 0], np.float32)
with open(OUT / "reference.bin", "wb") as f:
    np.array([NZ, NY, NX], np.int32).tofile(f)
    x.tofile(f)
    z.tofile(f)
print(f"wrote {OUT}/weights.bin, reference.bin; sizes {sizes}, z in [{z.min():.3f}, {z.max():.3f}]")
