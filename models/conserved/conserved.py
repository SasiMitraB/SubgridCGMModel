"""
Inputs shared by the conserved-variable models (models/conserved/): the coarse conserved state
of the KH run and its gradients, and nothing derived from the primitives.  The passive scalar
is left out: it tags the initial cold gas, which a general run need not have.

In a subgrid run the closures are predicted from u0 alone (the Predict chain runs before
SubgridConToPrim, see codebase_notes/subgrid_tasklist_plan.md): the primitives depend on k_sg,
which is itself a model output.  So the networks here see only what AthenaK holds in u0,

  U = (rho, m_x, m_y, m_z, E)      (IDN, IM1, IM2, IM3, IEN)

and its central-difference gradients on the coarse grid.  No velocity, pressure or
temperature: E is the total energy density, which in a coarse cell includes the subgrid
kinetic energy (E_c - m_c^2 / 2 rho_c = <e_int> + rho_c k_sg), so it differs from the coarse
pressure the primitive models used.

The run writes primitives only (hydro_w), so the fine-cell conserved variables are rebuilt
from them, exactly up to round-off (rho, rho v, e_int + rho v^2 / 2), and the coarse
U is their block mean: the finite-volume average a coarse run would evolve.

Network inputs (features), all pointwise functions of U and its gradients:

  log10 rho, m, log10 E                                    the state (log of the positive
                                                           scalars, which span decades)
  grad log10 rho, grad log10 E                             (= grad rho / rho ln 10, ...)
  Sm_ij = (d_j m_i + d_i m_j) / 2,  curl m                 the momentum gradient, split as
                                                           the strain and vorticity were

Gradients are central differences in units of a coarse cell (the <subgrid>/stencil = central2
of AthenaK), with the run's boundaries (stencil.pad: periodic in x and z, edge in y).
"""

import sys
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from data.coarse_grain_utils import block_mean
from models import stencil
from models.stencil import b

fields = ["dens", "velx", "vely", "velz", "eint"]  # read from the hydro_w dumps
base_channels = ["rho", "m_x", "m_y", "m_z", "E"]  # cached X: the coarse u0
channels = ["log_rho", "m_x", "m_y", "m_z", "log_E",
            "dx_log_rho", "dy_log_rho", "dz_log_rho",
            "dx_log_E", "dy_log_E", "dz_log_E",
            "Sm_xx", "Sm_yy", "Sm_zz", "Sm_xy", "Sm_xz", "Sm_yz",
            "curl_m_x", "curl_m_y", "curl_m_z"]
in_types = ["scalar", "vector", "scalar",                               # augment.py types
            "vector", "vector", "sym_tensor", "pseudovector"]
PAIRS = [(0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2)]


def fine_state(frame):
    """Fine-cell density, velocity and conserved variables of a loaded frame, in float64
    (call inside jax.enable_x64): (rho, [vx, vy, vz], U), U the five fine conserved fields
    in base_channels order."""
    field = lambda k: jnp.asarray(frame[k]).astype(jnp.float64)
    rho = field("dens")
    v = [field(k) for k in ("velx", "vely", "velz")]
    E = field("eint") + 0.5 * rho * sum(vi**2 for vi in v)
    return rho, v, [rho, *(rho * vi for vi in v), E]


def coarse(U):
    """Block means (len(U), nz, ny, nx) of the fine conserved fields U, in float32."""
    return jnp.stack([block_mean(u, b) for u in U]).astype(jnp.float32)


def k_max(X):
    """k_max = (E - m^2 / 2 rho) / rho = <e_int>/<rho> + k_sg (eq-kmax) of coarse conserved
    states X (..., 5, nz, ny, nx): the unresolved energy per unit mass, known from u0."""
    rho, m, E = X[..., 0, :, :, :], X[..., 1:4, :, :, :], X[..., 4, :, :, :]
    return (E - 0.5 * (m**2).sum(-4) / rho) / rho


def from_rvv_cache(x):
    """Coarse conserved state (5, nz, ny, nx) from the cached inputs x of
    models/rvv_tensor_model.py (log10 rho_c, log10 k_max, u_c, s0), without the dumps.

    k_max = <e_int>/rho_c + k_sg, so rho_c k_max = <e_int> + <rho v^2>/2 - rho_c u_c^2/2 and
    E_c = rho_c k_max + rho_c u_c^2 / 2 exactly; m_c = rho_c u_c (u_c is the Favre mean).
    Computed in float64, returned in float32."""
    x = np.asarray(x, np.float64)
    rho, k_max, u = 10.0 ** x[0], 10.0 ** x[1], x[2:5]
    return np.stack([rho, *(rho * u), rho * k_max + 0.5 * rho * (u**2).sum(0)]).astype(np.float32)


def gradient(f):
    """Central differences (d/dx, d/dy, d/dz) of f (..., nz, ny, nx) in units of a coarse
    cell, with the run's boundaries (stencil.pad: periodic in x and z, edge in y)."""
    lead = f.shape[:-3]
    p = stencil.pad(f.reshape(-1, 1, *f.shape[-3:]), 1)[:, 0]
    d = lambda a: (jnp.roll(p, -1, a) - jnp.roll(p, 1, a))[:, 1:-1, 1:-1, 1:-1] / 2
    return [d(a).reshape(*lead, *f.shape[-3:]) for a in (3, 2, 1)]


def features(X):
    """Cached coarse conserved state X (frames, 5, ...) in base_channels order -> network
    inputs (frames, len(channels), ...)."""
    rho, mx, my, mz, E = (X[:, c] for c in range(len(base_channels)))
    log_rho, log_E = jnp.log10(rho), jnp.log10(E)
    dm = [gradient(m) for m in (mx, my, mz)]  # dm[i][j] = d_j m_i
    Sm = [(dm[i][j] + dm[j][i]) / 2 for i, j in PAIRS]
    curl = [dm[2][1] - dm[1][2], dm[0][2] - dm[2][0], dm[1][0] - dm[0][1]]
    return jnp.stack([log_rho, mx, my, mz, log_E,
                      *gradient(log_rho), *gradient(log_E), *Sm, *curl], axis=1)


if __name__ == "__main__":  # self-test: features are O_h-equivariant with in_types
    # (the elements that keep y along y: the others move the edge-padded y boundary)
    from models import augment
    key = jax.random.PRNGKey(0)
    X = jax.random.normal(key, (1, 5, 8, 12, 8))
    X = X.at[:, 0].set(jnp.exp(X[:, 0])).at[:, 4].set(jnp.exp(X[:, 4]))  # rho, E > 0
    base_types = ["scalar", "vector", "scalar"]
    err = max(float(jnp.max(jnp.abs(features(augment.transform(X, base_types, g))
                                    - augment.transform(features(X), in_types, g))))
              for g in augment.GROUP if augment.grid(X[0, 0], g).shape == X[0, 0].shape)
    print(f"max equivariance error over the shape-preserving elements of O_h: {err:.2e}")
