"""
The pretrained explicit subgrid networks (models/model_2d/ksg_model.py, cooling_model.py),
evaluated in float64 on coarse conserved states U4 = (rho, m_x, m_y, E) (N, 4, ny, nx) with
their trainable parameters passed separately (so the solver can differentiate through them):

  k_sg:     f = sigmoid(z0) = k_sg / k_max
  cooling:  L = n^2 Lfull(T_U) exp(z)  [erg cm^-3 s^-1], the true coarse cooling rate
"""

import pickle
import sys
from pathlib import Path

import jax
import jax.numpy as jnp

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from athenajax.units import Units  # noqa: E402
from models.cooling_model import lambda_full  # noqa: E402
from models.model_2d import common  # noqa: E402


def load_net(path):
    """(params, meta) of a pickled 2D stencil model; params cast to float64."""
    with open(path, "rb") as f:
        m = pickle.load(f)
    if m.get("inputs") != common.INPUTS:
        raise ValueError(f"{path}: inputs {m.get('inputs')!r}, expected {common.INPUTS!r}")
    params = jax.tree.map(lambda a: jnp.asarray(a, jnp.float64), m["params"])
    meta = {"x_mean": jnp.asarray(m["x_mean"], jnp.float64),
            "x_std": jnp.asarray(m["x_std"], jnp.float64), "h": m["stencil"] // 2,
            "path": str(path)}
    for k in ("z_min", "z_max", "z_floor", "f_floor", "w_trace", "w_temp", "w_z", "w_lum"):
        if k in m:
            meta[k] = m[k]
    return params, meta


def raw_output(params, meta, U4):
    """Network output z (N, ny, nx) for coarse states U4 (N, 4, ny, nx)."""
    x = common.pad((common.features(U4) - meta["x_mean"]) / meta["x_std"], meta["h"])
    return common.apply(params, x)[..., 0]


def ksg_fraction(params, meta, U4):
    """f = k_sg / k_max (N, ny, nx)."""
    return jax.nn.sigmoid(raw_output(params, meta, U4))


class CoolingUnits:
    """Unit conversions of the cooling model (athenajax.units, AthenaK's formulas)."""

    def __init__(self, p):
        u = Units(p.length_cgs, p.mass_cgs, p.time_cgs, p.mu)
        self.T_unit = u.temperature_cgs()
        self.n_unit = u.n_unit()
        self.to_code = p.time_cgs / u.pressure_cgs()   # erg cm^-3 s^-1 -> code energy density / time
        self.gamma = p.gamma


def cooling_z(params, meta, U4):
    """z (N, ny, nx), clipped to the model's [z_min, z_max] as in training."""
    return jnp.clip(raw_output(params, meta, U4), meta["z_min"], meta["z_max"])


def log_reference(U4, cu):
    """ln of n^2 Lfull(T_U) [erg cm^-3 s^-1] (N, ny, nx)."""
    rho = U4[:, 0]
    k_max = common.k_max(U4)
    T_U = cu.T_unit * (cu.gamma - 1.0) * k_max
    return 2.0 * jnp.log(cu.n_unit * rho) + jnp.log(lambda_full(T_U))


def cooling_rate(params, meta, U4, cu):
    """Predicted coarse cooling rate L in code units (energy density per time), (N, ny, nx)."""
    return jnp.exp(log_reference(U4, cu) + cooling_z(params, meta, U4)) * cu.to_code
