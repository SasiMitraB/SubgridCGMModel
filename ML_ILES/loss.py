"""
Losses (codebase_notes/ml_iles_2d_plan.md, sections 7.4-7.5).

Rollout loss on the conserved coarse states at the dump times, per cell and averaged over
cells and dumps:

  |ln rho - ln rho_true| + (|u_x - u_x,true| + |u_y - u_y,true|) / dv + |ln k_max - ln k_max,true|

u = m / rho, k_max = (E - m^2 / 2 rho) / rho (thermal + subgrid specific energy, ~ T_U),
dv = v_x,hot - v_x,cold the shear.

Anchor losses (phase 2) keep the k_sg and cooling networks tied to their a priori targets on
the coarse-grained dumps: the k_sg trace + temperature loss of models/model_2d/ksg_model.py and
the z + luminosity loss of models/model_2d/cooling_model.py.
"""

import jax
import jax.numpy as jnp

from models.model_2d import common

from . import subgrid as sg

LN10 = 2.302585092994046


def state_terms(U, U_true, dv):
    """The three rollout terms (rho, u, k) averaged over everything but nothing summed:
    U, U_true (..., 4, ny, nx). Returns a (3,) array."""
    lr = jnp.abs(jnp.log(U[..., 0, :, :]) - jnp.log(U_true[..., 0, :, :]))
    u = U[..., 1:3, :, :] / U[..., 0:1, :, :]
    ut = U_true[..., 1:3, :, :] / U_true[..., 0:1, :, :]
    du = jnp.sum(jnp.abs(u - ut), axis=-3) / dv
    lk = jnp.abs(jnp.log(common.k_max(U)) - jnp.log(common.k_max(U_true)))
    return jnp.stack([jnp.mean(lr), jnp.mean(du), jnp.mean(lk)])


def ksg_anchor(params, meta, U, f_true):
    """k_sg a priori loss on states U (N, 4, ny, nx) with true f (N, ny, nx):
    trace (MSE of ln f, floored) + w_temp * temp (MSE of ln(1 - f))."""
    z = sg.raw_output(params, meta, U)
    trace = jnp.mean((-jax.nn.softplus(-z) - jnp.log(jnp.maximum(f_true, meta.get("f_floor", 1e-8))))**2)
    temp = jnp.mean((-jax.nn.softplus(z) - jnp.log1p(-f_true))**2)
    return meta.get("w_trace", 1.0) * trace + meta.get("w_temp", 1e4) * temp


def cooling_anchor(params, meta, U, Y):
    """Cooling a priori loss on states U (N, 4, ny, nx) with the cached Y (N, 5, ny, nx):
    MSE of z (target floored) + relative L1 error of the luminosity."""
    z = sg.cooling_z(params, meta, U)
    zt = LN10 * (Y[:, 0] - Y[:, 1])
    zt = jnp.where(jnp.isfinite(zt), jnp.maximum(zt, meta["z_floor"]), meta["z_floor"])
    ref = 10**(Y[:, 1] - jnp.max(Y[:, 1]))
    L = jnp.where(jnp.isfinite(Y[:, 0]), 10**(Y[:, 0] - jnp.max(Y[:, 1])), 0.0)
    mse = jnp.mean((z - zt)**2)
    lum = jnp.sum(jnp.abs(ref * jnp.exp(z) - L)) / jnp.sum(L)
    return mse + lum
