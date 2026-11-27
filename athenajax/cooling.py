"""ISM cooling: srcterms/ismcooling.hpp (cooling curve), SourceTerms::ISMCooling
(srcterms/srcterms.cpp) and its time-step limit (srcterms/srcterms_newdt.cpp)."""
from __future__ import annotations

import jax.numpy as jnp
import numpy as np

from .config import FLT_MIN, IDN, IEN, Consts

# SPEX table of ISMCoolFnFull (stored as float in AthenaK, promoted to double)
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


def log10_xla(x, c: Consts):
    """Log10Xla of ismcooling.hpp: log(x)*(1/ln 10)."""
    return jnp.log(x) * c.inv_ln10


def ism_cool_fn_full(temp, c: Consts):
    """ISMCoolFnFull(temp): cooling curve Lambda(T) in erg cm^3/s."""
    lhd = jnp.asarray(LHD)
    logt = log10_xla(temp, c)
    # T <= 10^4.2 K: Koyama & Inutsuka (2002)
    low = 2.0e-19 * jnp.exp(-1.184e5 / (temp + 1.0e3)) + \
        2.8e-28 * jnp.sqrt(temp) * jnp.exp(-92.0 / temp)
    # T > 10^8.15 K: CGOLS fit
    high = jnp.power(10.0, 0.45 * logt - 26.065)
    # linear interpolation of the SPEX table in log T
    ipps = (25.0 * logt).astype(jnp.int32) - 103          # static_cast<int> truncates
    ipps = jnp.where(ipps < 100, ipps, 100)
    ipps = jnp.where(ipps > 0, ipps, 0)
    x0 = 4.12 + 0.04 * ipps.astype(jnp.float64)
    dx = logt - x0
    logcool = (lhd[ipps + 1] * dx - lhd[ipps] * (dx - 0.04)) * 25.0
    mid = jnp.power(10.0, logcool)
    return jnp.where(logt <= 4.2, low, jnp.where(logt > 8.15, high, mid))


def ism_cool_fn(temp, c: Consts):
    """ISMCoolFn(temp): ISMCoolFnFull cut to 1.05e4 < T <= 0.95e6 K."""
    logt = log10_xla(temp, c)
    cut = (logt <= log10_xla(1.05e4, c)) | (logt > log10_xla(0.95e6, c))
    return jnp.where(cut, 0.0, ism_cool_fn_full(temp, c))


def _active(a, mesh):
    return a[..., mesh.js:mesh.je + 1, mesh.is_:mesh.ie + 1]


def _cooling_rate(w0, c, mesh):
    """d*(d*Lambda/cooling_unit - heating) and eint on the active cells."""
    d = _active(w0[:, IDN], mesh)
    e = _active(w0[:, IEN], mesh)
    gm1 = c.gamma - 1.0
    temp = c.temp_unit * e / d * gm1                       # temperature in K
    lambda_cooling = ism_cool_fn(temp, c) / c.cooling_unit
    gamma_heating = c.hrate / c.heating_unit
    return d, e, lambda_cooling, gamma_heating


def ism_cooling(w0, u0, bdt, c: Consts, mesh):
    """SourceTerms::ISMCooling: u0[IEN] -= bdt*d*(d*Lambda/cooling_unit - heating) on the
    active cells, with T computed from the stage-start primitives w0."""
    d, _, lam, gh = _cooling_rate(w0, c, mesh)
    act = (slice(None), IEN, slice(mesh.js, mesh.je + 1), slice(mesh.is_, mesh.ie + 1))
    return u0.at[act].set(u0[act] - bdt * d * (d * lam - gh))


def cooling_newdt(w0, c: Consts, mesh):
    """Cooling branch of SourceTerms::NewTimeStep: min over active cells of
    eint/(FLT_MIN + |d (d Lambda/cooling_unit - heating)|).

    The Kokkos::Min reduction starts from its identity, not from the FLT_MAX assigned to
    dtnew before it, so a mesh without cooling gives eint/FLT_MIN (~1e39); fmin ignores
    NaN, as nanmin does."""
    d, e, lam, gh = _cooling_rate(w0, c, mesh)
    cooling_heating = FLT_MIN + jnp.abs(d * (d * lam - gh))
    return jnp.nanmin(e / cooling_heating)
