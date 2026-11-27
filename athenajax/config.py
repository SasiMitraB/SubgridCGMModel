"""Variable indices, run parameters (static) and traced constants of AthenaJAX."""
from __future__ import annotations

from dataclasses import dataclass
from typing import NamedTuple

import jax
import numpy as np

# variable indices of athena.hpp (IVX == IM1 etc.)
IDN, IM1, IM2, IM3, IEN = 0, 1, 2, 3, 4
IVX, IVY, IVZ = 1, 2, 3
NHYDRO = 5

FLT_MIN = float(np.finfo(np.float32).tiny)   # C++ FLT_MIN, promoted to double
FLT_MAX = float(np.finfo(np.float32).max)    # std::numeric_limits<float>::max()

# weights of the explicit SSP-RK integrators, Driver::Driver (driver/driver.cpp):
# per stage (gam0, gam1, beta)
RK_COEFFS = {
    "rk1": ((0.0, 1.0, 1.0),),
    "rk2": ((0.0, 1.0, 1.0), (0.5, 0.5, 0.5)),
    "rk3": ((0.0, 1.0, 1.0), (0.25, 0.75, 0.25), (2.0 / 3.0, 1.0 / 3.0, 2.0 / 3.0)),
}


@dataclass(frozen=True)
class Params:
    """Run parameters read from an athinput file or a restart-file header (static)."""
    # <mesh>
    nx1: int
    nx2: int
    x1min: float
    x1max: float
    x2min: float
    x2max: float
    ix1_bc: str
    ox1_bc: str
    ix2_bc: str
    ox2_bc: str
    nghost: int
    # <meshblock>
    mb_nx1: int
    mb_nx2: int
    # <time>
    integrator: str
    cfl_number: float
    tlim: float
    # <hydro>
    gamma: float
    nscalars: int
    dfloor: float
    pfloor: float
    tfloor: float
    sfloor: float
    # <hydro_srcterms>
    ism_cooling: bool
    hrate: float
    # <units>
    length_cgs: float
    mass_cgs: float
    time_cgs: float
    mu: float
    # <problem> (constant_bcs of pgen/kh_radiative_cooling.cpp)
    rho_cold: float
    rho_hot: float
    vx_hot: float
    vx_cold: float
    press: float
    y0: float
    y1: float

    @property
    def nstages(self) -> int:
        return len(RK_COEFFS[self.integrator])

    @property
    def nvar(self) -> int:
        return NHYDRO + self.nscalars

    @classmethod
    def from_blocks(cls, blocks: dict[str, dict[str, str]]) -> "Params":
        """Build Params from parsed parameter blocks, applying AthenaK's defaults
        (GetOrAdd* calls of mesh.cpp, eos.cpp, hydro.cpp, srcterms.cpp, units.cpp and
        pgen/kh_radiative_cooling.cpp)."""
        def get(block, name, default=None):
            v = blocks.get(block, {}).get(name)
            if v is None:
                if default is None:
                    raise KeyError(f"<{block}>/{name} missing")
                return default
            return v

        def real(block, name, default=None):
            return float(get(block, name, None if default is None else repr(default)))

        def integer(block, name, default=None):
            return int(float(get(block, name, None if default is None else str(default))))

        def boolean(block, name, default):
            v = get(block, name, "true" if default else "false").strip().lower()
            return v in ("true", "1", "on", "yes")

        nx1, nx2 = integer("mesh", "nx1"), integer("mesh", "nx2")
        return cls(
            nx1=nx1, nx2=nx2,
            x1min=real("mesh", "x1min"), x1max=real("mesh", "x1max"),
            x2min=real("mesh", "x2min"), x2max=real("mesh", "x2max"),
            ix1_bc=get("mesh", "ix1_bc"), ox1_bc=get("mesh", "ox1_bc"),
            ix2_bc=get("mesh", "ix2_bc"), ox2_bc=get("mesh", "ox2_bc"),
            nghost=integer("mesh", "nghost", 2),
            mb_nx1=integer("meshblock", "nx1", nx1), mb_nx2=integer("meshblock", "nx2", nx2),
            integrator=get("time", "integrator", "rk2"),
            cfl_number=real("time", "cfl_number"), tlim=real("time", "tlim"),
            gamma=real("hydro", "gamma"), nscalars=integer("hydro", "nscalars", 0),
            dfloor=real("hydro", "dfloor", FLT_MIN), pfloor=real("hydro", "pfloor", FLT_MIN),
            tfloor=real("hydro", "tfloor", FLT_MIN), sfloor=real("hydro", "sfloor", FLT_MIN),
            ism_cooling=boolean("hydro_srcterms", "ism_cooling", False),
            hrate=real("hydro_srcterms", "hrate", 0.0),
            length_cgs=real("units", "length_cgs", 1.0), mass_cgs=real("units", "mass_cgs", 1.0),
            time_cgs=real("units", "time_cgs", 1.0), mu=real("units", "mu", 1.0),
            rho_cold=real("problem", "rho_cold", 1.0), rho_hot=real("problem", "rho_hot", 0.1),
            vx_hot=real("problem", "vx_hot", 0.0), vx_cold=real("problem", "vx_cold", 0.0),
            press=real("problem", "press", 20.0),
            y0=real("problem", "y0", 0.5), y1=real("problem", "y1", 0.5),
        )

    @classmethod
    def from_athinput(cls, path) -> "Params":
        """Read an athinput file."""
        with open(path) as f:
            return cls.from_blocks(parse_parameter_text(f.read()))


RUNTIME_DEFAULT_COMMENT = "Default value added at run time"


def parse_parameter_text(text: str, drop_runtime_defaults: bool = False
                         ) -> dict[str, dict[str, str]]:
    """Parse AthenaK parameter text (athinput file or restart header) into
    {block: {name: value}} with comments stripped.

    A restart header also lists the defaults that AthenaK added at run time, printed with
    6 significant digits (e.g. FLT_MIN as 1.17549e-38). `athena -r` re-reads these printed
    values; with drop_runtime_defaults=True they are left out instead, so that
    Params.from_blocks applies AthenaK's exact defaults as the original run did."""
    blocks: dict[str, dict[str, str]] = {}
    block = None
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("<"):
            name = line[1:line.index(">")].strip()
            if name == "par_end":
                break
            block = blocks.setdefault(name, {})
            continue
        if block is None or "=" not in line:
            continue
        body, _, comment = line.partition("#")
        if drop_runtime_defaults and RUNTIME_DEFAULT_COMMENT in comment:
            continue
        key, _, value = body.partition("=")
        block[key.strip()] = value.strip()
    return blocks


class Consts(NamedTuple):
    """Constants passed to jitted functions as traced arguments, so that XLA cannot
    constant-fold them (a pytree of float64 arrays)."""
    gamma: jax.Array
    dfloor: jax.Array
    pfloor: jax.Array
    tfloor: jax.Array
    sfloor: jax.Array
    cfl: jax.Array
    tlim: jax.Array
    gam0: jax.Array          # (nstages,)
    gam1: jax.Array          # (nstages,)
    beta: jax.Array          # (nstages,)
    temp_unit: jax.Array     # Units::temperature_cgs()
    cooling_unit: jax.Array  # pressure_cgs/time_cgs/n_unit/n_unit
    heating_unit: jax.Array  # pressure_cgs/time_cgs/n_unit
    hrate: jax.Array
    inv_ln10: jax.Array      # 1/ln(10), for Log10Xla
    rho_hot: jax.Array
    rho_cold: jax.Array
    vx_hot: jax.Array
    vx_cold: jax.Array
    pressure: jax.Array
    scalar_hot: jax.Array
    scalar_cold: jax.Array
    dx1: jax.Array           # (nmb,) MeshBlock grid spacing
    dx2: jax.Array           # (nmb,)


def make_consts(params: Params, mesh) -> Consts:
    """Compute the constants on the host exactly as AthenaK does (double precision,
    same operation order) and return them as device arrays."""
    import jax.numpy as jnp
    import math

    from .units import Units

    u = Units(params.length_cgs, params.mass_cgs, params.time_cgs, params.mu)
    rk = RK_COEFFS[params.integrator]
    f = lambda x: jnp.asarray(x, dtype=jnp.float64)  # noqa: E731
    return Consts(
        gamma=f(params.gamma), dfloor=f(params.dfloor), pfloor=f(params.pfloor),
        tfloor=f(params.tfloor), sfloor=f(params.sfloor), cfl=f(params.cfl_number),
        tlim=f(params.tlim),
        gam0=f([r[0] for r in rk]), gam1=f([r[1] for r in rk]), beta=f([r[2] for r in rk]),
        temp_unit=f(u.temperature_cgs()), cooling_unit=f(u.cooling_unit()),
        heating_unit=f(u.heating_unit()), hrate=f(params.hrate),
        inv_ln10=f(1.0 / math.log(10.0)),
        rho_hot=f(params.rho_hot), rho_cold=f(params.rho_cold), vx_hot=f(params.vx_hot),
        vx_cold=f(params.vx_cold), pressure=f(params.press),
        # scalar_cold = y0+y1, scalar_hot = y0-y1 (UserProblem)
        scalar_hot=f(params.y0 - params.y1), scalar_cold=f(params.y0 + params.y1),
        dx1=f(mesh.dx1), dx2=f(mesh.dx2),
    )
