"""AthenaJAX: a differentiable JAX port of the AthenaK hydro solver used by the 2D
Kelvin-Helmholtz + radiative cooling runs (simulation_outputs/2D_outputs).

Every function mirrors one AthenaK kernel operation by operation, so that on the GPU the
results are bit-for-bit identical to AthenaK built with builds/build_gpu.sh (--fmad=false).
The data layout is AthenaK's: per-MeshBlock arrays u0[m, n, j, i] including ghost zones
(2D only, the k index is dropped). Rules that keep XLA bit-identical to nvcc (see
numerics_check/):
  * physical constants are traced arguments (Consts), never Python literals that XLA could
    fold (x/const -> x*(1/const), constant reassociation);
  * log10 is computed as log(x)*inv_ln10 (Log10Xla in AthenaK's ismcooling.hpp);
  * expressions keep AthenaK's evaluation order (left to right, explicit parentheses).
"""
import jax

jax.config.update("jax_enable_x64", True)

from .config import (IDN, IM1, IM2, IM3, IEN, IVX, IVY, IVZ, NHYDRO,  # noqa: E402
                     Params, Consts, make_consts)
from .mesh import MeshInfo, build_mesh  # noqa: E402
from .rst import RestartFile, read_rst  # noqa: E402
from .driver import State, initialize, stage, cycle, run, Solver  # noqa: E402

__all__ = ["IDN", "IM1", "IM2", "IM3", "IEN", "IVX", "IVY", "IVZ", "NHYDRO",
           "Params", "Consts", "make_consts", "MeshInfo", "build_mesh",
           "RestartFile", "read_rst", "State", "initialize", "stage", "cycle", "run",
           "Solver"]
