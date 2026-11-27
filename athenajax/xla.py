"""Guards against XLA algebraic rewrites that change floating-point rounding.

XLA's algebraic simplifier applies identities that are exact in real arithmetic but not
in floating point, e.g. (A/B)/C -> A/(B*C), A/(B/C) -> (A*C)/B, A/pow(B,C) -> A*pow(B,-C),
A/const -> A*(1/const) and reassociation of constant products. nvcc (with --fmad=false)
applies none of them, so wherever AthenaK's expression matches such a pattern the
intermediate is pinned with keep(). The keep() must wrap the innermost operand of the
pattern: XLA still rewrites the expression inside a barrier's argument."""
from __future__ import annotations

from jax import lax


def keep(x):
    """Identity that XLA cannot simplify across (lax.optimization_barrier); differentiable."""
    return lax.optimization_barrier(x)
