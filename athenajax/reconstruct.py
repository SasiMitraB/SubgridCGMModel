"""Reconstruction: PLM (reconstruct/plm.hpp and ReconCellT/ReconDispatch of
reconstruct/recon.hpp, no floors), donor cell (method = "dc", for first-order flux
correction) and third-order ENO (not in AthenaK; method = "eno", needs nghost >= 3)."""
from __future__ import annotations

import jax.numpy as jnp

from .config import IDN, IEN


def plm(q_im1, q_i, q_ip1):
    """PLM(): van Leer limited slopes. Returns (ql_ip1, qr_i), the left state of face i+1
    and the right state of face i."""
    dql = q_i - q_im1
    dqr = q_ip1 - q_i
    dq2 = dql * dqr
    flat = dq2 <= 0.0
    # where dq2 > 0, dql and dqr have the same sign and dql + dqr != 0; the safe
    # denominator only keeps NaN out of the unused branch (and out of gradients)
    dqm = jnp.where(flat, 0.0, dq2 / jnp.where(flat, 1.0, dql + dqr))
    return q_i + dqm, q_i - dqm


def eno3(q_im2, q_im1, q_i, q_ip1, q_ip2):
    """Third-order ENO (Harten et al. 1987; Shu 1998, section 2.2) of cell averages:
    the stencil grows from {i} by the smaller undivided difference, first {i-1, i} or
    {i, i+1}, then by one more cell on either side. Returns (ql_ip1, qr_i) as plm().

    ENO is not positivity preserving: where a face value of a positive variable would be
    <= 0 the caller falls back to the cell value (see _positive)."""
    d1l, d1r = q_i - q_im1, q_ip1 - q_i
    d2a = q_i - 2.0 * q_im1 + q_im2       # stencil {i-2, i-1, i}
    d2b = q_ip1 - 2.0 * q_i + q_im1       # {i-1, i, i+1}
    d2c = q_ip2 - 2.0 * q_ip1 + q_i       # {i, i+1, i+2}
    left = jnp.abs(d1l) < jnp.abs(d1r)
    r2 = left & (jnp.abs(d2a) < jnp.abs(d2b))                 # {i-2, i-1, i}
    r0 = ~left & ~(jnp.abs(d2b) < jnp.abs(d2c))               # {i, i+1, i+2}
    # face values at x_{i+1/2} (ql) and x_{i-1/2} (qr) of each candidate stencil
    ql = jnp.where(r2, (1.0 / 3.0) * q_im2 - (7.0 / 6.0) * q_im1 + (11.0 / 6.0) * q_i,
                   jnp.where(r0, (1.0 / 3.0) * q_i + (5.0 / 6.0) * q_ip1 - (1.0 / 6.0) * q_ip2,
                             -(1.0 / 6.0) * q_im1 + (5.0 / 6.0) * q_i + (1.0 / 3.0) * q_ip1))
    qr = jnp.where(r2, -(1.0 / 6.0) * q_im2 + (5.0 / 6.0) * q_im1 + (1.0 / 3.0) * q_i,
                   jnp.where(r0, (11.0 / 6.0) * q_i - (7.0 / 6.0) * q_ip1 + (1.0 / 3.0) * q_ip2,
                             (1.0 / 3.0) * q_im1 + (5.0 / 6.0) * q_i - (1.0 / 6.0) * q_ip1))
    return ql, qr


def _positive(q, ql, qr):
    """First-order fallback where a density / internal-energy face value of the cell is <= 0."""
    pos = jnp.zeros(q.shape[1], dtype=bool).at[jnp.array([IDN, IEN])].set(True)
    pos = pos.reshape((1, -1) + (1,) * (q.ndim - 2))
    bad = pos & ((ql <= 0.0) | (qr <= 0.0))
    return jnp.where(bad, q, ql), jnp.where(bad, q, qr)


def _cells(q, axis, lo, hi, method):
    """(ql, qr) of cells lo..hi along axis of q."""
    sl = lambda a, b: jnp.take(q, jnp.arange(a, b), axis=axis)  # noqa: E731
    if method == "plm":
        return plm(sl(lo - 1, hi), sl(lo, hi + 1), sl(lo + 1, hi + 2))
    if method == "dc":
        qc = sl(lo, hi + 1)
        return qc, qc
    if method == "eno":
        qc = sl(lo, hi + 1)
        ql, qr = eno3(sl(lo - 2, hi - 1), sl(lo - 1, hi), qc, sl(lo + 1, hi + 2), sl(lo + 2, hi + 3))
        return _positive(qc, ql, qr)
    raise ValueError(f"reconstruction {method!r}")


def recon_x1(w0, mesh, method="plm"):
    """Reconstruction for the x1 sweep of Hydro::CalculateFluxes (no FOFC).

    Returns (wl, wr) of shape (nmb, nvar, nb2, nb1+1): states at faces i = is..ie+1 for
    rows j = js..je."""
    js, je, is_, ie = mesh.js, mesh.je, mesh.is_, mesh.ie
    q = w0[:, :, js:je + 1, :]
    # cells i = is-1..ie+1
    if method == "plm":
        ql, qr = plm(q[..., is_ - 2:ie + 1], q[..., is_ - 1:ie + 2], q[..., is_:ie + 3])
    else:
        ql, qr = _cells(q, 3, is_ - 1, ie + 1, method)
    # wl(face i) = ql of cell i-1, wr(face i) = qr of cell i, faces is..ie+1
    return ql[..., :-1], qr[..., 1:]


def recon_x2(w0, mesh, method="plm"):
    """Reconstruction for the x2 sweep. Returns (wl, wr) of shape (nmb, nvar, nb2+1, nb1):
    states at faces j = js..je+1 for columns i = is..ie."""
    js, je, is_, ie = mesh.js, mesh.je, mesh.is_, mesh.ie
    q = w0[:, :, :, is_:ie + 1]
    if method == "plm":
        ql, qr = plm(q[:, :, js - 2:je + 1], q[:, :, js - 1:je + 2], q[:, :, js:je + 3])
    else:
        ql, qr = _cells(q, 2, js - 1, je + 1, method)
    return ql[:, :, :-1], qr[:, :, 1:]
