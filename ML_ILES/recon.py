"""
Learned PLM (codebase_notes/ml_iles_2d_plan.md, section 6): the face states of cell i are

  q^L_{i+1/2} = q_i + 1/2 sum_k w+_k sigma_k(D-, D+),   q^R_{i-1/2} = q_i - 1/2 sum_k w-_k sigma_k(D-, D+)

with the TVD slope candidates sigma_k = (0, minmod, van Leer, MC, superbee) of the one-sided
differences D- = q_i - q_{i-1}, D+ = q_{i+1} - q_i, and w = softmax(network).  Any convex
combination stays in Sweby's TVD region, so face values never leave the range of their
neighbours (positive rho and e at the faces for any network output).

One network per variable, shared by the x and y sweeps and by both faces of a cell:
rho, v_n (face-normal velocity), v_t (tangential), e (internal energy density); v_z = 0 in 2D
and is copied.  Inputs per face (9): the four differences of the 5-cell stencil i-2..i+2,
normalised to unit L1 norm (+ 1e-6 |q_i| for rho, e and 1e-3 c_s for velocities; read outward from the face: the - face sees the mirrored
stencil), and the context

  ln(max rho / min rho) on the stencil,  f = k_sg / k_max,  ln(1 + |jump of v_n| / c_s),
  ln(1 + |jump of v_t| / c_s)  (the jumps across the face),  clip(ln (dx / c_s) / t_cool, +-10)

For the velocity networks the differences are canonicalised by sgn(D- + D+), so the
reconstruction is odd in v (reflections of the axes).  Needs nghost >= 3.
"""

import jax
import jax.numpy as jnp

from athenajax import IDN, IEN, IVX, IVY

NETS = ("rho", "vn", "vt", "e")
CANDIDATES = ("first order", "minmod", "van Leer", "MC", "superbee")
N_IN = 9


# ----------------------------------------------------------------------------- slopes


def slopes(a, b, tiny):
    """The five candidate total slopes (5, ...) of the differences a = D-, b = D+.

    All five are positively homogeneous, sigma(l a, l b) = l sigma(a, b) for l > 0, so they are
    evaluated on a / s, b / s with s = |a| + |b| and scaled back: no products of tiny
    differences, which in float32 (denormals flushed to zero on the GPU) turn the van Leer
    gradient into 0/0.  Pairs whose normalised product is below 1e-12 count as an extremum
    (slope 0); this changes the slope by at most 2e-6 s.  Where s < tiny (a local scale, below
    which differences are round-off) the slope is 0, so 1/s^2 never underflows."""
    s = jnp.abs(a) + jnp.abs(b)
    ok = s > tiny
    sc = jnp.where(ok, s, 1.0)
    a, b = a / sc, b / sc
    same = a * b > 1e-12
    sg = jnp.sign(a)
    aa, ab = jnp.abs(a), jnp.abs(b)
    mm = jnp.where(same, sg * jnp.minimum(aa, ab), 0.0)
    vl = jnp.where(same, 2.0 * a * b / jnp.where(same, a + b, 1.0), 0.0)
    mc = jnp.where(same, sg * jnp.minimum(jnp.minimum(2.0 * aa, 2.0 * ab), 0.5 * jnp.abs(a + b)), 0.0)
    sb = jnp.where(same, sg * jnp.maximum(jnp.minimum(2.0 * aa, ab), jnp.minimum(aa, 2.0 * ab)), 0.0)
    return jnp.stack([jnp.zeros_like(a), mm, vl, mc, sb]) * jnp.where(ok, s, 0.0)


# ----------------------------------------------------------------------------- networks

def init_params(key, hidden=(20, 20, 20), bias_vl=5.0):
    """{net: [layers]}: leaky-ReLU MLPs N_IN -> hidden -> 5 logits; the last layer is zero
    with a +bias_vl logit on van Leer, so the scheme starts next to AthenaK's PLM."""
    params = {}
    for name, k in zip(NETS, jax.random.split(key, len(NETS))):
        sizes = [N_IN, *hidden, len(CANDIDATES)]
        layers = []
        for kk, (m, n) in zip(jax.random.split(k, len(sizes) - 1), zip(sizes[:-1], sizes[1:])):
            layers.append({"w": jax.random.normal(kk, (m, n), jnp.float64) * jnp.sqrt(2.0 / m),
                           "b": jnp.zeros(n, jnp.float64)})
        layers[-1]["w"] = jnp.zeros_like(layers[-1]["w"])
        layers[-1]["b"] = jnp.zeros(len(CANDIDATES), jnp.float64).at[2].set(bias_vl)
        params[name] = layers
    return params


def mlp(layers, x):
    for layer in layers[:-1]:
        x = jax.nn.leaky_relu(x @ layer["w"] + layer["b"], 0.01)
    return x @ layers[-1]["w"] + layers[-1]["b"]


# ----------------------------------------------------------------------------- reconstruction

def _shifted(a, lo, n):
    """a[..., lo + k : lo + k + n] for k = -2..2 (the stencil of cells lo..lo+n-1)."""
    return [a[..., lo + k:lo + k + n] for k in range(-2, 3)]


def _face_states(layers, q, ctx_common, cs, is_velocity, eps_rel, vn_jump, vt_jump):
    """Left state of the + face and right state of the - face of every cell, from the stencil
    q = [q_{i-2}, ..., q_{i+2}] (each (..., n)).  ctx_common: (..., n, 3) context shared by
    both faces (density contrast, f, cooling); vn_jump / vt_jump = (minus, plus) jumps / c_s."""
    d = jnp.stack([q[1] - q[0], q[2] - q[1], q[3] - q[2], q[4] - q[3]], axis=-1)
    scale = cs if is_velocity else jnp.abs(q[2])
    eps = eps_rel * scale
    dh = d / (jnp.sum(jnp.abs(d), axis=-1, keepdims=True) + eps[..., None])
    dm = -dh[..., ::-1]                           # the stencil read outward from the - face
    if is_velocity:
        sgn = lambda x: jnp.where(x[..., 1] + x[..., 2] < 0.0, -1.0, 1.0)[..., None]
        dh, dm = dh * sgn(dh), dm * sgn(dm)
    lam, f, dcool = ctx_common
    plus = jnp.concatenate([dh, jnp.stack([lam, f, jnp.log1p(vn_jump[1]), jnp.log1p(vt_jump[1]),
                                           dcool], axis=-1)], axis=-1)
    minus = jnp.concatenate([dm, jnp.stack([lam, f, jnp.log1p(vn_jump[0]), jnp.log1p(vt_jump[0]),
                                            dcool], axis=-1)], axis=-1)
    wp = jax.nn.softmax(mlp(layers, plus), axis=-1)
    wm = jax.nn.softmax(mlp(layers, minus), axis=-1)
    sig = slopes(d[..., 1], d[..., 2], 1e-6 * scale)   # (5, ..., n)
    half = lambda w: 0.5 * jnp.sum(jnp.moveaxis(w, -1, 0) * sig, axis=0)
    return q[2] + half(wp), q[2] - half(wm), wp, wm


def recon_line(params, w, ctx, ivn, ivt, lo, n):
    """Learned reconstruction along the last axis of w (nvar, rows, cells) for cells
    lo..lo+n-1.  ctx = (f, c_s, dcool) arrays (rows, cells).  Returns ql, qr (nvar, rows, n)
    (+ face left state, - face right state) and the mean weights per network."""
    f, cs, dcool = ctx
    st = lambda a: _shifted(a, lo, n)
    rho = st(w[IDN])
    cs0 = cs[..., lo:lo + n]
    lam = jnp.log(jnp.maximum(jnp.maximum(jnp.maximum(rho[0], rho[1]), jnp.maximum(rho[2], rho[3])), rho[4])
                  / jnp.minimum(jnp.minimum(jnp.minimum(rho[0], rho[1]), jnp.minimum(rho[2], rho[3])), rho[4]))
    common_ctx = (lam, f[..., lo:lo + n], dcool[..., lo:lo + n])
    vn, vt = st(w[ivn]), st(w[ivt])
    jn = (jnp.abs(vn[2] - vn[1]) / cs0, jnp.abs(vn[3] - vn[2]) / cs0)
    jt = (jnp.abs(vt[2] - vt[1]) / cs0, jnp.abs(vt[3] - vt[2]) / cs0)
    out_l, out_r, weights = [None] * w.shape[0], [None] * w.shape[0], {}
    for name, var, vel, eps in (("rho", IDN, False, 1e-6), ("vn", ivn, True, 1e-3),
                                ("vt", ivt, True, 1e-3), ("e", IEN, False, 1e-6)):
        q = st(w[var])
        ql, qr, wp, wm = _face_states(params[name], q, common_ctx, cs0, vel, eps, jn, jt)
        out_l[var], out_r[var] = ql, qr
        weights[name] = 0.5 * (wp + wm)
    for var in range(w.shape[0]):                 # v_z (= 0 in 2D): first order
        if out_l[var] is None:
            out_l[var] = out_r[var] = w[var][..., lo:lo + n]
    return jnp.stack(out_l), jnp.stack(out_r), weights


def recon_x1(params, w0, ctx, mesh):
    """(wl, wr) (1, nvar, nb2, nb1+1) at faces is..ie+1, rows js..je, as athenajax recon_x1,
    and the per-cell weights {net: (nb2, nb1+2, 5)}."""
    js, je, is_, ie = mesh.js, mesh.je, mesh.is_, mesh.ie
    w = w0[0, :, js:je + 1, :]
    c = tuple(a[js:je + 1, :] for a in ctx)
    ql, qr, wts = recon_line(params, w, c, IVX, IVY, is_ - 1, ie - is_ + 3)
    return ql[None, ..., :-1], qr[None, ..., 1:], wts


def recon_x2(params, w0, ctx, mesh):
    """(wl, wr) (1, nvar, nb2+1, nb1) at faces js..je+1, columns is..ie."""
    js, je, is_, ie = mesh.js, mesh.je, mesh.is_, mesh.ie
    w = jnp.swapaxes(w0[0, :, :, is_:ie + 1], -1, -2)           # (nvar, cols, rows)
    c = tuple(jnp.swapaxes(a[:, is_:ie + 1], -1, -2) for a in ctx)
    ql, qr, wts = recon_line(params, w, c, IVY, IVX, js - 1, je - js + 3)
    sw = lambda a: jnp.swapaxes(a, -1, -2)[None]
    return sw(ql)[..., :-1, :], sw(qr)[..., 1:, :], wts
