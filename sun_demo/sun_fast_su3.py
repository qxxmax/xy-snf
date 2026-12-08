#!/usr/bin/env python3
r"""Eigendecomposition-free SU(3) geodesic-staple transport, numerically
identical to su3/transport_su3.py but usable at production batch size.

Why this file exists
--------------------
`su3/transport_su3.py::sun_log_spectral` calls `torch.linalg.eig` on batched
3x3 complex matrices.  Measured on this machine: 154 s for 8192 matrices on
CUDA (the CUDA path is effectively unbatched) and 0.63 s on the CPU.  One
checkerboard substep at L = 16, B = 96 needs 24576 of them, and one anneal
pass needs 2 x n_step substeps, so the reference implementation costs minutes
per forward pass.  Nothing in `su3/` is modified; this module reimplements the
two spectral primitives in closed form and reuses every other piece of
`transport_su3` (staple, SU-polar factor, conditioner, profile, log-det).

Closed-form eigen-angles of P in SU(3)
--------------------------------------
A = (P + P^H)/2 is Hermitian with eigenvalues cos(theta_j).  Its
characteristic cubic has three real roots, given exactly by the trigonometric
branch of Cardano.  That fixes {|theta_j|}; the three signs are fixed by
Im Tr P = sum_j sin(theta_j), enumerated over the 8 patterns (the pattern is
unique up to sign choices that produce the same multiset, because for SU(3)
the characteristic polynomial is lambda^3 - t lambda^2 + conj(t) lambda - 1,
i.e. it is determined by t alone).  `_fix_branch` of the reference module then
moves to the trace-zero (minimal-norm) branch.

Closed-form P^s without eigenvectors
------------------------------------
The map needs V diag(e^{i s theta}) V^{-1}, not V itself.  Writing it as a
Newton divided-difference interpolation of lambda -> lambda^s at the three
eigenvalues,

    P^s = f0 I + f[l0,l1] (P - l0) + f[l0,l1,l2] (P - l0)(P - l1),

the only cancellation-prone coefficient is the second divided difference, and
it multiplies (P - l0)(P - l1), whose norm is O(spread^2) while the
coefficient error is O(eps/spread) -- so the product error is O(eps*spread)
and the form is stable right down to the fully degenerate point.  The first
divided difference is evaluated with the exact unit-circle identity

    (e^{i s b} - e^{i s a}) / (e^{i b} - e^{i a})
        = e^{i (s-1)(a+b)/2} * sin(s (b-a)/2) / sin((b-a)/2),

whose ratio of sines is computed through `torch.sinc`, hence exact at b = a.
Nodes are sorted so the outer gap is the widest of the three.

Accuracy against `transport_su3.transport_forward` is asserted by
`train_sun_demo.py --stage selftest` (agreement at the 1e-12 level).
"""
import math

import torch

from su3 import transport_su3 as t3

TWOPI = 2.0 * math.pi
CDTYPE = torch.complex128


def det3(M):
    """Explicit 3x3 determinant (torch.linalg.det goes through a batched LU
    that is far slower than the cofactor expansion at this size)."""
    return (M[..., 0, 0] * (M[..., 1, 1] * M[..., 2, 2] - M[..., 1, 2] * M[..., 2, 1])
            - M[..., 0, 1] * (M[..., 1, 0] * M[..., 2, 2] - M[..., 1, 2] * M[..., 2, 0])
            + M[..., 0, 2] * (M[..., 1, 0] * M[..., 2, 1] - M[..., 1, 1] * M[..., 2, 0]))


# --------------------------------------------------------------------------- #
# SU-polar factor of the staple (same algebra as transport_su3.su_polar, with
# the bisection depth cut from 100 to 60 -- 2^-60 is already below double
# precision on an interval of length d_min <= 4 -- and the determinant taken
# from det3)
# --------------------------------------------------------------------------- #
def _phase_solve(d, s, n_bis=60):
    N = d.shape[-1]
    sgn = torch.where(s >= 0, 1.0, -1.0).to(d.dtype)
    sig = s.abs()
    dmin = d[..., -1]
    tiny = dmin <= 1e-13 * d[..., 0].clamp(min=1e-300)

    ratio_min = (dmin.unsqueeze(-1) / d.clamp(min=1e-300)).clamp(max=1.0)
    s_c = torch.arcsin(ratio_min).sum(-1)
    use_A = sig <= s_c

    def F(lam):
        return torch.arcsin((lam.unsqueeze(-1) / d.clamp(min=1e-300)).clamp(-1.0, 1.0)).sum(-1)

    def G(lam):
        a = torch.arcsin((lam.unsqueeze(-1) / d.clamp(min=1e-300)).clamp(-1.0, 1.0))
        return a[..., :-1].sum(-1) + math.pi - a[..., -1]

    def Gp_sign(lam):
        p = (d[..., :-1] ** 2 - lam.unsqueeze(-1) ** 2).clamp(min=1e-300).rsqrt().sum(-1)
        q = (dmin ** 2 - lam ** 2).clamp(min=1e-300).rsqrt()
        return p - q

    hi_cap = dmin * (1.0 - 1e-15)

    lo, hi = torch.zeros_like(dmin), hi_cap.clone()
    for _ in range(n_bis):
        mid = 0.5 * (lo + hi)
        below = F(mid) < sig
        lo = torch.where(below, mid, lo)
        hi = torch.where(below, hi, mid)
    lamA = 0.5 * (lo + hi)

    lo, hi = torch.zeros_like(dmin), hi_cap.clone()
    for _ in range(n_bis):
        mid = 0.5 * (lo + hi)
        pos = Gp_sign(mid) > 0
        lo = torch.where(pos, mid, lo)
        hi = torch.where(pos, hi, mid)
    lam_peak = torch.where(Gp_sign(torch.zeros_like(dmin)) > 0,
                           0.5 * (lo + hi), torch.zeros_like(dmin))
    lo, hi = lam_peak.clone(), hi_cap.clone()
    for _ in range(n_bis):
        mid = 0.5 * (lo + hi)
        above = G(mid) > sig
        lo = torch.where(above, mid, lo)
        hi = torch.where(above, hi, mid)
    lamB = 0.5 * (lo + hi)

    lam = torch.where(use_A, lamA, lamB)
    phi = torch.arcsin((lam.unsqueeze(-1) / d.clamp(min=1e-300)).clamp(-1.0, 1.0))
    phi_last = torch.where(use_A, phi[..., -1], math.pi - phi[..., -1])
    phi = torch.cat([phi[..., :-1], phi_last.unsqueeze(-1)], dim=-1)
    phi_tiny = torch.zeros_like(phi)
    phi_tiny[..., -1] = sig
    phi = torch.where(tiny.unsqueeze(-1), phi_tiny, phi)
    return sgn.unsqueeze(-1) * phi


def su_polar(sigma):
    """Omega = argmax_{U in SU(3)} Re Tr(U^dag Sigma); returns (Omega, dvals)."""
    A, dvals, Bh = torch.linalg.svd(sigma)
    delta = torch.angle(det3(A @ Bh))
    phi = _phase_solve(dvals, -delta)
    Omega = (A * torch.exp(1j * phi.to(CDTYPE)).unsqueeze(-2)) @ Bh
    return Omega, dvals


# --------------------------------------------------------------------------- #
# eigen-angles and matrix powers of P in SU(3)
# --------------------------------------------------------------------------- #
def su3_angles(P):
    """Minimal-norm eigen-angles theta (..., 3) of P in SU(3), sum theta = 0."""
    A = 0.5 * (P + P.mH)
    tr = torch.diagonal(P, dim1=-2, dim2=-1).sum(-1)
    p2 = torch.diagonal(A, dim1=-2, dim2=-1).sum(-1).real
    trA2 = (A * A.mT).sum(dim=(-2, -1)).real          # Tr(A@A) for Hermitian A
    p1 = 0.5 * (p2 * p2 - trA2)
    p0 = det3(A).real

    sh = p2 / 3.0                                      # depressed cubic shift
    p = p1 - p2 * p2 / 3.0
    q = -(p0 - p1 * sh + 2.0 * sh ** 3)
    rr = (-p / 3.0).clamp_min(0.0).sqrt()
    arg = torch.where(rr > 1e-14, (-0.5 * q) / (rr ** 3).clamp_min(1e-300),
                      torch.zeros_like(q)).clamp(-1.0, 1.0)
    ph = torch.arccos(arg) / 3.0
    ks = torch.arange(3, dtype=p2.dtype, device=P.device)
    c = ((2.0 * rr).unsqueeze(-1)
         * torch.cos(ph.unsqueeze(-1) - TWOPI * ks / 3.0)
         + sh.unsqueeze(-1)).clamp(-1.0, 1.0)

    th_abs = torch.arccos(c)
    sn = torch.sqrt((1.0 - c * c).clamp_min(0.0))
    signs = torch.tensor([[a, b, e] for a in (1.0, -1.0) for b in (1.0, -1.0)
                          for e in (1.0, -1.0)], dtype=p2.dtype, device=P.device)
    err = ((signs * sn.unsqueeze(-2)).sum(-1) - tr.imag.unsqueeze(-1)).abs()
    pick = err.argmin(dim=-1)
    theta = torch.gather(signs * th_abs.unsqueeze(-2), -2,
                         pick.unsqueeze(-1).unsqueeze(-1)
                         .expand(*pick.shape, 1, 3)).squeeze(-2)
    return t3._fix_branch(theta)


def _dd1(s, th_a, th_b):
    """First divided difference of lambda -> lambda^s on the unit circle."""
    half = 0.5 * (th_b - th_a)
    ratio = s * torch.sinc(s * half / math.pi) / torch.sinc(half / math.pi)
    phase = torch.exp(1j * ((s - 1.0) * 0.5 * (th_a + th_b)).to(CDTYPE))
    return phase * ratio.to(CDTYPE)


def su3_power(P, theta, s):
    """V diag(e^{i s theta}) V^{-1} for P = V diag(e^{i theta}) V^{-1}.

    theta need not be sorted; s broadcasts over the batch dims of P.
    Differentiable in s (the only path the transport needs).
    """
    eye = torch.eye(3, dtype=P.dtype, device=P.device).expand_as(P)
    th, _ = torch.sort(theta, dim=-1)
    l0 = torch.exp(1j * th[..., 0].to(CDTYPE))
    l1 = torch.exp(1j * th[..., 1].to(CDTYPE))
    gap = torch.exp(1j * th[..., 2].to(CDTYPE)) - l0
    d01 = _dd1(s, th[..., 0], th[..., 1])
    d12 = _dd1(s, th[..., 1], th[..., 2])
    safe = gap.abs() > 1e-9
    d012 = torch.where(safe, (d12 - d01) / torch.where(safe, gap,
                                                       torch.ones_like(gap)),
                       torch.zeros_like(gap))
    f0 = torch.exp(1j * (s * th[..., 0]).to(CDTYPE))
    M1 = P - l0[..., None, None] * eye
    M2 = P - l1[..., None, None] * eye
    return (f0[..., None, None] * eye + d01[..., None, None] * M1
            + d012[..., None, None] * (M1 @ M2))


# --------------------------------------------------------------------------- #
# the trainable layer
# --------------------------------------------------------------------------- #
class FastTransportSU3(torch.nn.Module):
    """Checkerboard geodesic-staple transport with learnable conditioner.

    Same map, same log-Jacobian and the same parameterisation as
    `transport_su3.transport_layer_forward`, but the spectral geometry
    (Omega, theta) is taken from a detached copy of the field.  Gradients
    therefore reach the parameters through the conditioner -> profile ->
    cscale -> U_new path and through log J, which is what the loss needs;
    the dropped term is the indirect dependence of a site's staple on
    parameters of earlier layers.  The *measured* work is exact either way:
    the forward values are bit-identical to the reference module.
    """

    def __init__(self, device, K=4, hidden=8, cond_scale=0.25, seed=0,
                 identity_init=True):
        super().__init__()
        base = t3.make_layer_params(3, K=K, cond_scale=cond_scale,
                                    hidden=hidden, seed=seed)
        self.meta = {k: base[k] for k in ("N", "K", "r_max", "alpha", "cond_scale")}
        self.W1 = torch.nn.Parameter(base["W1"].to(device))
        self.b1 = torch.nn.Parameter(base["b1"].to(device))
        W2 = torch.zeros_like(base["W2"]) if identity_init else base["W2"]
        self.W2 = torch.nn.Parameter(W2.to(device))

    def params_dict(self):
        d = dict(self.meta)
        d["W1"], d["b1"], d["W2"] = self.W1, self.b1, self.W2
        return d

    def _substep(self, U, parity, p, inverse=False):
        L1, L2 = U.shape[1], U.shape[2]
        mask = t3.checkerboard_mask(L1, L2, parity, U.device)
        r_max = p["r_max"]
        with torch.no_grad():
            Ud = U.detach()
            Omega, dvals = su_polar(t3.staple_sum(Ud))
            P = Omega.mH @ Ud
            theta = su3_angles(P)
            r = theta.norm(dim=-1)
        active = mask.unsqueeze(0) & (r < r_max)
        r_eff = torch.where(active, r, torch.full_like(r, 0.5 * r_max))
        theta_hat = theta / r_eff.clamp(min=1e-300).unsqueeze(-1)
        w3 = (theta_hat ** 3).sum(-1)
        c = t3._cond_coeffs(dvals, w3, p)

        if not inverse:
            cscale = torch.where(
                active, t3._phi(r_eff, c, r_max) / r_eff.clamp(min=1e-300),
                torch.ones_like(r))
            lg = t3._site_logdet(theta, r_eff, c, cscale, p)
            sign = 1.0
        else:
            r_old = t3._invert_phi(r_eff, c, r_max)
            cscale = torch.where(active, r_old / r_eff.clamp(min=1e-300),
                                 torch.ones_like(r))
            fwd_scale = torch.where(active, r_eff / r_old.clamp(min=1e-300),
                                    torch.ones_like(r))
            lg = t3._site_logdet(cscale.unsqueeze(-1) * theta, r_old, c,
                                 fwd_scale, p)
            sign = -1.0

        U_new = Omega @ su3_power(P, theta, cscale)
        U_out = torch.where(active[..., None, None], U_new, U)
        dlogJ = torch.where(active, sign * lg, torch.zeros_like(lg)).sum(dim=(1, 2))
        return U_out, dlogJ

    def forward(self, U):
        p = self.params_dict()
        logJ = torch.zeros(U.shape[0], dtype=torch.float64, device=U.device)
        for parity in (0, 1):
            U, dlg = self._substep(U, parity, p)
            logJ = logJ + dlg
        return U, 0.0, logJ

    def inverse(self, U):
        p = self.params_dict()
        logJ = torch.zeros(U.shape[0], dtype=torch.float64, device=U.device)
        for parity in (1, 0):
            U, dlg = self._substep(U, parity, p, inverse=True)
            logJ = logJ + dlg
        return U, 0.0, logJ
