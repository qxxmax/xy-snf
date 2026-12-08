"""
SU(N)-equivariant geodesic-staple transport layer with analytic inverse and
analytic log-Jacobian, for a Stochastic Normalizing Flow on the 2D principal
chiral model (PCM),

    S = -(beta/N) sum_{x,mu} Re Tr( U_x^dag U_{x+mu} ),   U_x in SU(N),

with global symmetry U_x -> V U_x W^dag, (V, W) in SU(N) x SU(N).

The layer (one checkerboard half-step; the staple field is frozen):

    Sigma_x = sum_mu ( U_{x+mu} + U_{x-mu} )                     (frozen shell)
    Omega_x = argmax_{U in SU(N)} Re Tr( U^dag Sigma_x )         (SU-polar factor)
    X_x     = log( Omega_x^dag U_x )  in su(N)   (minimal-norm branch)
    r       = ||X_x||,  ||X||^2 = -Tr(X^2) = sum_j theta_j^2
    U'_x    = Omega_x exp( (phi(r)/r) X_x )      for r < r_max,  else  U'_x = U_x

phi : [0, r_max] -> [0, r_max] is a learned strictly monotone profile with
phi(0)=0, phi(r_max)=r_max, phi'(0)=phi'(r_max)=1 (C^1 gluing to the identity
at the center and at the boundary sphere), conditioned only on the two-sided
invariants: the singular values of Sigma_x and the normalized eigen-angle
spectrum theta_hat = theta/r of Omega_x^dag U_x (both invariant under the
layer itself, which is what makes the conditioning invertible).

Log-Jacobian with respect to Haar (derivation in theory/transport_sun.tex):

    log J = log phi'(r) + (d-1) log( phi(r)/r )
            + log det dexp_{h(X)} - log det dexp_X,        d = dim su(N) = N^2-1,
    log det dexp_X = sum_{j<k} 2 log[ sin(w_jk/2) / (w_jk/2) ],  w_jk = theta_j - theta_k.

Work accounting (merge point): this logJ enters the generalized work with
coefficient 1, exactly as in snf_xy/flow.py (W = S_t - S_0 - Q - logJ).  It is
the Jacobian in *intrinsic real coordinates* on SU(N)^V w.r.t. Haar; do NOT
apply the factor 2 used by complex-ambient-coordinate gauge codes.

No su3/pcm3.py existed when this file was written, so the minimal helpers
(sun_basis, random_su, staple_sum) are defined here; if a pcm3.py appears,
its Haar sampler / staple should replace them (identical conventions:
lattice tensors (B, L, L, N, N) complex128, action as above).

Everything is float64/complex128 and CPU-only by design (tiny lattices).
"""

import math

import torch

RDTYPE = torch.float64
CDTYPE = torch.complex128
TWOPI = 2.0 * math.pi
R_INJ_COEFF = math.pi * math.sqrt(2.0)  # injectivity radius of SU(N), metric -Tr(XY)


# ----------------------------------------------------------------------------
# su(N) basis and Haar sampling
# ----------------------------------------------------------------------------

def sun_basis(N):
    """Orthonormal basis (d, N, N) of su(N), real inner product
    <A,B> = Re Tr(A B^dag) = -Tr(AB); so Tr(T_a T_b^dag) = delta_ab."""
    out = []
    s2 = 1.0 / math.sqrt(2.0)
    for j in range(N):
        for k in range(j + 1, N):
            E = torch.zeros(N, N, dtype=CDTYPE)
            E[j, k] = s2
            E[k, j] = -s2
            out.append(E)
            F = torch.zeros(N, N, dtype=CDTYPE)
            F[j, k] = 1j * s2
            F[k, j] = 1j * s2
            out.append(F)
    for m in range(1, N):
        v = torch.zeros(N, dtype=RDTYPE)
        v[:m] = 1.0
        v[m] = -float(m)
        v = v / v.norm()
        out.append(torch.diag(1j * v.to(CDTYPE)))
    return torch.stack(out)  # (N^2-1, N, N)


def random_su(shape, N, gen):
    """Haar-distributed SU(N) tensors of shape ``shape + (N, N)``."""
    z = torch.complex(
        torch.randn(*shape, N, N, dtype=RDTYPE, generator=gen),
        torch.randn(*shape, N, N, dtype=RDTYPE, generator=gen),
    ) / math.sqrt(2.0)
    q, r = torch.linalg.qr(z)
    diag = torch.diagonal(r, dim1=-2, dim2=-1)
    q = q * (diag / diag.abs()).unsqueeze(-2)          # Haar on U(N)
    det = torch.linalg.det(q)
    q = q * torch.exp(-1j * torch.angle(det) / N).unsqueeze(-1).unsqueeze(-1)
    return q


# ----------------------------------------------------------------------------
# The SU(N) staple maximizer  Omega = argmax Re Tr(U^dag Sigma)
# ----------------------------------------------------------------------------
#
# SVD Sigma = A diag(d) B^dag, d_1 >= ... >= d_N >= 0, delta = arg det(A B^dag).
# Reduction (proved in transport_sun.tex): the maximizer is
# Omega = A diag(e^{i phi}) B^dag with phi solving
#     max sum_i d_i cos(phi_i)   s.t.  sum_i phi_i = -delta (mod 2pi).
# Stationarity: d_i sin(phi_i) = lambda for all i.  With sigma = |delta|
# reduced to [0, pi] and s_c = sum_i arcsin(d_min / d_i):
#   sigma <= s_c  (branch A): phi_i = -sgn(delta) arcsin(lambda/d_i), lambda the
#                 unique root of F(lambda) = sum_i arcsin(lambda/d_i) = sigma;
#   sigma  > s_c  (branch B): the angle of the SMALLEST singular value is obtuse,
#                 phi_min = -sgn(delta) (pi - arcsin(lambda/d_min)), the others
#                 acute, lambda the unique root of
#                 G(lambda) = sum_{i<N} arcsin(lambda/d_i) + pi - arcsin(lambda/d_min)
#                 on the decreasing part of G (G is unimodal; the second-order
#                 condition for a maximum is exactly G'(lambda) <= 0).
# Uniform division by det^{1/N} is optimal only for delta = 0 or all d_i equal.


def _phase_solve(d, s):
    """d: (..., N) singular values sorted descending; s: (...) target phase sum
    in (-pi, pi].  Returns phi (..., N) with sum(phi) = s (mod 2pi) maximizing
    sum d_i cos(phi_i)."""
    N = d.shape[-1]
    sgn = torch.where(s >= 0, 1.0, -1.0).to(d.dtype)
    sig = s.abs()
    dmin = d[..., -1]
    tiny = dmin <= 1e-13 * d[..., 0].clamp(min=1e-300)

    ratio_min = (dmin.unsqueeze(-1) / d.clamp(min=1e-300)).clamp(max=1.0)
    s_c = torch.arcsin(ratio_min).sum(-1)
    use_A = sig <= s_c

    def F(lam):  # branch A constraint function, increasing in lam
        return torch.arcsin((lam.unsqueeze(-1) / d.clamp(min=1e-300)).clamp(-1.0, 1.0)).sum(-1)

    def G(lam):  # branch B constraint function (obtuse angle at the min)
        a = torch.arcsin((lam.unsqueeze(-1) / d.clamp(min=1e-300)).clamp(-1.0, 1.0))
        return a[..., :-1].sum(-1) + math.pi - a[..., -1]

    def Gp_sign(lam):  # sign of G'(lam) = sum_{i<N} (d_i^2-l^2)^{-1/2} - (dmin^2-l^2)^{-1/2}
        p = (d[..., :-1] ** 2 - lam.unsqueeze(-1) ** 2).clamp(min=1e-300).rsqrt().sum(-1)
        q = (dmin ** 2 - lam ** 2).clamp(min=1e-300).rsqrt()
        return p - q

    hi_cap = dmin * (1.0 - 1e-15)

    # branch A: bisection for F(lam) = sig on [0, dmin]
    lo = torch.zeros_like(dmin)
    hi = hi_cap.clone()
    for _ in range(100):
        mid = 0.5 * (lo + hi)
        below = F(mid) < sig
        lo = torch.where(below, mid, lo)
        hi = torch.where(below, hi, mid)
    lamA = 0.5 * (lo + hi)

    # branch B: locate the peak of G (G' has a single + -> - sign change),
    # then bisect G(lam) = sig on the decreasing segment [lam_peak, dmin].
    lo = torch.zeros_like(dmin)
    hi = hi_cap.clone()
    for _ in range(100):
        mid = 0.5 * (lo + hi)
        pos = Gp_sign(mid) > 0
        lo = torch.where(pos, mid, lo)
        hi = torch.where(pos, hi, mid)
    lam_peak = torch.where(Gp_sign(torch.zeros_like(dmin)) > 0, 0.5 * (lo + hi),
                           torch.zeros_like(dmin))
    lo = lam_peak.clone()
    hi = hi_cap.clone()
    for _ in range(100):
        mid = 0.5 * (lo + hi)
        above = G(mid) > sig  # G decreasing here
        lo = torch.where(above, mid, lo)
        hi = torch.where(above, hi, mid)
    lamB = 0.5 * (lo + hi)

    lam = torch.where(use_A, lamA, lamB)
    phi = torch.arcsin((lam.unsqueeze(-1) / d.clamp(min=1e-300)).clamp(-1.0, 1.0))
    phiB_last = math.pi - phi[..., -1]
    phi_last = torch.where(use_A, phi[..., -1], phiB_last)
    phi = torch.cat([phi[..., :-1], phi_last.unsqueeze(-1)], dim=-1)

    # singular Sigma (d_min ~ 0): the null direction absorbs the whole phase
    phi_tiny = torch.zeros_like(phi)
    phi_tiny[..., -1] = sig
    phi = torch.where(tiny.unsqueeze(-1), phi_tiny, phi)

    return sgn.unsqueeze(-1) * phi


def su_polar(sigma):
    """Omega = argmax_{U in SU(N)} Re Tr(U^dag Sigma).  Returns (Omega, dvals,
    value); dvals are the singular values (descending), value = Re Tr(Omega^dag Sigma).
    Equivariant: su_polar(V Sigma W^dag) = V su_polar(Sigma) W^dag."""
    A, dvals, Bh = torch.linalg.svd(sigma)
    delta = torch.angle(torch.linalg.det(A @ Bh))          # in (-pi, pi]
    phi = _phase_solve(dvals, -delta)
    Omega = (A * torch.exp(1j * phi.to(CDTYPE)).unsqueeze(-2)) @ Bh
    value = (dvals * torch.cos(phi)).sum(-1)
    return Omega, dvals, value


# ----------------------------------------------------------------------------
# Minimal-norm logarithm on SU(N)
# ----------------------------------------------------------------------------
#
# Eigen-angles of a special unitary matrix sum to 0 mod 2pi.  Principal angles
# theta_j in (-pi, pi] give sum = 2 pi m; subtracting 2pi from the m largest
# (m>0) or adding 2pi to the |m| smallest (m<0) restores the trace-zero branch
# and yields the minimal-norm logarithm whenever ||theta|| < pi sqrt(2) (the
# injectivity radius; uniqueness is proved in transport_sun.tex, and the test
# suite checks minimality against an explicit enumeration of branch shifts).


def _fix_branch(theta):
    N = theta.shape[-1]
    m = torch.round(theta.sum(-1) / TWOPI)
    order = torch.argsort(theta, dim=-1, descending=True)
    rank = torch.empty_like(order)
    rank.scatter_(-1, order, torch.arange(N, device=theta.device).expand_as(order))
    m_pos = m.clamp(min=0).unsqueeze(-1)
    m_neg = (-m).clamp(min=0).unsqueeze(-1)
    theta = theta - TWOPI * (rank < m_pos) + TWOPI * (rank >= N - m_neg)
    return theta


def sun_log_spectral(U):
    """Minimal-norm log of U in SU(N).  Returns (X, theta, V, Vinv) with
    U = V diag(e^{i theta}) V^{-1} and X = V diag(i theta) V^{-1} projected
    exactly onto su(N)."""
    w, V = torch.linalg.eig(U)
    theta = _fix_branch(torch.angle(w))
    Vinv = torch.linalg.inv(V)
    X = (V * (1j * theta.to(CDTYPE)).unsqueeze(-2)) @ Vinv
    X = 0.5 * (X - X.mH)
    N = U.shape[-1]
    tr = torch.diagonal(X, dim1=-2, dim2=-1).sum(-1) / N
    X = X - tr.unsqueeze(-1).unsqueeze(-1) * torch.eye(N, dtype=CDTYPE, device=U.device)
    return X, theta, V, Vinv


# ----------------------------------------------------------------------------
# det dexp: analytic product formula and brute-force matrix evaluation
# ----------------------------------------------------------------------------

def _lsinc(x):
    """log( sin(x)/x ), stable near x=0 (series) and exact elsewhere; |x| < pi."""
    small = x.abs() < 1e-2
    xs = torch.where(small, torch.zeros_like(x), x)
    x2 = x * x
    series = -x2 / 6.0 * (1.0 + x2 / 30.0 * (1.0 + 2.0 * x2 / 21.0))
    exact = torch.log(torch.sin(xs) / torch.where(small, torch.ones_like(x), xs))
    return torch.where(small, series, exact)


def dexp_logdet(theta):
    """log det dexp_X = sum_{j<k} 2 log[ sin(w/2)/(w/2) ], w = theta_j - theta_k.
    Valid for max_j theta_j - min_j theta_j < 2 pi (inside the first conjugate
    locus); the Cartan directions contribute log 1 = 0."""
    N = theta.shape[-1]
    j, k = torch.triu_indices(N, N, offset=1)
    w = theta[..., j] - theta[..., k]
    return (2.0 * _lsinc(0.5 * w)).sum(-1)


def dexp_operator_bruteforce(X, basis):
    """T(X) = (1 - exp(-ad_X))/ad_X as an explicit d x d real matrix in the
    orthonormal basis, via the everywhere-convergent series
    T = sum_{k>=0} (-M)^k / (k+1)!,  M_ab = <T_a, [X, T_b]>."""
    d = basis.shape[0]
    comm = torch.einsum('ij,bjk->bik', X, basis) - torch.einsum('bij,jk->bik', basis, X)
    M = torch.einsum('aij,bij->ab', basis.conj(), comm).real  # <T_a,[X,T_b]> = Re Tr(T_a^dag [X,T_b])
    T = torch.eye(d, dtype=RDTYPE)
    term = torch.eye(d, dtype=RDTYPE)
    for k in range(1, 60):
        term = (-M) @ term / (k + 1.0)
        T = T + term
    return T


# ----------------------------------------------------------------------------
# Monotone radial profile phi(r) = r + sum_k c_k sin(k pi r / r_max)
# ----------------------------------------------------------------------------
#
# Constraints (derived in transport_sun.tex):
#   phi(0)=0 and phi(r_max)=r_max            automatic for the sine family;
#   phi'(0)=1  <=>  sum_k k c_k (odd k) = -(even k part) ... i.e. sum_k k c_k = 0;
#   phi'(r_max)=1  <=>  sum_k (-1)^k k c_k = 0.
#   Together: sum over odd k of k c_k = 0 and sum over even k of k c_k = 0.
#   Monotonicity: |phi'-1| <= (pi/r_max) sum_k k |c_k| =: t, so t < 1 suffices;
#   we rescale c <- c * alpha/(alpha + t) which enforces t' < alpha < 1.


def _project_coeffs(craw, r_max, alpha=0.9):
    K = craw.shape[-1]
    kk = torch.arange(1, K + 1, dtype=RDTYPE, device=craw.device)
    c = craw.clone()
    odd = torch.zeros_like(c[..., 0])
    even = torch.zeros_like(c[..., 0])
    for k in range(3, K + 1, 2):
        odd = odd + k * c[..., k - 1]
    for k in range(4, K + 1, 2):
        even = even + k * c[..., k - 1]
    c = torch.cat([(-odd).unsqueeze(-1), (-even / 2.0).unsqueeze(-1), c[..., 2:]], dim=-1)
    t = (math.pi / r_max) * (kk * c.abs()).sum(-1, keepdim=True)
    c = c * (alpha / (alpha + t))
    return c


def _phi(r, c, r_max):
    K = c.shape[-1]
    kk = torch.arange(1, K + 1, dtype=RDTYPE, device=r.device)
    return r + (c * torch.sin(kk * math.pi * r.unsqueeze(-1) / r_max)).sum(-1)


def _dphi(r, c, r_max):
    K = c.shape[-1]
    kk = torch.arange(1, K + 1, dtype=RDTYPE, device=r.device)
    return 1.0 + (c * (kk * math.pi / r_max) *
                  torch.cos(kk * math.pi * r.unsqueeze(-1) / r_max)).sum(-1)


def _phi_over_r(r, c, r_max):
    """phi(r)/r evaluated stably at r -> 0 via sin(k pi r/r_max)/r = (k pi/r_max) sinc(k r/r_max)."""
    K = c.shape[-1]
    kk = torch.arange(1, K + 1, dtype=RDTYPE, device=r.device)
    return 1.0 + (c * (kk * math.pi / r_max) *
                  torch.sinc(kk * r.unsqueeze(-1) / r_max)).sum(-1)


def _invert_phi(rp, c, r_max):
    """Solve phi(r) = rp on [0, r_max]; phi is strictly increasing (phi' >= 1-alpha)."""
    lo = torch.zeros_like(rp)
    hi = torch.full_like(rp, r_max)
    for _ in range(90):
        mid = 0.5 * (lo + hi)
        below = _phi(mid, c, r_max) < rp
        lo = torch.where(below, mid, lo)
        hi = torch.where(below, hi, mid)
    r = 0.5 * (lo + hi)
    for _ in range(3):  # Newton polish
        r = (r - (_phi(r, c, r_max) - rp) / _dphi(r, c, r_max)).clamp(min=0.0, max=r_max)
    return r


# ----------------------------------------------------------------------------
# Conditioner on the two-sided invariants
# ----------------------------------------------------------------------------
#
# phi may depend only on quantities that are (i) invariant under global
# U -> V U W^dag and (ii) unchanged by the layer itself (so the inverse can
# recompute them).  We use the singular values d_i(Sigma) (Sigma frozen) and
# the normalized direction spectrum theta_hat = theta/r, encoded for N<=3 by
# its only independent invariant w3 = sum_j theta_hat_j^3 = Re[i Tr(Xhat^3)]
# (identically 0 for SU(2)).  r itself is the transformed variable, not a
# conditioner input.


def make_layer_params(N, K=4, r_max=None, cond_scale=0.25, hidden=8, seed=0):
    if r_max is None:
        r_max = 0.99 * R_INJ_COEFF
    gen = torch.Generator().manual_seed(seed)
    fdim = N + 1  # (d_2/d_1, ..., d_N/d_1, d_1/(2N), w3)
    W1 = torch.randn(fdim, hidden, dtype=RDTYPE, generator=gen) / math.sqrt(fdim)
    b1 = 0.3 * torch.randn(hidden, dtype=RDTYPE, generator=gen)
    W2 = torch.randn(hidden, K, dtype=RDTYPE, generator=gen) / math.sqrt(hidden)
    return {
        'N': N, 'K': K, 'r_max': float(r_max), 'alpha': 0.9,
        'cond_scale': float(cond_scale), 'W1': W1, 'b1': b1, 'W2': W2,
    }


def _cond_coeffs(dvals, w3, params):
    d1 = dvals[..., 0].clamp(min=1e-300)
    feats = [dvals[..., i] / d1 for i in range(1, params['N'])]
    feats.append(d1 / (2.0 * params['N']))
    feats.append(w3)
    f = torch.stack(feats, dim=-1)
    h = torch.tanh(f @ params['W1'] + params['b1'])
    craw = (h @ params['W2']) * params['cond_scale']
    return _project_coeffs(craw, params['r_max'], params['alpha'])


# ----------------------------------------------------------------------------
# Lattice layer (checkerboard half-step)
# ----------------------------------------------------------------------------

def staple_sum(U):
    """Sigma_x = sum_mu (U_{x+mu} + U_{x-mu}) on a (B, L, L, N, N) periodic field."""
    s = torch.zeros_like(U)
    for dim in (1, 2):
        s = s + torch.roll(U, 1, dims=dim) + torch.roll(U, -1, dims=dim)
    return s


def checkerboard_mask(L1, L2, parity, device=None):
    ii = torch.arange(L1, device=device).unsqueeze(1)
    jj = torch.arange(L2, device=device).unsqueeze(0)
    return ((ii + jj) % 2 == parity)


def _site_logdet(theta, r_eff, c, cscale, params):
    d = params['N'] ** 2 - 1
    lg = torch.log(_dphi(r_eff, c, params['r_max']))
    lg = lg + (d - 1) * torch.log(_phi_over_r(r_eff, c, params['r_max']))
    lg = lg + dexp_logdet(cscale.unsqueeze(-1) * theta) - dexp_logdet(theta)
    return lg


def transport_forward(U, parity, params):
    """One checkerboard half-step.  U: (B, L, L, N, N).  Returns (U', logJ)
    with logJ: (B,), the log-Jacobian w.r.t. Haar on the active sites."""
    B, L1, L2, N, _ = U.shape
    mask = checkerboard_mask(L1, L2, parity, U.device)

    sigma = staple_sum(U)
    Omega, dvals, _ = su_polar(sigma)
    X, theta, V, Vinv = sun_log_spectral(Omega.mH @ U)
    r = theta.norm(dim=-1)

    active = mask.unsqueeze(0) & (r < params['r_max'])
    r_eff = torch.where(active, r, 0.5 * params['r_max'])  # NaN-safe dummy off-mask
    theta_hat = theta / r_eff.clamp(min=1e-300).unsqueeze(-1)
    w3 = (theta_hat ** 3).sum(-1)
    c = _cond_coeffs(dvals, w3, params)

    cscale = torch.where(active, _phi(r_eff, c, params['r_max']) / r_eff.clamp(min=1e-300),
                         torch.ones_like(r))
    theta_new = cscale.unsqueeze(-1) * theta
    U_new = Omega @ ((V * torch.exp(1j * theta_new.to(CDTYPE)).unsqueeze(-2)) @ Vinv)
    U_out = torch.where(active.unsqueeze(-1).unsqueeze(-1), U_new, U)

    lg = _site_logdet(theta, r_eff, c, cscale, params)
    logJ = torch.where(active, lg, torch.zeros_like(lg)).sum(dim=(1, 2))
    return U_out, logJ


def transport_inverse(Up, parity, params):
    """Exact inverse of transport_forward (the staple field is frozen, so
    Omega is recomputed identically; theta_hat and the Sigma invariants are
    preserved by the forward map, so the conditioner sees the same inputs;
    only the 1D radius must be inverted).  Returns (U, logJ_inv = -logJ)."""
    B, L1, L2, N, _ = Up.shape
    mask = checkerboard_mask(L1, L2, parity, Up.device)

    sigma = staple_sum(Up)
    Omega, dvals, _ = su_polar(sigma)
    Xp, theta_p, V, Vinv = sun_log_spectral(Omega.mH @ Up)
    rp = theta_p.norm(dim=-1)

    active = mask.unsqueeze(0) & (rp < params['r_max'])
    rp_eff = torch.where(active, rp, 0.5 * params['r_max'])
    theta_hat = theta_p / rp_eff.clamp(min=1e-300).unsqueeze(-1)
    w3 = (theta_hat ** 3).sum(-1)
    c = _cond_coeffs(dvals, w3, params)

    r = _invert_phi(rp_eff, c, params['r_max'])
    cscale = torch.where(active, r / rp_eff.clamp(min=1e-300), torch.ones_like(rp))
    theta_old = cscale.unsqueeze(-1) * theta_p
    U_old = Omega @ ((V * torch.exp(1j * theta_old.to(CDTYPE)).unsqueeze(-2)) @ Vinv)
    U_out = torch.where(active.unsqueeze(-1).unsqueeze(-1), U_old, Up)

    fwd_scale = torch.where(active, rp_eff / r.clamp(min=1e-300), torch.ones_like(rp))
    lg = _site_logdet(theta_old, r, c, fwd_scale, params)
    logJ_inv = torch.where(active, -lg, torch.zeros_like(lg)).sum(dim=(1, 2))
    return U_out, logJ_inv


def transport_layer_forward(U, params):
    logJ = torch.zeros(U.shape[0], dtype=RDTYPE, device=U.device)
    for parity in (0, 1):
        U, dlg = transport_forward(U, parity, params)
        logJ = logJ + dlg
    return U, logJ


def transport_layer_inverse(U, params):
    logJ = torch.zeros(U.shape[0], dtype=RDTYPE, device=U.device)
    for parity in (1, 0):
        U, dlg = transport_inverse(U, parity, params)
        logJ = logJ + dlg
    return U, logJ


# ----------------------------------------------------------------------------
# Eigendecomposition-free forward map (for the autograd Jacobian test)
# ----------------------------------------------------------------------------
#
# torch.linalg.eig backward is fragile, so the decisive autograd test runs the
# SAME map written with matrix functions only: principal matrix log by inverse
# scaling-and-squaring (Denman-Beavers square roots + Mercator series) and
# torch.linalg.matrix_exp.  The two paths agree wherever the principal log is
# the minimal-norm log, i.e. when all eigen-angles of Omega^dag U and of the
# warped point stay in (-pi, pi); the tests construct configurations in that
# region (r <= 0.9 r_max with r_max <= 3.2 keeps |theta_j| <= sqrt(2/3) r < pi).


def _matsqrt_db(M, iters=22):
    Y, Z = M, torch.eye(M.shape[-1], dtype=M.dtype, device=M.device).expand_as(M)
    for _ in range(iters):
        Y, Z = 0.5 * (Y + torch.linalg.inv(Z)), 0.5 * (Z + torch.linalg.inv(Y))
    return Y


def matlog_iss(M, n_sqrt=6, n_series=24):
    for _ in range(n_sqrt):
        M = _matsqrt_db(M)
    E = M - torch.eye(M.shape[-1], dtype=M.dtype, device=M.device)
    out = torch.zeros_like(M)
    term = torch.eye(M.shape[-1], dtype=M.dtype, device=M.device).expand_as(M)
    for k in range(1, n_series + 1):
        term = term @ E
        out = out + ((-1.0) ** (k + 1) / k) * term
    return out * (2.0 ** n_sqrt)


def transport_forward_matfunc(U, parity, params):
    """transport_forward without eigendecompositions (principal-branch region)."""
    B, L1, L2, N, _ = U.shape
    mask = checkerboard_mask(L1, L2, parity, U.device)

    sigma = staple_sum(U)
    Omega, dvals, _ = su_polar(sigma)  # constants w.r.t. active sites (frozen shell)
    X = matlog_iss(Omega.mH.detach() @ U)
    X = 0.5 * (X - X.mH)
    tr = torch.diagonal(X, dim1=-2, dim2=-1).sum(-1) / N
    X = X - tr.unsqueeze(-1).unsqueeze(-1) * torch.eye(N, dtype=CDTYPE, device=U.device)

    r = X.flatten(-2).norm(dim=-1)  # ||X||_F = sqrt(-Tr X^2)
    active = mask.unsqueeze(0) & (r < params['r_max'])
    r_eff = torch.where(active, r, 0.5 * params['r_max'])
    Xhat = X / r_eff.clamp(min=1e-300).unsqueeze(-1).unsqueeze(-1).to(CDTYPE)
    w3 = (1j * torch.diagonal(Xhat @ Xhat @ Xhat, dim1=-2, dim2=-1).sum(-1)).real
    c = _cond_coeffs(dvals.detach(), w3, params)

    cscale = torch.where(active, _phi(r_eff, c, params['r_max']) / r_eff.clamp(min=1e-300),
                         torch.ones_like(r))
    U_new = Omega.detach() @ torch.linalg.matrix_exp(cscale.unsqueeze(-1).unsqueeze(-1).to(CDTYPE) * X)
    return torch.where(active.unsqueeze(-1).unsqueeze(-1), U_new, U)


# ----------------------------------------------------------------------------
# Cost note
# ----------------------------------------------------------------------------
# Per site and per half-step: one 3x3 complex SVD (~5e2 flops), one scalar
# root-find for the determinant phase (~1e2 bisection steps of ~10 flops,
# fully vectorized), one 3x3 eigendecomposition (~5e2 flops), and ~5 3x3
# matrix products (~1e3 flops): ~3-5e3 flops/site, against ~2e1 flops/site
# for the O(2) layer -- a factor ~1e2-2e2, still O(V) and embarrassingly
# parallel, negligible against the stochastic-kernel cost at equal step count.
# The inverse adds one vectorized 1D root-find (~1e2 scalar iterations).
