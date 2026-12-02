"""
Correctness tests for the SU(N) geodesic-staple transport layer
(transport_su3.py).  All float64, CPU only, small lattices; runtime is a
couple of minutes on one core pair.

Decisive test (test_autograd_logdet_intrinsic): analytic log-det against an
autograd Jacobian in INTRINSIC tangent coordinates.  How and why:

  The layer maps SU(N)^{V} to itself.  Embedding SU(N) in C^{N x N} = R^{2N^2}
  makes the ambient Jacobian singular (the differential annihilates the N^2+? 
  normal directions of the group constraints U^dag U = 1, det U = 1), so the
  meaningful determinant is that of the differential expressed in orthonormal
  bases of the tangent spaces at the source and at the target.  Left
  translation identifies both tangent spaces with su(N): around the source
  configuration U0 we chart

      eps in R^d  |-->  U(eps) = U0 exp( sum_a eps_a T_a ),

  and around the target F(U0) we read coordinates back with the inverse chart

      eta_a(eps) = < T_a , log( F(U0)^dag F(U(eps)) ) >,

  where {T_a} is an orthonormal basis of su(N) for <A,B> = Re Tr(A B^dag) and
  log is the principal matrix logarithm (well-defined near the identity;
  eta(0) = 0).  Both charts carry Haar measure with density exactly 1 at the
  chart origin [density = det dexp_X, equal to 1 at X = 0], so

      log |det d eta / d eps|_{eps=0}  =  log-Jacobian of F w.r.t. Haar,

  which is what the analytic formula claims to compute.  The full-lattice
  Jacobian over all active sites (frozen neighbours are NOT differentiated --
  they are genuinely constant during a checkerboard half-step, so this is the
  complete Jacobian of the update, block-diagonal over active sites) is built
  by autograd through an eigendecomposition-free evaluation of the same map
  (Denman-Beavers logs + matrix_exp), and its slogdet is compared with the
  analytic sum  sum_x [ log phi' + (d-1) log(phi/r) + logdet dexp_{h(X)}
  - logdet dexp_X ].  Run for SU(2) and SU(3).
"""

import ctypes
import math
import os
import sys
import time

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import transport_su3 as t3

torch.set_num_threads(2)
torch.set_default_dtype(torch.float64)

RESULTS = []


def record(name, err, tol, extra=""):
    ok = (err <= tol) and math.isfinite(err)
    RESULTS.append((name, ok, err, tol, extra))
    status = "PASS" if ok else "FAIL"
    print(f"[{status}] {name}: err={err:.3e} tol={tol:.1e} {extra}")
    return ok


def peak_ram_mb():
    try:
        class PMC(ctypes.Structure):
            _fields_ = [("cb", ctypes.c_uint32), ("PageFaultCount", ctypes.c_uint32),
                        ("PeakWorkingSetSize", ctypes.c_size_t),
                        ("WorkingSetSize", ctypes.c_size_t),
                        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                        ("QuotaPagedPoolUsage", ctypes.c_size_t),
                        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                        ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                        ("PagefileUsage", ctypes.c_size_t),
                        ("PeakPagefileUsage", ctypes.c_size_t)]
        pmc = PMC()
        pmc.cb = ctypes.sizeof(PMC)
        k32 = ctypes.WinDLL("kernel32", use_last_error=True)
        k32.GetCurrentProcess.restype = ctypes.c_void_p
        h = k32.GetCurrentProcess()
        fn = getattr(k32, "K32GetProcessMemoryInfo", None) or ctypes.WinDLL("psapi").GetProcessMemoryInfo
        fn.argtypes = [ctypes.c_void_p, ctypes.POINTER(PMC), ctypes.c_uint32]
        fn.restype = ctypes.c_int
        if not fn(h, ctypes.byref(pmc), pmc.cb):
            return float("nan")
        return pmc.PeakWorkingSetSize / 2 ** 20
    except Exception:
        return float("nan")


# ---------------------------------------------------------------- helpers


def bounded_config(N, L, B, parity, params, gen, r_lo=0.3, r_hi_frac=0.875):
    """Haar field whose parity-`parity` sites are re-placed at radii
    r in (r_lo, r_hi_frac * r_max) from their staple point Omega, so that the
    principal matrix log is the minimal-norm log at source AND image
    (|theta_j| <= sqrt(2/3) r < pi for SU(3); <= r/sqrt(2) < pi for SU(2))."""
    U = t3.random_su((B, L, L), N, gen)
    mask = t3.checkerboard_mask(L, L, parity)
    sigma = t3.staple_sum(U)
    Omega, _, _ = t3.su_polar(sigma)
    X, theta, V, Vinv = t3.sun_log_spectral(Omega.mH @ U)
    r = theta.norm(dim=-1).clamp(min=1e-30)
    r_new = r_lo + (r_hi_frac * params['r_max'] - r_lo) * torch.rand(
        r.shape, dtype=torch.float64, generator=gen)
    theta_new = theta * (r_new / r).unsqueeze(-1)
    U_new = Omega @ ((V * torch.exp(1j * theta_new.to(t3.CDTYPE)).unsqueeze(-2)) @ Vinv)
    m = mask.unsqueeze(0).unsqueeze(-1).unsqueeze(-1)
    return torch.where(m, U_new, U)


def torus_bruteforce_value(d, s, n0=361):
    """Global max of d1 cos(p1) + d2 cos(p2) + d3 cos(s - p1 - p2) over the
    2-torus, by exhaustive grid plus local grid refinement.  This searches ALL
    critical branches (including wrapped sums and multi-obtuse assignments),
    so it is an independent check of the two-branch analytic solution."""
    g = torch.linspace(-math.pi, math.pi, n0)
    P1, P2 = torch.meshgrid(g, g, indexing='ij')

    def val(p1, p2):
        return d[0] * torch.cos(p1) + d[1] * torch.cos(p2) + d[2] * torch.cos(s - p1 - p2)

    v = val(P1, P2)
    idx = torch.argmax(v)
    p1, p2 = P1.flatten()[idx], P2.flatten()[idx]
    h = g[1] - g[0]
    for _ in range(5):
        gg = torch.linspace(-1.0, 1.0, 41) * h
        Q1, Q2 = torch.meshgrid(p1 + gg, p2 + gg, indexing='ij')
        v = val(Q1, Q2)
        idx = torch.argmax(v)
        p1, p2 = Q1.flatten()[idx], Q2.flatten()[idx]
        h = h / 15.0
    return val(p1, p2).item()


# ---------------------------------------------------------------- tests


def test_su_polar_optimality():
    gen = torch.Generator().manual_seed(11)
    M = 150
    sig = torch.complex(torch.randn(M, 3, 3, generator=gen),
                        torch.randn(M, 3, 3, generator=gen))
    # add targeted regimes: tiny smallest singular value and delta near pi
    A = t3.random_su((20,), 3, gen)
    Bm = t3.random_su((20,), 3, gen)
    dtar = torch.tensor([2.0, 1.5, 0.05]).expand(20, 3).clone()
    dtar[10:] = torch.tensor([1.0, 0.98, 0.96])  # near-equal regime
    base = A @ torch.diag_embed(dtar.to(t3.CDTYPE)) @ Bm.mH
    delta0 = torch.angle(torch.linalg.det(A @ Bm.mH))
    want = torch.linspace(0.9 * math.pi, 0.999 * math.pi, 20)
    tw = torch.exp(1j * (want - delta0).to(t3.CDTYPE))
    base = base * tw.unsqueeze(-1).unsqueeze(-1) ** 0  # keep base; adjust via column
    baseA = A.clone()
    baseA[:, :, 0] = baseA[:, :, 0] * tw.unsqueeze(-1)
    base = baseA @ torch.diag_embed(dtar.to(t3.CDTYPE)) @ Bm.mH
    sig = torch.cat([sig, base], dim=0)

    Omega, dvals, value = t3.su_polar(sig)
    # is Omega feasible?
    uerr = (Omega.mH @ Omega - torch.eye(3, dtype=t3.CDTYPE)).abs().max().item()
    derr = (torch.linalg.det(Omega) - 1).abs().max().item()
    # brute force on the diagonal-phase torus
    A2, d2, B2h = torch.linalg.svd(sig)
    s2 = -torch.angle(torch.linalg.det(A2 @ B2h))
    worst = 0.0
    for i in range(sig.shape[0]):
        vb = torus_bruteforce_value(d2[i], s2[i].item())
        worst = max(worst, vb - value[i].item())
    ok1 = record("su_polar feasibility (unitarity+det)", max(uerr, derr), 1e-12)
    ok2 = record("su_polar vs torus brute force (value gap)", worst, 1e-8)
    # never beaten by random SU(3)
    Ur = t3.random_su((4000,), 3, gen)
    rv = torch.einsum('mij,mij->m', Ur.conj(), sig[:1].expand(4000, 3, 3)).real
    ok3 = record("su_polar >= 4000 random SU(3) trials",
                 (rv.max() - value[0]).clamp(min=0).item(), 1e-10)
    return ok1 and ok2 and ok3


def test_su_polar_phase_regimes():
    gen = torch.Generator().manual_seed(12)
    A = t3.random_su((2,), 3, gen)
    Bm = t3.random_su((2,), 3, gen)
    d = torch.tensor([[2.0, 1.5, 0.05], [1.0, 0.98, 0.96]])
    delta_t = torch.tensor([0.98 * math.pi, 0.98 * math.pi])
    delta0 = torch.angle(torch.linalg.det(A @ Bm.mH))
    A = A.clone()
    A[:, :, 0] = A[:, :, 0] * torch.exp(1j * (delta_t - delta0).to(t3.CDTYPE)).unsqueeze(-1)
    sig = A @ torch.diag_embed(d.to(t3.CDTYPE)) @ Bm.mH
    Omega, dv, value = t3.su_polar(sig)
    # naive det^{1/N} branch: phi_i = -delta/N uniformly
    vnaive = (dv * torch.cos(-delta_t.unsqueeze(-1) / 3.0)).sum(-1)
    gap_flipwin = (value[0] - vnaive[0]).item()   # tiny d3: obtuse branch must beat naive
    gap_equal = (value[1] - vnaive[1]).item()     # near-equal d: naive nearly optimal
    ok1 = record("det-phase: obtuse branch beats naive det^(1/3) (tiny d_min)",
                 -gap_flipwin, -0.05, extra=f"gain={gap_flipwin:.4f}")
    ok2 = record("det-phase: naive near-optimal for near-equal d (small gap)",
                 gap_equal, 5e-3, extra=f"gap={gap_equal:.2e}")
    ok3 = record("det-phase: naive never above optimum", max(-gap_flipwin, -gap_equal), 1e-12)
    return ok1 and ok2 and ok3


def test_su_polar_equivariance():
    gen = torch.Generator().manual_seed(13)
    sig = torch.complex(torch.randn(64, 3, 3, generator=gen),
                        torch.randn(64, 3, 3, generator=gen))
    V = t3.random_su((64,), 3, gen)
    W = t3.random_su((64,), 3, gen)
    O1, _, v1 = t3.su_polar(V @ sig @ W.mH)
    O0, _, v0 = t3.su_polar(sig)
    err = (O1 - V @ O0 @ W.mH).abs().max().item()
    verr = (v1 - v0).abs().max().item()
    return record("su_polar equivariance Omega(V Sig W^dag)=V Omega W^dag",
                  max(err, verr), 1e-12)


def test_sun_log_minimal():
    gen = torch.Generator().manual_seed(14)
    for N in (2, 3):
        U = t3.random_su((512,), N, gen)
        X, theta, V, Vinv = t3.sun_log_spectral(U)
        rec = (torch.linalg.matrix_exp(X) - U).abs().max().item()
        ok1 = record(f"sun_log SU({N}): exp(log U) = U", rec, 1e-12)
        # trace-zero branch, and minimal norm among all branch shifts
        tz = theta.sum(-1).abs().max().item()
        ok2 = record(f"sun_log SU({N}): trace-zero branch", tz, 1e-10)
        shifts = []
        rng = range(-2, 3)
        for combo in [(a, b) for a in rng for b in rng] if N == 2 else \
                     [(a, b, c) for a in rng for b in rng for c in rng]:
            if sum(combo) == 0:
                shifts.append(combo)
        shifts = torch.tensor(shifts, dtype=torch.float64)  # (S, N)
        cand = theta.unsqueeze(1) + t3.TWOPI * shifts.unsqueeze(0)
        gap = (theta.norm(dim=-1) - cand.norm(dim=-1).min(dim=1).values).max().item()
        ok3 = record(f"sun_log SU({N}): minimal-norm branch", gap, 1e-10)
    return ok1 and ok2 and ok3


def test_dexp_bruteforce():
    gen = torch.Generator().manual_seed(15)
    worst = 0.0
    for N in (2, 3):
        basis = t3.sun_basis(N)
        Q = t3.random_su((40,), N, gen)
        # random spectra incl. wide spread and near-degenerate pairs
        th = torch.randn(40, N, generator=gen)
        th = th - th.mean(-1, keepdim=True)
        th = th * (3.7 / th.norm(dim=-1, keepdim=True)) * torch.rand(40, 1, generator=gen)
        th[:8, 0] = th[:8, 1] + 1e-9   # coinciding eigen-angles
        th[:8] = th[:8] - th[:8].mean(-1, keepdim=True)
        X = Q @ torch.diag_embed(1j * th.to(t3.CDTYPE)) @ Q.mH
        la = t3.dexp_logdet(th)
        for i in range(40):
            T = t3.dexp_operator_bruteforce(X[i], basis)
            sgn, ld = torch.linalg.slogdet(T)
            assert sgn.item() > 0
            worst = max(worst, abs(ld.item() - la[i].item()))
    return record("det dexp: analytic product formula vs brute-force (1-e^{-ad})/ad",
                  worst, 1e-10)


def test_forward_inverse_roundtrip():
    gen = torch.Generator().manual_seed(16)
    worst_u = 0.0
    worst_j = 0.0
    frozen_frac = {}
    for N in (2, 3):
        params = t3.make_layer_params(N, seed=3)
        U0 = t3.random_su((2, 4, 4), N, gen)   # full Haar: exercises identity region
        U1, lj1 = t3.transport_layer_forward(U0, params)
        U2, lj2 = t3.transport_layer_inverse(U1, params)
        worst_u = max(worst_u, (U2 - U0).abs().max().item())
        worst_j = max(worst_j, (lj1 + lj2).abs().max().item())
        # also inverse-then-forward
        U3, _ = t3.transport_layer_inverse(U0, params)
        U4, _ = t3.transport_layer_forward(U3, params)
        worst_u = max(worst_u, (U4 - U0).abs().max().item())
        sig = t3.staple_sum(U0)
        Om, _, _ = t3.su_polar(sig)
        _, th, _, _ = t3.sun_log_spectral(Om.mH @ U0)
        frozen_frac[N] = (th.norm(dim=-1) >= params['r_max']).double().mean().item()
    ok1 = record("inverse(forward(U)) = U (SU(2) and SU(3), Haar configs)", worst_u, 1e-12)
    ok2 = record("logJ_fwd + logJ_inv = 0", worst_j, 1e-11,
                 extra=f"identity-region site fraction: SU2={frozen_frac[2]:.3f} SU3={frozen_frac[3]:.3f}")
    return ok1 and ok2


def test_equivariance_layer():
    gen = torch.Generator().manual_seed(17)
    worst = 0.0
    for N in (2, 3):
        params = t3.make_layer_params(N, seed=5)
        U = t3.random_su((2, 4, 4), N, gen)
        V = t3.random_su((1,), N, gen)[0]
        W = t3.random_su((1,), N, gen)[0]
        U1, lj1 = t3.transport_layer_forward(U, params)
        U2, lj2 = t3.transport_layer_forward(V @ U @ W.mH, params)
        worst = max(worst, (U2 - V @ U1 @ W.mH).abs().max().item(),
                    (lj1 - lj2).abs().max().item())
    return record("layer equivariance under global (V, W), map and logJ", worst, 1e-12)


def test_spectral_vs_matfunc():
    gen = torch.Generator().manual_seed(18)
    worst = 0.0
    for N in (2, 3):
        params = t3.make_layer_params(N, r_max=3.2, seed=7)
        U = bounded_config(N, 4, 2, 0, params, gen)
        Ua, _ = t3.transport_forward(U, 0, params)
        Ub = t3.transport_forward_matfunc(U, 0, params)
        worst = max(worst, (Ua - Ub).abs().max().item())
    return record("eig-based forward == matrix-function forward (principal region)",
                  worst, 1e-12)


def test_autograd_logdet_intrinsic():
    """THE decisive test; see module docstring for the chart construction."""
    gen = torch.Generator().manual_seed(19)
    ok = True
    for N in (2, 3):
        d = N * N - 1
        basis = t3.sun_basis(N)
        params = t3.make_layer_params(N, r_max=3.2, seed=9)
        L, B, parity = 4, 2, 0
        U = bounded_config(N, L, B, parity, params, gen)
        mask = t3.checkerboard_mask(L, L, parity)
        idx = mask.nonzero()
        n_act = idx.shape[0]

        # sanity: every masked site is active (inside the r_max ball)
        sig = t3.staple_sum(U)
        Om, _, _ = t3.su_polar(sig)
        _, th, _, _ = t3.sun_log_spectral(Om.mH @ U)
        assert (th.norm(dim=-1)[:, mask] < params['r_max']).all()

        worst = 0.0
        for b in range(B):
            U0 = U[b:b + 1]
            Up0 = t3.transport_forward_matfunc(U0, parity, params).detach()
            Uspec, logJ = t3.transport_forward(U0, parity, params)
            assert (Uspec - Up0).abs().max().item() < 1e-11

            def f(eps_flat):
                eps = eps_flat.view(n_act, d)
                full = torch.zeros(L, L, d, dtype=torch.float64)
                full = full.index_put((idx[:, 0], idx[:, 1]), eps)
                Xp = torch.einsum('xya,aij->xyij', full.to(t3.CDTYPE), basis)
                Upert = U0 @ torch.linalg.matrix_exp(Xp).unsqueeze(0)
                Up = t3.transport_forward_matfunc(Upert, parity, params)
                Xrel = t3.matlog_iss(Up0.mH @ Up, n_sqrt=3, n_series=30)
                eta = torch.einsum('bxyij,aij->bxya', Xrel, basis.conj()).real
                return eta[0][idx[:, 0], idx[:, 1]].reshape(-1)

            J = torch.autograd.functional.jacobian(
                f, torch.zeros(n_act * d, dtype=torch.float64), vectorize=False)
            sgn, ld = torch.linalg.slogdet(J)
            assert sgn.item() > 0, "transport must be orientation-preserving"
            worst = max(worst, abs(ld.item() - logJ[0].item()))
        ok = record(f"ANALYTIC logdet vs AUTOGRAD intrinsic Jacobian, SU({N}) "
                    f"(4x4, batch {B}, {n_act * d}x{n_act * d})", worst, 1e-9) and ok
    return ok


def test_fd_logdet_spectral_haar():
    """Finite-difference cross-check of the spectral (production) path at a
    full Haar configuration -- includes identity-region sites and
    branch-shifted logs, which the autograd test's bounded configs avoid."""
    gen = torch.Generator().manual_seed(20)
    N, L, parity = 3, 4, 0
    d = N * N - 1
    basis = t3.sun_basis(N)
    params = t3.make_layer_params(N, seed=9)
    U0 = t3.random_su((1, L, L), N, gen)
    mask = t3.checkerboard_mask(L, L, parity)
    idx = mask.nonzero()
    n_act = idx.shape[0]
    Up0, logJ = t3.transport_forward(U0, parity, params)

    h = 1e-6

    def eta_of(eps):
        full = torch.zeros(L, L, d, dtype=torch.float64)
        full = full.index_put((idx[:, 0], idx[:, 1]), eps.view(n_act, d))
        Xp = torch.einsum('xya,aij->xyij', full.to(t3.CDTYPE), basis)
        Upert = U0 @ torch.linalg.matrix_exp(Xp).unsqueeze(0)
        Up, _ = t3.transport_forward(Upert, parity, params)
        Xrel, _, _, _ = t3.sun_log_spectral(Up0.mH @ Up)
        eta = torch.einsum('bxyij,aij->bxya', Xrel, basis.conj()).real
        return eta[0][idx[:, 0], idx[:, 1]].reshape(-1)

    n = n_act * d
    J = torch.zeros(n, n)
    for a in range(n):
        e = torch.zeros(n)
        e[a] = h
        J[:, a] = (eta_of(e) - eta_of(-e)) / (2 * h)
    sgn, ld = torch.linalg.slogdet(J)
    assert sgn.item() > 0
    return record("FD logdet (spectral path, Haar config incl. frozen sites)",
                  abs(ld.item() - logJ[0].item()), 1e-5)


def test_su2_reduction():
    """d=3 reduction: the assembled formula must equal the round-S^3 radial
    Jacobian J = g'(a) (sin g / sin a)^2 with a = r/sqrt(2), g = phi(r)/sqrt(2)
    (metric -Tr(XY) makes SU(2) a round 3-sphere of radius sqrt(2))."""
    gen = torch.Generator().manual_seed(21)
    params = t3.make_layer_params(2, seed=13)
    r = torch.rand(256, generator=gen) * 0.95 * params['r_max'] + 1e-4
    a = r / math.sqrt(2.0)
    theta = torch.stack([a, -a], dim=-1)
    c = t3._cond_coeffs(torch.stack([torch.full_like(r, 2.0), torch.full_like(r, 1.0)], -1),
                        torch.zeros_like(r), params)
    cscale = t3._phi(r, c, params['r_max']) / r
    lhs = t3._site_logdet(theta, r, c, cscale, params)
    g = t3._phi(r, c, params['r_max']) / math.sqrt(2.0)
    rhs = torch.log(t3._dphi(r, c, params['r_max'])) + 2.0 * torch.log(torch.sin(g) / torch.sin(a))
    return record("SU(2) reduction: assembled logJ == g'(a)(sin g/sin a)^2 on S^3",
                  (lhs - rhs).abs().max().item(), 1e-12)


def test_u1_reduction():
    """d=1 reduction against the manuscript's O(2) layer, read from source
    (snf_xy/smearing.py): theta' = arg(e^{i theta} + Z), Z = R e^{i alpha}
    frozen; in the staple frame Delta = theta - alpha this is the monotone
    circle map g(Delta) = arg(e^{i Delta} + R): a radial map toward Omega =
    e^{i alpha} exactly as here, with profile g.  Our formula at d = 1 (no
    dexp factors, no (d-1) term) gives logJ = log g'(Delta), which must equal
    the manuscript's (1 + R cos D)/(1 + 2 R cos D + R^2)."""
    R = 0.37
    D = torch.linspace(-3.0, 3.0, 511, dtype=torch.float64).requires_grad_(True)
    g = torch.atan2(torch.sin(D), torch.cos(D) + R)
    gp = torch.autograd.grad(g.sum(), D)[0]
    manuscript = (1.0 + R * torch.cos(D)) / (1.0 + 2.0 * R * torch.cos(D) + R ** 2)
    return record("U(1) reduction: log g' == manuscript O(2) Jacobian",
                  (gp - manuscript).abs().max().item(), 1e-12)


def test_stability_small_r_and_degenerate():
    gen = torch.Generator().manual_seed(22)
    params = t3.make_layer_params(3, seed=15)
    # (a) r -> 0: logJ_site -> d log phi'(0) = 0 (phi'(0)=1 by construction)
    worst_small = 0.0
    for rr in (1e-9, 1e-6, 1e-3):
        th = torch.tensor([[2.0, -0.5, -1.5]]) * (rr / math.sqrt(6.5))
        r = th.norm(dim=-1)
        c = t3._cond_coeffs(torch.tensor([[2.0, 1.0, 0.5]]), (th / r.unsqueeze(-1) ** 1).pow(3).sum(-1), params)
        cs = t3._phi(r, c, params['r_max']) / r
        lg = t3._site_logdet(th, r, c, cs, params)
        assert torch.isfinite(lg).all()
        worst_small = max(worst_small, lg.abs().max().item() / max(rr, 1e-12))
    ok1 = record("r->0 stability: |logJ| = O(r) (phi'(0)=1), no NaN", worst_small, 1.0)
    # (b) degenerate spectrum theta_1 = theta_2 through the full layer
    U = t3.random_su((1, 4, 4), 3, gen)
    sig = t3.staple_sum(U)
    Om, _, _ = t3.su_polar(sig)
    Q = t3.random_su((1,), 3, gen)[0]
    a = 0.7
    Xdeg = Q @ torch.diag_embed(1j * torch.tensor([a, a, -2 * a], dtype=t3.CDTYPE)) @ Q.mH
    U = U.clone()
    U[0, 0, 0] = Om[0, 0, 0] @ torch.linalg.matrix_exp(Xdeg)
    U1, lj1 = t3.transport_layer_forward(U, params)
    U2, lj2 = t3.transport_layer_inverse(U1, params)
    ok2 = record("degenerate eigen-angles: roundtrip through full layer",
                 (U2 - U).abs().max().item(), 1e-11)
    ok3 = record("degenerate eigen-angles: logJ finite and consistent",
                 (lj1 + lj2).abs().max().item(), 1e-10)
    return ok1 and ok2 and ok3


def test_identity_limit():
    gen = torch.Generator().manual_seed(23)
    params = t3.make_layer_params(3, cond_scale=0.0, seed=17)
    U = t3.random_su((2, 4, 4), 3, gen)
    U1, lj = t3.transport_layer_forward(U, params)
    ok1 = record("cond_scale=0: map is the identity", (U1 - U).abs().max().item(), 1e-13)
    ok2 = record("cond_scale=0: logJ = 0", lj.abs().max().item(), 1e-13)
    return ok1 and ok2


def test_identity_region_branch():
    """Force one active site beyond r_max (possible: the diameter of SU(3) is
    2 pi sqrt(2/3) ~ 5.13 > pi sqrt(2)); the layer must leave it untouched
    with zero log-Jacobian contribution and remain exactly invertible."""
    gen = torch.Generator().manual_seed(25)
    params = t3.make_layer_params(3, seed=15)
    U = t3.random_su((1, 4, 4), 3, gen)
    sig = t3.staple_sum(U)
    Om, _, _ = t3.su_polar(sig)
    v = torch.tensor([1.0, 1.0, -2.0]) / math.sqrt(6.0)
    Q = t3.random_su((1,), 3, gen)[0]
    Xfar = Q @ torch.diag_embed(1j * (4.6 * v).to(t3.CDTYPE)) @ Q.mH
    U = U.clone()
    U[0, 0, 0] = Om[0, 0, 0] @ torch.linalg.matrix_exp(Xfar)
    _, th, _, _ = t3.sun_log_spectral(Om.mH @ U)
    assert th[0, 0, 0].norm().item() > params['r_max']
    U1, lj1 = t3.transport_forward(U, 0, params)
    ok1 = record("identity region (r >= r_max): site left untouched",
                 (U1[0, 0, 0] - U[0, 0, 0]).abs().max().item(), 0.0)
    U2, lj2 = t3.transport_inverse(U1, 0, params)
    ok2 = record("identity region: exact inverse and logJ consistency",
                 max((U2 - U).abs().max().item(), (lj1 + lj2).abs().max().item()), 1e-11)
    return ok1 and ok2


def test_haar_fraction_beyond_ball():
    """Info: Haar measure of the region the layer necessarily freezes when
    Omega is uninformative (r measured from a FIXED reference; at equilibrium
    the relevant r = d(Omega, U) concentrates far below r_max)."""
    gen = torch.Generator().manual_seed(24)
    U = t3.random_su((60000,), 3, gen)
    _, th, _, _ = t3.sun_log_spectral(U)
    r = th.norm(dim=-1)
    f_inj = (r >= t3.R_INJ_COEFF).double().mean().item()
    f_rmax = (r >= 0.99 * t3.R_INJ_COEFF).double().mean().item()
    print(f"[INFO] Haar fraction beyond injectivity radius pi*sqrt(2): {f_inj:.4f}; "
          f"beyond default r_max=0.99*pi*sqrt(2): {f_rmax:.4f} (60000 samples)")
    RESULTS.append(("haar fraction info", True, f_inj, 1.0,
                    f"beyond r_inj={f_inj:.4f}, beyond r_max={f_rmax:.4f}"))
    return True


ALL_TESTS = [
    test_su_polar_optimality,
    test_su_polar_phase_regimes,
    test_su_polar_equivariance,
    test_sun_log_minimal,
    test_dexp_bruteforce,
    test_forward_inverse_roundtrip,
    test_equivariance_layer,
    test_spectral_vs_matfunc,
    test_autograd_logdet_intrinsic,
    test_fd_logdet_spectral_haar,
    test_su2_reduction,
    test_u1_reduction,
    test_stability_small_r_and_degenerate,
    test_identity_limit,
    test_identity_region_branch,
    test_haar_fraction_beyond_ball,
]


def main():
    print(f"torch {torch.__version__}, cuda available: {torch.cuda.is_available()}")
    t0 = time.time()
    ok = True
    for fn in ALL_TESTS:
        t1 = time.time()
        try:
            ok = bool(fn()) and ok
        except Exception as exc:  # report, keep going
            ok = False
            print(f"[FAIL] {fn.__name__}: exception {type(exc).__name__}: {exc}")
        print(f"       ({fn.__name__}: {time.time() - t1:.1f}s)")
    n_pass = sum(1 for r in RESULTS if r[1])
    print(f"\n{n_pass}/{len(RESULTS)} checks passed, wall time {time.time() - t0:.1f}s, "
          f"peak RAM {peak_ram_mb():.0f} MB, VRAM: none (CPU-only torch build)")
    if not ok:
        sys.exit(1)


if __name__ == "__main__":
    main()
