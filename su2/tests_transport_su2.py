"""Correctness tests for the SU(2)-equivariant geodesic-staple transport
(su2/transport_su2.py; derivations in theory/transport_su2.tex).

All tests are float64, tiny (L = 4, batch 2), and run in seconds:

  1. test_polar_lemma_and_conventions -- staple polar decomposition
     Sigma = rho*Omega with rho = sqrt(det Sigma), Omega in SU(2), and the
     quaternion/matrix convention m(a) @ m(b) = m(quat_mul(b, a)).
  2. test_inverse        -- inverse(forward(u)) == u to 1e-12; log-Jacobians
     cancel.
  3. test_logdet_autograd -- THE DECISIVE TEST: full intrinsic tangent-space
     Jacobian via torch.autograd.functional.jacobian on a 4x4 lattice,
     batch of 2, compared with the analytic log-det; also verifies the
     block-diagonal (site-diagonal) structure and positive orientation.
  4. test_equivariance   -- a random global (V, W) in SU(2)xSU(2) (an SO(4)
     rotation of the quaternion 4-vector) and the improper O(4) element
     u -> conj(u) (U -> U^dag) commute with the map to 1e-12; log-det
     invariant.  The quaternion action is cross-checked against the literal
     matrix action V m(u) W^dag.
  5. test_d1_reduction   -- great-circle configurations: the circle is
     invariant, the tangential Jacobian block equals g'(theta) (for the
     stout profile literally the XY formula (1+a cos)/(1+2a cos+a^2) of
     snf_xy/smearing.py), and the full S^3 site log-det matches the
     closed form log[(1+a cos)/(1+2a cos+a^2)^2].
  6. test_stability      -- theta = 0, pi (exact and 1e-8 away), rho = 0
     (exactly vanishing staple) and rho ~ 1e-8: no NaN/Inf, identity where
     required, finite pole-limit log-dets, exact round trips.

Run:  python tests_transport_su2.py
GPU is used in addition to CPU only if CUDA is available AND >= 6 GiB of
VRAM are free; peak VRAM (torch.cuda.max_memory_allocated) and peak host
RAM are reported at the end.  Nothing here trains; this is layer
verification only.
"""

import math
import os
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from transport_su2 import (  # noqa: E402
    GeodesicStapleTransportSU2,
    RQSProfile,
    StoutProfile,
    checkerboard_mask,
    pole_angle,
    polar_decompose_staple,
    quat_conj,
    quat_mul,
)

try:  # shared helpers from the parallel PCM module (exists at time of writing)
    from pcm import peak_host_ram_mib, to_matrix
except Exception:  # pragma: no cover -- minimal fallbacks, same conventions
    def to_matrix(u):
        u0, u1, u2, u3 = u[..., 0], u[..., 1], u[..., 2], u[..., 3]
        row0 = torch.stack([torch.complex(u0, u3), torch.complex(u2, u1)], -1)
        row1 = torch.stack([torch.complex(-u2, u1), torch.complex(u0, -u3)], -1)
        return torch.stack([row0, row1], dim=-2)

    def peak_host_ram_mib():
        return None


def _peak_ram_mib():
    """Peak working set in MiB; pcm.peak_host_ram_mib with a robust local
    fallback (K32GetProcessMemoryInfo with explicit argtypes)."""
    v = peak_host_ram_mib()
    if v:
        return v
    try:
        import ctypes
        from ctypes import wintypes

        class PMC(ctypes.Structure):
            _fields_ = [("cb", wintypes.DWORD),
                        ("PageFaultCount", wintypes.DWORD),
                        ("PeakWorkingSetSize", ctypes.c_size_t),
                        ("WorkingSetSize", ctypes.c_size_t),
                        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                        ("QuotaPagedPoolUsage", ctypes.c_size_t),
                        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                        ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                        ("PagefileUsage", ctypes.c_size_t),
                        ("PeakPagefileUsage", ctypes.c_size_t)]

        fn = ctypes.windll.kernel32.K32GetProcessMemoryInfo
        fn.argtypes = [wintypes.HANDLE, ctypes.POINTER(PMC), wintypes.DWORD]
        fn.restype = wintypes.BOOL
        pmc = PMC()
        pmc.cb = ctypes.sizeof(PMC)
        h = wintypes.HANDLE(ctypes.windll.kernel32.GetCurrentProcess())
        if fn(h, ctypes.byref(pmc), pmc.cb):
            return pmc.PeakWorkingSetSize / 2 ** 20
    except Exception:
        pass
    return None


def random_config(B, L, device, generator=None):
    u = torch.randn(B, L, L, 4, generator=generator, dtype=torch.float64)
    return (u / u.norm(dim=-1, keepdim=True)).to(device)


def random_unit(shape, generator=None):
    v = torch.randn(*shape, 4, generator=generator, dtype=torch.float64)
    return v / v.norm(dim=-1, keepdim=True)


def make_transports(device, seed):
    gen = torch.Generator().manual_seed(seed)
    prof_a = RQSProfile(n_bins=8, condition_on_rho=True).randomize_(0.6, gen)
    prof_b = RQSProfile(n_bins=6, condition_on_rho=False).randomize_(0.6, gen)
    prof_c = StoutProfile().randomize_(1.0, gen)
    return [
        ("rqs-cond", GeodesicStapleTransportSU2(prof_a.to(device))),
        ("rqs-global", GeodesicStapleTransportSU2(prof_b.to(device))),
        ("stout", GeodesicStapleTransportSU2(prof_c.to(device))),
    ]


def tangent_frame(u_sites):
    """Orthonormal tangent basis at each unit quaternion: e_i = E_i * u
    (Hamilton product with E_1 = i, E_2 = j, E_3 = k).  (n, 4) -> (n, 3, 4)."""
    n = u_sites.shape[0]
    frames = []
    for k in (1, 2, 3):
        e = torch.zeros(n, 4, dtype=u_sites.dtype, device=u_sites.device)
        e[:, k] = 1.0
        frames.append(quat_mul(e, u_sites))
    return torch.stack(frames, dim=1)


# --------------------------------------------------------------------------- #
# 1. staple polar decomposition + quaternion/matrix conventions
# --------------------------------------------------------------------------- #
def test_polar_lemma_and_conventions(device, seed=11003):
    gen = torch.Generator().manual_seed(seed)
    u = random_config(2, 4, device, gen)

    # Sigma_x = sum of neighbour SU(2) matrices; Lemma: det Sigma = rho^2 >= 0
    # and Sigma/rho is in SU(2), equal to m(omega).
    rho, omega = polar_decompose_staple(u)
    s = rho.unsqueeze(-1) * omega
    Sig = to_matrix(s)  # linear in s, so this IS the matrix staple
    det = torch.linalg.det(Sig)
    e_det = (det.real - rho * rho).abs().max().item()
    e_deti = det.imag.abs().max().item()
    Om = Sig / rho.clamp_min(1e-300)[..., None, None]
    eye = torch.eye(2, dtype=Om.dtype, device=Om.device)
    e_unit = (Om @ Om.conj().transpose(-1, -2) - eye).abs().max().item()
    e_om = (Om - to_matrix(omega)).abs().max().item()
    assert e_det < 1e-11 and e_deti < 1e-11, (e_det, e_deti)
    assert e_unit < 1e-12 and e_om < 1e-12, (e_unit, e_om)

    # convention: m(a) @ m(b) = m(quat_mul(b, a)); m(conj a) = m(a)^dag
    a = random_unit((16,), gen).to(device)
    b = random_unit((16,), gen).to(device)
    e_mul = (to_matrix(a) @ to_matrix(b) - to_matrix(quat_mul(b, a))).abs().max().item()
    e_conj = (to_matrix(quat_conj(a)) - to_matrix(a).conj().transpose(-1, -2)).abs().max().item()
    assert e_mul < 1e-14 and e_conj < 1e-14, (e_mul, e_conj)
    print(f"  PASS polar-lemma+conventions  |detSig-rho^2|={e_det:.2e} "
          f"|Om unitarity|={e_unit:.2e} |m(a)m(b)-m(b*a)|={e_mul:.2e}")


# --------------------------------------------------------------------------- #
# 2. exact inverse
# --------------------------------------------------------------------------- #
def test_inverse(device, seed=20260813):
    gen = torch.Generator().manual_seed(seed)
    for name, tr in make_transports(device, seed + 1):
        u0 = random_config(2, 4, device, gen)
        u1, _, ldf = tr.forward(u0)
        u2, _, ldb = tr.inverse(u1)
        e_u = (u2 - u0).abs().max().item()
        e_ld = (ldf + ldb).abs().max().item()
        assert e_u < 1e-12, (name, e_u)
        assert e_ld < 1e-12, (name, e_ld)
        print(f"  PASS inverse[{name}]  max|u-u''|={e_u:.2e}  "
              f"max|logJ_f+logJ_b|={e_ld:.2e}")


# --------------------------------------------------------------------------- #
# 3. analytic vs autograd log-Jacobian (the decisive test)
# --------------------------------------------------------------------------- #
def test_logdet_autograd(device, seed=777):
    # HOW THE INTRINSIC JACOBIAN IS BUILT (and why the naive one is singular):
    # the configuration space is a product of unit spheres S^3 in R^4, so the
    # ambient per-site 4x4 Jacobian d u'/d u is rank 3: normal directions at u
    # are not admissible variations (|u| = 1), and the image lies in the
    # tangent space at u'.  Its determinant is identically zero and carries no
    # information.  We therefore chart source and target intrinsically:
    #   (a) at each active INPUT site take the orthonormal tangent basis
    #       e_i = E_i * u  (Hamilton product with E_1=i, E_2=j, E_3=k), which
    #       satisfies e_i.u = 0, e_i.e_j = delta_ij;
    #   (b) parameterize u(w) = normalize(u + sum_i w_i e_i); at w = 0 this is
    #       a chart of S^3 with EXACT derivative du/dw_i = e_i (the radial
    #       part of e_i vanishes, so the normalization contributes nothing at
    #       first order);
    #   (c) at each active OUTPUT site take the analogous basis etil_i at the
    #       base image u' = f(u) and define intrinsic outputs
    #       y_i = etil_i . f(u(w)).  Then dy_i/dw_j = etil_i . Df[e_j]: the
    #       final renormalization inside f only moves components along u',
    #       which the projection onto etil_i annihilates.
    # M_ij = etil_i . Df[e_j] over all active sites is the tangent Jacobian in
    # orthonormal frames, so log|det M| is exactly the Riemannian log-det that
    # the analytic formula claims:
    #   sum_active [ log g'(theta) + 2 log( sin g(theta)/sin theta ) ].
    # Passive sites are frozen (their staples feed the active sites), which is
    # also verified here: M must be block-diagonal across sites.
    gen = torch.Generator().manual_seed(seed)
    B, L = 2, 4
    for name, tr in make_transports(device, seed + 1):
        for parity in (0, 1):
            u0 = random_config(B, L, device, gen)
            mask = checkerboard_mask(L, L, parity, device)
            idx = mask.nonzero()  # (n, 2)
            ii, jj = idx[:, 0], idx[:, 1]
            n = idx.shape[0]
            u1_full, dlogJ = tr.forward_substep(u0, parity)
            for b in range(B):
                u0b = u0[b]
                e_in = tangent_frame(u0b[ii, jj])          # (n, 3, 4)
                e_out = tangent_frame(u1_full[b][ii, jj])  # (n, 3, 4)

                def F(wvec):
                    w = wvec.view(n, 3)
                    pts = u0b[ii, jj] + torch.einsum("ni,nia->na", w, e_in)
                    pts = pts / pts.norm(dim=-1, keepdim=True)
                    ub = u0b.clone()
                    ub[ii, jj] = pts
                    out, _ = tr.forward_substep(ub.unsqueeze(0), parity)
                    y = torch.einsum("nia,na->ni", e_out, out[0][ii, jj])
                    return y.reshape(-1)

                w0 = torch.zeros(3 * n, dtype=torch.float64, device=device)
                M = torch.autograd.functional.jacobian(F, w0)
                sign, logabs = torch.linalg.slogdet(M)
                assert sign.item() > 0, (name, parity, b, "orientation")
                e_ld = abs(logabs.item() - dlogJ[b].item())
                # block-diagonality across sites
                Mv = M.view(n, 3, n, 3).clone()
                for k in range(n):
                    Mv[k, :, k, :] = 0.0
                e_off = Mv.abs().max().item()
                assert e_ld < 1e-10, (name, parity, b, e_ld)
                assert e_off < 1e-11, (name, parity, b, e_off)
            print(f"  PASS logdet-autograd[{name},p{parity}]  "
                  f"|logdet_num-logdet_an|<={e_ld:.2e}  offdiag<={e_off:.2e}")


# --------------------------------------------------------------------------- #
# 4. O(4) equivariance (proper SO(4) = (V,W), improper kappa: u -> conj u)
# --------------------------------------------------------------------------- #
def test_equivariance(device, seed=4242):
    gen = torch.Generator().manual_seed(seed)
    u0 = random_config(2, 4, device, gen)
    v = random_unit((), gen).to(device)
    w = random_unit((), gen).to(device)

    def act(u):  # u -> V U W^dag  <=>  u -> conj(w) * u * v (Hamilton)
        return quat_mul(quat_conj(w).expand_as(u), quat_mul(u, v.expand_as(u)))

    # cross-check the quaternion action against the literal matrix action
    V, W = to_matrix(v), to_matrix(w)
    e_act = (to_matrix(act(u0)) - V @ to_matrix(u0) @ W.conj().transpose(-1, -2)
             ).abs().max().item()
    assert e_act < 1e-14, e_act

    for name, tr in make_transports(device, seed + 1):
        u1, _, ld = tr.forward(u0)
        # proper SO(4)
        u1r, _, ldr = tr.forward(act(u0))
        e_eq = (u1r - act(u1)).abs().max().item()
        e_ld = (ldr - ld).abs().max().item()
        assert e_eq < 1e-12, (name, e_eq)
        assert e_ld < 1e-12, (name, e_ld)
        # improper O(4): kappa (U -> U^dag), and kappa composed with (V, W)
        u1k, _, ldk = tr.forward(quat_conj(u0))
        e_k = (u1k - quat_conj(u1)).abs().max().item()
        e_kld = (ldk - ld).abs().max().item()
        u1kr, _, ldkr = tr.forward(act(quat_conj(u0)))
        e_kr = (u1kr - act(quat_conj(u1))).abs().max().item()
        e_krld = (ldkr - ld).abs().max().item()
        assert e_k < 1e-12 and e_kld < 1e-12, (name, e_k, e_kld)
        assert e_kr < 1e-12 and e_krld < 1e-12, (name, e_kr, e_krld)
        print(f"  PASS equivariance[{name}]  SO(4):|f(Ru)-Rf(u)|={e_eq:.2e} "
              f"|dlogJ|={e_ld:.2e}  improper:|.|={max(e_k, e_kr):.2e} "
              f"|dlogJ|={max(e_kld, e_krld):.2e}")
    print(f"  PASS equivariance action check |quat-vs-matrix|={e_act:.2e}")


# --------------------------------------------------------------------------- #
# 5. d = 1 reduction on an invariant great circle (XY consistency)
# --------------------------------------------------------------------------- #
def test_d1_reduction(device, seed=99):
    gen = torch.Generator().manual_seed(seed)
    B, L, parity = 2, 4, 0
    # random orthonormal pair (a, b) spanning a great circle in R^4
    a = random_unit((), gen).to(device)
    braw = random_unit((), gen).to(device)
    b = braw - (braw * a).sum() * a
    b = b / b.norm()
    phi = (2.0 * math.pi * torch.rand(B, L, L, generator=gen,
                                      dtype=torch.float64) - math.pi).to(device)
    u0 = torch.cos(phi).unsqueeze(-1) * a + torch.sin(phi).unsqueeze(-1) * b

    mask = checkerboard_mask(L, L, parity, device)
    idx = mask.nonzero()
    ii, jj = idx[:, 0], idx[:, 1]
    n = idx.shape[0]

    for name, tr in make_transports(device, seed + 1):
        theta, rho, g, gp = tr.invariants(u0)
        assert rho.min().item() > 1e-2, "degenerate test config; reseed"
        u1, dl = tr.forward_substep(u0, parity)

        # (i) the great circle is invariant under the transport
        res = u1 - (u1 * a).sum(-1, keepdim=True) * a \
                 - (u1 * b).sum(-1, keepdim=True) * b
        e_circ = res.abs().max().item()
        assert e_circ < 1e-12, (name, e_circ)

        # (ii) tangential (d=1) Jacobian block equals g'(theta): the XY formula
        e_diag = 0.0
        e_off = 0.0
        for bidx in range(B):
            phib = phi[bidx]
            u0b = u0[bidx]

            def F1(pvec):
                pts = torch.cos(pvec).unsqueeze(-1) * a \
                    + torch.sin(pvec).unsqueeze(-1) * b
                ub = u0b.clone()
                ub[ii, jj] = pts
                out, _ = tr.forward_substep(ub.unsqueeze(0), parity)
                oa = out[0][ii, jj]
                return torch.atan2((oa * b).sum(-1), (oa * a).sum(-1))

            J1 = torch.autograd.functional.jacobian(F1, phib[ii, jj])
            gp_act = gp[bidx][ii, jj]
            e_diag = max(e_diag, (J1.diagonal() - gp_act).abs().max().item())
            J1od = J1.clone()
            J1od.fill_diagonal_(0.0)
            e_off = max(e_off, J1od.abs().max().item())
        assert e_diag < 1e-11, (name, e_diag)
        assert e_off < 1e-12, (name, e_off)

        # (iii) per-site S^3 log-det assembles into the returned dlogJ
        st = torch.sin(theta).clamp_min(1e-300)
        site_ld = torch.log(gp) + 2.0 * torch.log(torch.sin(g) / st)
        dl_ref = torch.where(mask.unsqueeze(0), site_ld,
                             torch.zeros_like(site_ld)).sum(dim=(1, 2))
        e_sum = (dl_ref - dl).abs().max().item()
        assert e_sum < 1e-12, (name, e_sum)

        line = (f"  PASS d1-reduction[{name}]  circle-resid={e_circ:.2e}  "
                f"|dphi'/dphi - g'|={e_diag:.2e}  offdiag={e_off:.2e}")

        # (iv) stout profile: literal XY closed forms
        if name == "stout":
            aa = tr.profile.lam() * rho
            ct = torch.cos(theta)
            den = 1.0 + 2.0 * aa * ct + aa * aa
            gp_xy = (1.0 + aa * ct) / den          # XY Eq. (jacobian)
            ld_xy = torch.log((1.0 + aa * ct) / (den * den))  # S^3 closed form
            e_xy = (gp - gp_xy).abs().max().item()
            e_ld3 = (site_ld - ld_xy).abs().max().item()
            assert e_xy < 1e-13 and e_ld3 < 1e-12, (e_xy, e_ld3)
            line += f"  XY-formula:{e_xy:.2e}  S3-closed-form:{e_ld3:.2e}"
        print(line)


# --------------------------------------------------------------------------- #
# 6. numerical stability at theta -> 0, pi and rho -> 0
# --------------------------------------------------------------------------- #
def test_stability(device, seed=31337):
    gen = torch.Generator().manual_seed(seed)
    B, L, parity = 2, 4, 0
    mask = checkerboard_mask(L, L, parity, device)
    m4 = mask.view(1, L, L, 1)

    def check_roundtrip(tr, u, tag, tol=1e-12):
        u1, dl1 = tr.forward_substep(u, parity)
        assert torch.isfinite(u1).all() and torch.isfinite(dl1).all(), tag
        u2, dl2 = tr.inverse_substep(u1, parity)
        e = (u2 - u).abs().max().item()
        e_ld = (dl1 + dl2).abs().max().item()
        assert e < tol and e_ld < 1e-10, (tag, e, e_ld)
        return u1, dl1, e

    for name, tr in make_transports(device, seed + 1):
        base = random_config(B, L, device, gen)
        rho, omega = polar_decompose_staple(base)

        # theta = 0 exactly (active sites moved onto the staple direction)
        u_p0 = torch.where(m4, omega, base)
        u1, dl, _ = check_roundtrip(tr, u_p0, f"{name}:theta=0")
        e_fix0 = (u1 - u_p0).abs().max().item()  # poles are fixed points
        # log-det at the pole must equal the limit sum 3*log g'(theta)
        _, _, _, gp = tr.invariants(u_p0)
        lim0 = torch.where(mask.unsqueeze(0), 3.0 * torch.log(gp),
                           torch.zeros_like(gp)).sum(dim=(1, 2))
        e_lim0 = (dl - lim0).abs().max().item()

        # theta = pi exactly (antipode)
        u_p1 = torch.where(m4, -omega, base)
        u1, dl, _ = check_roundtrip(tr, u_p1, f"{name}:theta=pi")
        e_fix1 = (u1 - u_p1).abs().max().item()
        _, _, _, gp = tr.invariants(u_p1)
        lim1 = torch.where(mask.unsqueeze(0), 3.0 * torch.log(gp),
                           torch.zeros_like(gp)).sum(dim=(1, 2))
        e_lim1 = (dl - lim1).abs().max().item()
        assert e_fix0 < 1e-12 and e_fix1 < 1e-12, (name, e_fix0, e_fix1)
        assert e_lim0 < 1e-10 and e_lim1 < 1e-10, (name, e_lim0, e_lim1)

        # theta = eps and pi - eps, eps = 1e-8
        eps = 1e-8
        t = random_unit((B, L, L), gen).to(device)
        tau = t - (t * omega).sum(-1, keepdim=True) * omega
        tau = tau / tau.norm(dim=-1, keepdim=True).clamp_min(1e-300)
        for ang, tag in ((eps, "theta~0"), (math.pi - eps, "theta~pi")):
            u_eps = torch.where(
                m4, math.cos(ang) * omega + math.sin(ang) * tau, base)
            check_roundtrip(tr, u_eps, f"{name}:{tag}")

        # rho = 0 exactly at one active site (antipodal neighbour pairs)
        q1 = random_unit((B,), gen).to(device)
        q2 = random_unit((B,), gen).to(device)
        u_deg = base.clone()
        u_deg[:, 0, 1] = q1
        u_deg[:, 0, 3] = -q1
        u_deg[:, 1, 0] = q2
        u_deg[:, 3, 0] = -q2
        rho_d, _ = polar_decompose_staple(u_deg)
        assert rho_d[:, 0, 0].abs().max().item() == 0.0
        u1, dl, _ = check_roundtrip(tr, u_deg, f"{name}:rho=0")
        e_id = (u1[:, 0, 0] - u_deg[:, 0, 0]).abs().max().item()
        assert e_id < 1e-15, (name, e_id)  # identity at the degenerate site

        # rho ~ 1e-8 (near-degenerate staple)
        u_near = u_deg.clone()
        pert = torch.zeros(4, dtype=torch.float64, device=device)
        pert[1] = 1e-8
        u_near[:, 0, 1] = (q1 + pert) / (q1 + pert).norm(dim=-1, keepdim=True)
        check_roundtrip(tr, u_near, f"{name}:rho~1e-8")

        print(f"  PASS stability[{name}]  pole-fix<={max(e_fix0, e_fix1):.2e} "
              f"pole-limit-logdet<={max(e_lim0, e_lim1):.2e}  rho=0-id={e_id:.2e}")


# --------------------------------------------------------------------------- #
# runner
# --------------------------------------------------------------------------- #
def run_all(device):
    print(f"[device = {device}]")
    for fn in (test_polar_lemma_and_conventions, test_inverse,
               test_logdet_autograd, test_equivariance, test_d1_reduction,
               test_stability):
        t0 = time.perf_counter()
        fn(device)
        print(f"  ({fn.__name__}: {time.perf_counter() - t0:.2f}s)")


def main():
    torch.set_default_dtype(torch.float64)
    print(f"torch {torch.__version__}")
    run_all(torch.device("cpu"))

    if torch.cuda.is_available():
        free_b, total_b = torch.cuda.mem_get_info()
        free_gib = free_b / 2 ** 30
        if free_gib >= 6.0:
            torch.cuda.reset_peak_memory_stats()
            run_all(torch.device("cuda"))
            torch.cuda.synchronize()
            peak_mib = torch.cuda.max_memory_allocated() / 2 ** 20
            print(f"[gpu] free before suite: {free_gib:.1f} GiB; "
                  f"peak VRAM allocated by tests: {peak_mib:.1f} MiB "
                  f"(limit 4096 MiB)")
            assert peak_mib < 4096.0
        else:
            print(f"[gpu] skipped: only {free_gib:.1f} GiB free (< 6 GiB gate)")
    else:
        print("[gpu] skipped: CUDA not available in this interpreter")

    ram = _peak_ram_mib()
    if ram is not None:
        print(f"[host] peak working set: {ram:.0f} MiB (limit 4096 MiB)")
        assert ram < 4096.0
    else:
        print("[host] peak working set: unavailable")
    print("ALL TESTS PASSED")


if __name__ == "__main__":
    main()
