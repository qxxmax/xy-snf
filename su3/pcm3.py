r"""2D SU(3) principal chiral model: configurations and observables.

Action convention (the literature uses several; THIS package always uses):

    S[U] = -(beta/3) * sum_{x,mu} Re Tr( U_x^dagger U_{x+mu} ),   U_x in SU(3),

periodic L x L lattice, mu in {+x, +y} = tensor dims (1, 2) of a complex128
configuration tensor of shape (B, L, L, 3, 3), batched over B independent
configurations.  Bond energy is reported normalized to [-1, 1]:

    E = < (1/3) Re Tr(U_x^dagger U_{x+mu}) >,   E(cold) = 1,  E(beta=0) = 0.

Analytic limits in this normalization (derived in tests_su3.py comments):
    small beta:  E = beta/18 + beta^2/216 + O(beta^3)
    large beta:  E = 1 - (2/beta)(1 - 1/V) + O(1/beta^2),  V = L^2
                 (N^2-1 = 8 Goldstone modes, equipartition; the (1-1/V)
                  removes the global zero mode on the torus).

Two-point function / susceptibility / correlation length conventions:
    G(x-y) = (1/3) < Re Tr(U_x^dagger U_y) >,   so G(0) = 1
    chi    = sum_x G(x)          estimator:  ||sum_x U_x||_F^2 / (3 V)
    F(k)   = sum_x e^{i k.x}G(x) estimator:  ||sum_x e^{i k.x} U_x||_F^2 / (3 V)
    xi_2nd = sqrt( chi/F(k1) - 1 ) / (2 sin(pi/L)),
             k1 the smallest nonzero momentum, averaged over both directions.
"""
import math

import torch


def haar_su3(shape, device="cpu", gen=None):
    """Haar-distributed SU(3) matrices, shape ``shape + (3, 3)``, complex128.

    Ginibre -> QR gives Haar on U(3) ONLY after fixing the QR phase ambiguity:
    QR is unique up to Q -> Q L, R -> L^H R with L diagonal unitary, and
    library QR picks the Householder phase convention, which is not
    left-invariant.  Rescaling column j of Q by phase(R_jj) selects the
    canonical factorization with R_jj > 0 and pushes Ginibre to Haar on U(3)
    (Mezzadri, Notices AMS 54 (2007) 592, "How to generate random matrices
    from the classical compact groups").  U(3) -> SU(3) by removing the
    determinant phase, U -> U det(U)^{-1/3}: this map commutes with left
    multiplication by SU(3), so the pushforward measure is left-invariant on
    SU(3), i.e. Haar.  tests_su3.py verifies <Tr U> = 0, <|Tr U|^2> = 1,
    <(Tr U)^2> = 0 and the SU(3)-specific <(Tr U)^3> = 1 (one singlet in
    3x3x3), and shows the construction WITHOUT the phase fix fails them.
    """
    if isinstance(shape, int):
        shape = (shape,)
    re = torch.randn(*shape, 3, 3, dtype=torch.float64, device=device, generator=gen)
    im = torch.randn(*shape, 3, 3, dtype=torch.float64, device=device, generator=gen)
    z = torch.complex(re, im) / math.sqrt(2.0)
    q, r = torch.linalg.qr(z)
    d = torch.diagonal(r, dim1=-2, dim2=-1)
    q = q * (d / d.abs()).unsqueeze(-2)          # phase fix: Haar on U(3)
    det = torch.linalg.det(q)
    q = q * torch.exp(-1j * torch.angle(det) / 3.0)[..., None, None]
    return q


def haar_u3_nophasefix(shape, device="cpu", gen=None):
    """Deliberately WRONG construction (no QR phase fix), only used as the
    negative control in tests_su3.py.  Still det-normalized to SU(3)."""
    if isinstance(shape, int):
        shape = (shape,)
    re = torch.randn(*shape, 3, 3, dtype=torch.float64, device=device, generator=gen)
    im = torch.randn(*shape, 3, 3, dtype=torch.float64, device=device, generator=gen)
    z = torch.complex(re, im) / math.sqrt(2.0)
    q, _ = torch.linalg.qr(z)
    det = torch.linalg.det(q)
    return q * torch.exp(-1j * torch.angle(det) / 3.0)[..., None, None]


def random_config(B, L, device="cpu", gen=None):
    """Hot start: (B, L, L, 3, 3) i.i.d. Haar SU(3)."""
    return haar_su3((B, L, L), device=device, gen=gen)


def cold_config(B, L, device="cpu"):
    """Cold start: all sites at the identity."""
    eye = torch.eye(3, dtype=torch.complex128, device=device)
    return eye.expand(B, L, L, 3, 3).clone()


def project_su3(A):
    """Project (..., 3, 3) onto SU(3): SVD polar factor (nearest unitary in
    Frobenius norm), then remove the residual determinant phase
    W -> W e^{-i arg(det W)/3}.  Idempotent; output satisfies U^H U = 1 and
    det U = 1 to ~1e-12 (tested in tests_su3.py)."""
    u, _, vh = torch.linalg.svd(A)
    w = u @ vh
    w = w * torch.exp(-1j * torch.angle(torch.linalg.det(w)) / 3.0)[..., None, None]
    return w


def su3_deviation(U):
    """(max ||U^H U - 1||_inf, max |det U - 1|): drift diagnostics."""
    eye = torch.eye(3, dtype=U.dtype, device=U.device)
    dev_u = (U.conj().transpose(-2, -1) @ U - eye).abs().max().item()
    dev_d = (torch.linalg.det(U) - 1.0).abs().max().item()
    return dev_u, dev_d


@torch.no_grad()
def measure(U):
    """Per-configuration scalar observables. U: (B, L, L, 3, 3).

    Returns a dict of (B,) float64 CPU numpy arrays:
      e     bond energy (1/3) Re Tr(U_x^H U_{x+mu}), averaged over all 2V bonds
      chi0  ||sum_x U_x||_F^2 / (3V)                     [-> chi as <chi0>]
      f1    same at the lowest momentum k1, averaged over both directions
      retr  (1/3) Re Tr U_x averaged over sites (diagnostic; ~0 by symmetry)
    """
    B, L1, L2 = U.shape[:3]
    V = L1 * L2
    t = torch.zeros(B, dtype=torch.float64, device=U.device)
    for dim in (1, 2):
        nb = torch.roll(U, -1, dims=dim)
        t = t + (U.conj() * nb).real.sum(dim=(-2, -1)).sum(dim=(1, 2))
    e = t / (3.0 * 2 * V)
    M0 = U.sum(dim=(1, 2))
    chi0 = (M0.conj() * M0).real.sum(dim=(-2, -1)) / (3.0 * V)
    f1 = torch.zeros(B, dtype=torch.float64, device=U.device)
    for dim, Ln in ((1, L1), (2, L2)):
        x = torch.arange(Ln, device=U.device, dtype=torch.float64)
        ph = torch.exp(1j * 2.0 * math.pi * x / Ln)
        view = [1, 1, 1, 1, 1]
        view[dim] = Ln
        Mk = (U * ph.view(view)).sum(dim=(1, 2))
        f1 = f1 + (Mk.conj() * Mk).real.sum(dim=(-2, -1)) / (3.0 * V)
    f1 = f1 / 2.0
    retr = torch.diagonal(U, dim1=-2, dim2=-1).sum(-1).real.mean(dim=(1, 2)) / 3.0
    return {k: v.cpu().numpy() for k, v in
            {"e": e, "chi0": chi0, "f1": f1, "retr": retr}.items()}


def xi_second(chi, f1, L):
    """Second-moment correlation length from chi = F(0) and F(k1)."""
    r = chi / f1 - 1.0
    return math.sqrt(max(r, 0.0)) / (2.0 * math.sin(math.pi / L))
