r"""Minimal SU(2) PCM pieces needed by the obstruction certificate (Part 2).

Action convention:  S = -(beta/2) sum_{x,mu} Re Tr(U_x^dag U_{x+mu}),
U in SU(2); via Re Tr(U^dag V) = 2 q.p (unit quaternions q, p) this is the
O(4) vector model with coupling beta:  S = -beta sum q_x . q_{x+mu}.

MERGE POINT: a parallel effort is creating su2/pcm.py, su2/wolff_su2.py,
su2/tests_su2.py.  At the time of writing, the su2/ package does not exist
yet (checked), so the minimum needed here is implemented locally with the
same tensor layout ((B, L, L, 2, 2) complex128, checkerboard bool masks).
When su2/ lands, frustration.py can swap these imports for su2.pcm; only
haar_su2 / heat-bath / energy are needed, all standard.

Heat bath: for the full group (no embedding needed at N=2 -- the point of the
whole exercise), the local weight is exp((beta/2) Re Tr(U^dag Sigma)) with
Sigma = sum of the 4 neighbors, and a sum of SU(2) matrices is automatically
quaternionic: Sigma = rho*Omega_s exactly.  Substituting U = b Omega_s the
weight is exp(beta*rho*b0), sampled with the same Kennedy-Pendleton/Creutz
kernel as the SU(3) code (heatbath3.sample_b0).
Overrelaxation: U -> Omega_s U^dag Omega_s (preserves Re Tr(U^dag Sigma)).
"""
import torch

from .heatbath3 import sample_b0, _rand_unit3, staple, bool_masks, _qpart, _omega


def haar_su2(shape, device="cpu", gen=None):
    """Haar SU(2) = uniform unit quaternions: 4 i.i.d. gaussians, normalized."""
    if isinstance(shape, int):
        shape = (shape,)
    q = torch.randn(*shape, 4, dtype=torch.float64, device=device, generator=gen)
    q = q / q.norm(dim=-1, keepdim=True).clamp_min(1e-30)
    return _quat_to_mat(q)


def _quat_to_mat(q):
    """q = (b0, b1, b2, b3) -> b0*1 + i(b1 s1 + b2 s2 + b3 s3), (...,2,2)."""
    b0, b1, b2, b3 = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    m = torch.empty(*q.shape[:-1], 2, 2, dtype=torch.complex128, device=q.device)
    m[..., 0, 0] = torch.complex(b0, b3)
    m[..., 0, 1] = torch.complex(b2, b1)
    m[..., 1, 0] = torch.complex(-b2, b1)
    m[..., 1, 1] = torch.complex(b0, -b3)
    return m


def random_config2(B, L, device="cpu", gen=None):
    return haar_su2((B, L, L), device=device, gen=gen)


@torch.no_grad()
def su2_heatbath_sweep(U, beta, masks, gen):
    """Full-group SU(2) heat bath (checkerboard).  See module docstring."""
    nfail = 0
    for mask in masks:
        Sig = staple(U)
        al, be, rho = _qpart(Sig[..., 0, 0], Sig[..., 0, 1],
                             Sig[..., 1, 0], Sig[..., 1, 1])
        o00, o01 = _omega(al, be, rho)
        b0, nf = sample_b0(beta * rho, gen)
        nfail += nf
        nv = _rand_unit3(b0.shape, U.device, gen) \
            * torch.sqrt((1.0 - b0 * b0).clamp_min(0.0))[..., None]
        b00 = torch.complex(b0, nv[..., 2])
        b01 = torch.complex(nv[..., 1], nv[..., 0])
        b10 = torch.complex(-nv[..., 1], nv[..., 0])
        b11 = torch.complex(b0, -nv[..., 2])
        n00 = b00 * o00 - b01 * o01.conj()
        n01 = b00 * o01 + b01 * o00.conj()
        n10 = b10 * o00 - b11 * o01.conj()
        n11 = b10 * o01 + b11 * o00.conj()
        m = mask
        U[..., 0, 0] = torch.where(m, n00, U[..., 0, 0])
        U[..., 0, 1] = torch.where(m, n01, U[..., 0, 1])
        U[..., 1, 0] = torch.where(m, n10, U[..., 1, 0])
        U[..., 1, 1] = torch.where(m, n11, U[..., 1, 1])
    return U, nfail


@torch.no_grad()
def su2_overrelax_sweep(U, masks):
    for mask in masks:
        Sig = staple(U)
        al, be, rho = _qpart(Sig[..., 0, 0], Sig[..., 0, 1],
                             Sig[..., 1, 0], Sig[..., 1, 1])
        o00, o01 = _omega(al, be, rho)
        u00, u01 = U[..., 0, 0], U[..., 0, 1]
        u10, u11 = U[..., 1, 0], U[..., 1, 1]
        # U' = Omega U^dag Omega, entrywise
        d00, d01 = u00.conj(), u10.conj()
        d10, d11 = u01.conj(), u11.conj()
        t00 = o00 * d00 + o01 * d10
        t01 = o00 * d01 + o01 * d11
        t10 = -o01.conj() * d00 + o00.conj() * d10
        t11 = -o01.conj() * d01 + o00.conj() * d11
        n00 = t00 * o00 - t01 * o01.conj()
        n01 = t00 * o01 + t01 * o00.conj()
        n10 = t10 * o00 - t11 * o01.conj()
        n11 = t10 * o01 + t11 * o00.conj()
        m = mask
        U[..., 0, 0] = torch.where(m, n00, u00)
        U[..., 0, 1] = torch.where(m, n01, u01)
        U[..., 1, 0] = torch.where(m, n10, u10)
        U[..., 1, 1] = torch.where(m, n11, u11)
    return U


@torch.no_grad()
def su2_energy(U):
    """Bond energy (1/2) Re Tr(U_x^dag U_{x+mu}) averaged over bonds: (B,)."""
    B, L1, L2 = U.shape[:3]
    t = torch.zeros(B, dtype=torch.float64, device=U.device)
    for dim in (1, 2):
        nb = torch.roll(U, -1, dims=dim)
        t = t + (U.conj() * nb).real.sum(dim=(-2, -1)).sum(dim=(1, 2))
    return t / (2.0 * 2 * L1 * L2)


@torch.no_grad()
def su2_thermalize(B, L, beta, device, gen, n_therm=1200, n_or=1, beta_start=0.4):
    U = random_config2(B, L, device, gen)
    masks = bool_masks(L, L, device)
    n_ramp = max(1, n_therm // 2)
    sched = [beta_start + (beta - beta_start) * k / max(n_ramp - 1, 1)
             for k in range(n_ramp)] + [beta] * (n_therm - n_ramp)
    for b in sched:
        U, _ = su2_heatbath_sweep(U, b, masks, gen)
        for _ in range(n_or):
            U = su2_overrelax_sweep(U, masks)
    return U, masks
