r"""Cabibbo-Marinari heat bath + SU(2)-subgroup overrelaxation, 2D SU(3) PCM.

Action (pcm3.py):  S = -(beta/3) sum_{x,mu} Re Tr(U_x^dag U_{x+mu}).

Local dependence (verified, not assumed).  The bonds containing U_x are
(x, x+mu) and (x-mu, x); using Re Tr(M^dag) = Re Tr(M) on the second kind,

    S(U_x) = const - (beta/3) Re Tr( U_x^dag Sigma_x ),
    Sigma_x = sum_mu ( U_{x+mu} + U_{x-mu} )          [4 terms in 2D].

Sigma_x is a SUM of SU(3) matrices, which is NOT proportional to a unitary:
that is the whole point below.

Cabibbo-Marinari block reduction (Cabibbo & Marinari, Phys. Lett. B 119
(1982) 387).  Update U_x <- A U_x with A the embedding of a in SU(2) into
rows/columns (i, j), (i, j) in {(0,1), (0,2), (1,2)}.  Cyclicity gives

    Re Tr((A U)^dag Sigma) = Re Tr(A^dag Sigma U^dag) = Re Tr(A^dag W),
    W = Sigma U^dag .

A equals the identity outside the (i, j) block, so up to an a-independent
constant Re Tr(A^dag W) = Re tr_2(a^dag w), where w is the 2x2 (i, j) block
of W -- a completely general complex 2x2 matrix.

The fact special to SU(2) that makes this exactly solvable: as a real vector
space M_2(C) = H (+) iH, where H = span_R{1, i sigma_1, i sigma_2, i sigma_3}
is the quaternion algebra, and the two summands are ORTHOGONAL under
<A, B> = Re tr(A^dag B).  The quaternionic projection of w is

    w_q = (w + sigma_2 w^* sigma_2) / 2
        = [[alpha, beta_], [-beta_^*, alpha^*]],
    alpha = (w_00 + w_11^*)/2 ,   beta_ = (w_01 - w_10^*)/2 ,

and every quaternion factorizes as  w_q = rho * Omega  with
rho = sqrt(det w_q) = sqrt(|alpha|^2 + |beta_|^2) >= 0 and Omega in SU(2).
So ANY 2x2 complex matrix (in particular any sum of SU(2) matrices) has its
SU(2)-relevant part proportional to an SU(2) element.  For N >= 3 no such
decomposition of a sum of SU(N) elements exists -- sums of SU(3) matrices
are generic 3x3 matrices -- which is exactly why the N >= 3 heat bath must
sweep embedded SU(2) subgroups instead of acting on the full group.

Since a in SU(2) subset H is orthogonal to w_perp = w - w_q,

    Re tr_2(a^dag w) = Re tr_2(a^dag w_q) = rho Re tr_2(a^dag Omega),

so the conditional weight on the subgroup is exactly of the advertised form

    p(a) da_Haar  propto  exp( (beta/3) k Re tr_2(a^dag Omega) ) da_Haar ,
    k = rho  (a positive number built from the 2x2 block).

Substituting b = a Omega^dag (Haar invariance): Re tr_2(a^dag Omega) = 2 b_0,

    p(b_0) propto sqrt(1 - b_0^2) exp(alpha_KP b_0),  alpha_KP = 2 beta rho/3,

with the vector part of b uniform on the sphere of radius sqrt(1 - b_0^2).
b_0 is drawn with Kennedy-Pendleton (Phys. Lett. B 156 (1985) 393) for
alpha_KP >= 1 and with Creutz rejection (Phys. Rev. D 21 (1980) 2308) for
alpha_KP < 1; both are exact samplers of the same density, selected per site
for acceptance efficiency.  New site variable: U <- A(b Omega) U.

Overrelaxation (microcanonical).  For a fixed (color, subgroup) the map

    U -> A(Omega^2) U ,   Omega = Omega(w_q(Sigma U^dag))  from the CURRENT U,

(i)  preserves the action exactly:
     Re tr_2((Omega^2)^dag w_q) = rho Re tr_2(Omega^dag) = rho Re tr_2(Omega)
     = Re tr_2(1^dag w_q);
(ii) is an involution on configuration space: the update sends
     W -> W A^dag, hence w_q -> w_q (Omega^2)^dag = rho Omega^dag, i.e.
     Omega -> Omega^dag, and the second application multiplies by
     A((Omega^dag)^2) A(Omega^2) = A(1);
(iii) in the fiber coordinate a (configurations A(a) U_ref) it reads
     a -> Omega_ref a^dag Omega_ref: group inversion composed with left/right
     translations, each of which preserves Haar measure on SU(2).
Hence it satisfies detailed balance w.r.t. the Boltzmann weight (it is a
deterministic measure-preserving action-preserving involution).

Checkerboard: Sigma_x at fixed site parity depends only on the opposite
parity, so all same-color sites update in parallel (batched over B configs).
"""
import math

import torch

SUBGROUPS = ((0, 1), (0, 2), (1, 2))


def bool_masks(L1, L2, device):
    rr, cc = torch.meshgrid(torch.arange(L1, device=device),
                            torch.arange(L2, device=device), indexing="ij")
    par = (rr + cc) % 2
    return [(par == 0).view(1, L1, L2), (par == 1).view(1, L1, L2)]


def staple(U):
    """Sigma_x = sum_mu (U_{x+mu} + U_{x-mu}); dims (1, 2) are the lattice."""
    return (torch.roll(U, -1, 1) + torch.roll(U, 1, 1)
            + torch.roll(U, -1, 2) + torch.roll(U, 1, 2))


def _block_w(Sig, U, i, j):
    """The 2x2 (i,j) block of W = Sigma U^dag: W_ac = sum_b Sig_ab U*_cb."""
    Uc = U.conj()
    w00 = (Sig[..., i, :] * Uc[..., i, :]).sum(-1)
    w01 = (Sig[..., i, :] * Uc[..., j, :]).sum(-1)
    w10 = (Sig[..., j, :] * Uc[..., i, :]).sum(-1)
    w11 = (Sig[..., j, :] * Uc[..., j, :]).sum(-1)
    return w00, w01, w10, w11


def _qpart(w00, w01, w10, w11):
    """Quaternion projection w_q = rho*Omega: returns (alpha, beta_, rho)."""
    al = 0.5 * (w00 + w11.conj())
    be = 0.5 * (w01 - w10.conj())
    rho = torch.sqrt(al.real**2 + al.imag**2 + be.real**2 + be.imag**2)
    return al, be, rho


def _omega(al, be, rho):
    ok = rho > 1e-14
    o00 = torch.where(ok, al / rho, torch.ones_like(al))
    o01 = torch.where(ok, be / rho, torch.zeros_like(be))
    return o00, o01


def sample_b0(alpha, gen, block=20, max_blocks=40):
    """Draw b0 ~ sqrt(1-b0^2) exp(alpha*b0) on [-1,1], elementwise alpha >= 0.

    Kennedy-Pendleton branch for alpha >= 1, Creutz branch for alpha < 1.
    The rejection loop is vectorized over `block` proposals per site at a
    time (first accepted proposal is taken -- identical in law to sequential
    rejection sampling), which cuts kernel-launch and sync overhead ~5x on a
    contended GPU.  Returns (b0, n_failed); n_failed counts sites without an
    accepted proposal after block*max_blocks tries (probability ~1e-300 per
    site; those sites keep b0 unset and the caller warns loudly).
    """
    dev = alpha.device
    a = alpha.clamp_min(1e-12)
    kp = a >= 1.0
    emin = torch.exp(-2.0 * a)
    b0 = torch.zeros_like(a)
    done = torch.zeros_like(a, dtype=torch.bool)
    sh = (block,) + a.shape
    for _ in range(max_blocks):
        r1 = torch.rand(sh, dtype=torch.float64, device=dev, generator=gen).clamp_min(1e-300)
        r2 = torch.rand(sh, dtype=torch.float64, device=dev, generator=gen)
        r3 = torch.rand(sh, dtype=torch.float64, device=dev, generator=gen).clamp_min(1e-300)
        r4 = torch.rand(sh, dtype=torch.float64, device=dev, generator=gen)
        # KP: delta ~ sqrt(delta) e^{-alpha delta}, accept w.p. sqrt(1-delta/2)
        d = -(torch.log(r1) + torch.cos(2.0 * math.pi * r2) ** 2 * torch.log(r3)) / a
        acc_kp = (r4 * r4) <= (1.0 - 0.5 * d)
        cand_kp = 1.0 - d
        # Creutz: b0 = 1 + ln(r)/alpha, r ~ U[e^{-2 alpha}, 1] (density e^{alpha b0}),
        # accept w.p. sqrt(1-b0^2)
        cand_cr = 1.0 + torch.log(emin + (1.0 - emin) * r1) / a
        acc_cr = (r2 * r2) <= (1.0 - cand_cr * cand_cr)
        cand = torch.where(kp, cand_kp, cand_cr)
        acc = torch.where(kp, acc_kp, acc_cr)
        first = acc.to(torch.float64).argmax(dim=0)     # first accepted proposal
        pick = cand.gather(0, first[None])[0]
        any_acc = acc.any(dim=0)
        b0 = torch.where(done | ~any_acc, b0, pick)
        done = done | any_acc
        if bool(done.all()):
            break
    return b0, int((~done).sum().item())


def _rand_unit3(shape, device, gen):
    n = torch.randn(*shape, 3, dtype=torch.float64, device=device, generator=gen)
    return n / n.norm(dim=-1, keepdim=True).clamp_min(1e-30)


def _apply_su2_left(U, i, j, a00, a01, a10, a11, mask):
    """In-place U <- A U on rows (i, j) where mask (broadcast over B)."""
    ri = U[..., i, :]
    rj = U[..., j, :]
    ni = a00[..., None] * ri + a01[..., None] * rj
    nj = a10[..., None] * ri + a11[..., None] * rj
    m = mask[..., None]
    U[..., i, :] = torch.where(m, ni, ri)
    U[..., j, :] = torch.where(m, nj, rj)


def _hb_subgroup(U, Sig, beta, i, j, mask, gen):
    w = _block_w(Sig, U, i, j)
    al, be, rho = _qpart(*w)
    o00, o01 = _omega(al, be, rho)
    akp = (2.0 * beta / 3.0) * rho
    b0, nfail = sample_b0(akp, gen)
    if nfail:
        print(f"[hb WARNING] {nfail} sites failed b0 sampling; left unset", flush=True)
    nv = _rand_unit3(b0.shape, U.device, gen) \
        * torch.sqrt((1.0 - b0 * b0).clamp_min(0.0))[..., None]
    b00 = torch.complex(b0, nv[..., 2])
    b01 = torch.complex(nv[..., 1], nv[..., 0])
    b10 = torch.complex(-nv[..., 1], nv[..., 0])
    b11 = torch.complex(b0, -nv[..., 2])
    a00 = b00 * o00 - b01 * o01.conj()
    a01 = b00 * o01 + b01 * o00.conj()
    a10 = b10 * o00 - b11 * o01.conj()
    a11 = b10 * o01 + b11 * o00.conj()
    _apply_su2_left(U, i, j, a00, a01, a10, a11, mask)
    return nfail


def _or_subgroup(U, Sig, i, j, mask):
    w = _block_w(Sig, U, i, j)
    al, be, rho = _qpart(*w)
    o00, o01 = _omega(al, be, rho)
    a00 = o00 * o00 - o01 * o01.conj()        # Omega^2
    a01 = (2.0 * o00.real) * o01
    _apply_su2_left(U, i, j, a00, a01, -a01.conj(), a00.conj(), mask)


@torch.no_grad()
def cm_heatbath_sweep(U, beta, masks, gen):
    """One full Cabibbo-Marinari heat-bath sweep (2 colors x 3 subgroups)."""
    nfail = 0
    for mask in masks:
        Sig = staple(U)
        for (i, j) in SUBGROUPS:
            nfail += _hb_subgroup(U, Sig, beta, i, j, mask, gen)
    return U, nfail


@torch.no_grad()
def cm_overrelax_sweep(U, masks):
    """One full SU(2)-subgroup overrelaxation sweep (microcanonical)."""
    for mask in masks:
        Sig = staple(U)
        for (i, j) in SUBGROUPS:
            _or_subgroup(U, Sig, i, j, mask)
    return U


@torch.no_grad()
def sweep(U, beta, masks, gen, n_or=1):
    U, nfail = cm_heatbath_sweep(U, beta, masks, gen)
    for _ in range(n_or):
        U = cm_overrelax_sweep(U, masks)
    return U, nfail


@torch.no_grad()
def metropolis_sweep(U, beta, masks, gen, eps=0.4):
    """Independent cross-check sampler: random small SU(2) rotation in each
    subgroup block, symmetric proposal, Metropolis accept on the local action
    (beta/3) Re tr_2(a^dag w).  Shares no sampling logic with the heat bath.
    Returns (U, acceptance_fraction)."""
    n_acc, n_tot = 0.0, 0.0
    for mask in masks:
        Sig = staple(U)
        for (i, j) in SUBGROUPS:
            w00, w01, w10, w11 = _block_w(Sig, U, i, j)
            th = eps * (2.0 * torch.rand(w00.shape, dtype=torch.float64,
                                         device=U.device, generator=gen) - 1.0)
            nd = _rand_unit3(w00.shape, U.device, gen)
            c, s = torch.cos(th), torch.sin(th)
            a00 = torch.complex(c, s * nd[..., 2])
            a01 = torch.complex(s * nd[..., 1], s * nd[..., 0])
            a10 = torch.complex(-s * nd[..., 1], s * nd[..., 0])
            a11 = torch.complex(c, -s * nd[..., 2])
            dre = ((a00.conj() - 1.0) * w00 + a01.conj() * w01
                   + a10.conj() * w10 + (a11.conj() - 1.0) * w11).real
            logp = torch.clamp((beta / 3.0) * dre, max=0.0)
            r = torch.rand(w00.shape, dtype=torch.float64, device=U.device, generator=gen)
            acc = (r < torch.exp(logp)) & mask
            n_acc += float(acc.sum())
            n_tot += float(mask.expand_as(acc).sum())
            one = torch.ones_like(a00)
            zero = torch.zeros_like(a01)
            a00 = torch.where(acc, a00, one)
            a01 = torch.where(acc, a01, zero)
            a10 = torch.where(acc, a10, zero)
            a11 = torch.where(acc, a11, one)
            _apply_su2_left(U, i, j, a00, a01, a10, a11, mask)
    return U, n_acc / max(n_tot, 1.0)


@torch.no_grad()
def action(U, beta):
    """S[U] = -(beta/3) sum_{x,mu} Re Tr(U_x^dag U_{x+mu}), per configuration."""
    t = torch.zeros(U.shape[0], dtype=torch.float64, device=U.device)
    for dim in (1, 2):
        nb = torch.roll(U, -1, dims=dim)
        t = t + (U.conj() * nb).real.sum(dim=(-2, -1)).sum(dim=(1, 2))
    return -(beta / 3.0) * t


@torch.no_grad()
def thermalize(B, L, beta, device, gen, n_therm=1500, n_or=1, beta_start=0.5,
               anneal_frac=0.5, start="hot"):
    """Annealed thermalization (ramp held on host, cf. ref_chain_aware)."""
    from .pcm3 import random_config, cold_config, project_su3
    U = random_config(B, L, device, gen) if start == "hot" else cold_config(B, L, device)
    masks = bool_masks(L, L, device)
    n_ramp = max(1, int(anneal_frac * n_therm))
    sched = [beta_start + (beta - beta_start) * k / max(n_ramp - 1, 1)
             for k in range(n_ramp)] + [beta] * (n_therm - n_ramp)
    for it, b in enumerate(sched):
        U, _ = sweep(U, b, masks, gen, n_or=n_or)
        if (it + 1) % 500 == 0:
            U = project_su3(U)
    return project_su3(U), masks
