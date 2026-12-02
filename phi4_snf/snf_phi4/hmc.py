"""HMC kernel for 2D phi^4 (matches gram_lattice/phi4.py.hmc_step).

Used both as the stochastic NED kernel inside the SNF and as a reference
sampler.  Each call performs one leapfrog HMC update; returns updated phi.
"""
import math
import torch
from .physics import Phi4Action, force


def hmc_step(phi, kappa, n_leap=10, dt=0.1, lam=0.022, h=0.0):
    """Batched HMC, returns (phi_new, accept_mask[B])."""
    B = phi.shape[0]
    act = Phi4Action(lam=lam, h=h)
    p = torch.randn_like(phi)
    H0 = 0.5 * (p * p).sum(dim=(1, 2)) + act(phi, kappa)

    phi_t = phi.clone()
    p_t = p + 0.5 * dt * force(phi_t, kappa, lam, h)
    for _ in range(n_leap - 1):
        phi_t = phi_t + dt * p_t
        p_t = p_t + dt * force(phi_t, kappa, lam, h)
    phi_t = phi_t + dt * p_t
    p_t = p_t + 0.5 * dt * force(phi_t, kappa, lam, h)

    H1 = 0.5 * (p_t * p_t).sum(dim=(1, 2)) + act(phi_t, kappa)
    dH = H1 - H0
    u = torch.rand(B, device=phi.device, dtype=phi.dtype)
    acc = (u < torch.exp(torch.clamp(-dH, max=0.0))).to(phi.dtype)
    acc3 = acc.view(B, 1, 1)
    phi_new = acc3 * phi_t + (1 - acc3) * phi
    return phi_new, acc


def hmc_thermalize(n_samples, L, kappa, device, dtype, n_therm=200,
                   n_leap=10, dt=0.1, lam=0.022, h=0.0, scale=1.0):
    phi = scale * torch.randn(n_samples, L, L, device=device, dtype=dtype)
    accs = []
    for _ in range(n_therm):
        phi, acc = hmc_step(phi, kappa, n_leap=n_leap, dt=dt, lam=lam, h=h)
        accs.append(float(acc.mean().item()))
    return phi, float(sum(accs[-max(1, n_therm // 4):]) / max(1, n_therm // 4))


def init_hmc_kernel(n_leap=10, dt=0.1, lam=0.022, h=0.0):
    """Return an update(phi, kappa, device=None) closure suitable as
    the stochastic NED_update kernel inside the SNF."""
    def update(phi, kappa, device=None):
        phi_new, _ = hmc_step(phi, float(kappa), n_leap=n_leap, dt=dt,
                              lam=lam, h=h)
        return phi_new
    return update
