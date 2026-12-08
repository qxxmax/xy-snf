"""2D phi^4 lattice action and observables.

Action (Hasenbusch / hopping parametrization, identical to
gram_lattice/phi4.py):

    S(phi) = sum_x [ (1-2*lam)*phi_x^2 + lam*phi_x^4
                     - 2*kappa * phi_x * sum_{mu>0} phi_{x+mu}
                     - h * phi_x ]

Throughout we batch on shape (B, L, L) with float32 by default.
"""
import torch


def _fwd_neighbor_sum(phi):
    return torch.roll(phi, 1, dims=1) + torch.roll(phi, 1, dims=2)


def _sym_neighbor_sum(phi):
    return (torch.roll(phi, 1, dims=1) + torch.roll(phi, -1, dims=1) +
            torch.roll(phi, 1, dims=2) + torch.roll(phi, -1, dims=2))


class Phi4Action:
    """S(phi, kappa)."""
    def __init__(self, lam=0.022, h=0.0):
        self.lam = lam
        self.h = h

    def __call__(self, phi, kappa):
        lam, h = self.lam, self.h
        phi2 = phi * phi
        dens = (1 - 2 * lam) * phi2 + lam * phi2 * phi2
        dens = dens - 2 * kappa * phi * _fwd_neighbor_sum(phi)
        if h != 0.0:
            dens = dens - h * phi
        return dens.sum(dim=(1, 2))


def force(phi, kappa, lam=0.022, h=0.0):
    """F = -dS/dphi."""
    grad_S = 2 * (1 - 2 * lam) * phi + 4 * lam * phi * phi * phi
    grad_S = grad_S - 2 * kappa * _sym_neighbor_sum(phi)
    if h != 0.0:
        grad_S = grad_S - h
    return -grad_S


def magnetization(phi):
    return phi.mean(dim=(1, 2))


def magnetization_abs(phi):
    return phi.mean(dim=(1, 2)).abs()


def energy_density(phi, kappa, lam=0.022):
    """Per-site action density, intensive."""
    phi2 = phi * phi
    dens = (1 - 2 * lam) * phi2 + lam * phi2 * phi2
    dens = dens - 2 * kappa * phi * _fwd_neighbor_sum(phi)
    V = phi.shape[1] * phi.shape[2]
    return dens.sum(dim=(1, 2)) / V


def phi_squared_mean(phi):
    """<phi^2> per site, an intensive scalar order parameter."""
    return (phi * phi).mean(dim=(1, 2))


def two_point_susceptibility(phi):
    """chi_2 = (1/V) sum_{x,y} <phi_x phi_y> = V * <m^2>_signed.
    Intensive form: chi_2/V = <m>^2 in symmetric phase (small), -> larger in broken.
    We return chi_intensive = V * Var(m_signed) and chi_abs = V * Var(|m|)."""
    raise NotImplementedError  # we compute these inline in runners with weights.
