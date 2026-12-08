"""
2D XY model: action and observables.

Mirrors the role of snf_su3/snf_code/distributions.py (S_SUN), but for the
site-based XY field theta in [0, 2*pi). Configuration shape: (bs, L, L).
"""

import math
import torch


class XYAction:
    """S(theta, beta) = -beta * sum_{x,mu} cos(theta_x - theta_{x+mu}).

    D directions (here D=2). Returns per-configuration action, shape (bs,).
    """
    def __init__(self, D=2):
        self.D = D

    def __call__(self, cfgs, beta):
        dims = tuple(range(1, self.D + 1))
        retr = torch.zeros(cfgs.shape[0], dtype=cfgs.dtype, device=cfgs.device)
        for mu in range(1, self.D + 1):
            retr = retr + torch.cos(cfgs - torch.roll(cfgs, -1, dims=mu)).sum(dim=dims)
        return -beta * retr


def wrap_angle(theta):
    """Wrap to (-pi, pi]."""
    return (theta + math.pi) % (2 * math.pi) - math.pi


def local_field(cfgs, D=2):
    """Complex sum of neighbor spins at each site: z_x = sum_{+/-mu} e^{i theta_y}.

    Returns complex tensor of shape (bs, L, L).
    """
    z = torch.zeros_like(cfgs, dtype=torch.complex128 if cfgs.dtype == torch.float64
                         else torch.complex64)
    for mu in range(1, D + 1):
        z = z + torch.exp(1j * torch.roll(cfgs, -1, dims=mu))
        z = z + torch.exp(1j * torch.roll(cfgs, 1, dims=mu))
    return z


# ----------------------------------------------------------------------
# Observables (per-configuration, shape (bs,))
# ----------------------------------------------------------------------

def energy_density(cfgs, J=1.0, D=2):
    dims = tuple(range(1, D + 1))
    V = 1
    for d in range(1, D + 1):
        V *= cfgs.shape[d]
    e = torch.zeros(cfgs.shape[0], dtype=cfgs.dtype, device=cfgs.device)
    for mu in range(1, D + 1):
        e = e + torch.cos(cfgs - torch.roll(cfgs, -1, dims=mu)).sum(dim=dims)
    return -J * e / V


def magnetization(cfgs, D=2):
    dims = tuple(range(1, D + 1))
    mx = torch.cos(cfgs).mean(dim=dims)
    my = torch.sin(cfgs).mean(dim=dims)
    return torch.sqrt(mx ** 2 + my ** 2)


def internal_energy_total(cfgs, J=1.0, D=2):
    """Total internal energy E = -J sum_{x,mu} cos(theta_x - theta_{x+mu}).

    Per configuration, shape (bs,). Used for the specific heat
    Cv = beta^2 (<E^2> - <E>^2) / V.
    """
    dims = tuple(range(1, D + 1))
    e = torch.zeros(cfgs.shape[0], dtype=cfgs.dtype, device=cfgs.device)
    for mu in range(1, D + 1):
        e = e + torch.cos(cfgs - torch.roll(cfgs, -1, dims=mu)).sum(dim=dims)
    return -J * e


def helicity_modulus(cfgs, beta, J=1.0):
    """Helicity modulus along x-direction (dim=2). 2D only.

    Upsilon = (J/V) <sum cos(dx)> - (beta J^2 / V) <(sum sin(dx))^2>.
    Returns the per-config integrand; average over configs gives Upsilon.
    """
    dx = cfgs - torch.roll(cfgs, -1, dims=2)
    V = cfgs.shape[1] * cfgs.shape[2]
    cos_sum = torch.cos(dx).sum(dim=(1, 2))
    sin_sq = torch.sin(dx).sum(dim=(1, 2)) ** 2
    return (J * cos_sum - beta * J * J * sin_sq) / V


def vortex_density(cfgs):
    """Vortex density via plaquette winding. 2D only.

    The plaquette sum of WRAPPED nearest-neighbor phase differences equals
    2*pi*q with integer vorticity q in {-1,0,+1}. We must NOT wrap that sum
    again (wrap(+/-2pi)=0 would erase every vortex); instead divide by 2*pi
    and round to recover q. Density = (number of +/- vortices) / V.
    """
    dx = wrap_angle(torch.roll(cfgs, -1, dims=2) - cfgs)
    dy = wrap_angle(torch.roll(cfgs, -1, dims=1) - cfgs)
    dx_y = wrap_angle(torch.roll(cfgs, (-1, -1), dims=(1, 2)) - torch.roll(cfgs, -1, dims=1))
    dy_x = wrap_angle(torch.roll(cfgs, (-1, -1), dims=(1, 2)) - torch.roll(cfgs, -1, dims=2))
    plaq = dx + dy_x - dx_y - dy
    winding = torch.round(plaq / (2 * math.pi))
    V = cfgs.shape[1] * cfgs.shape[2]
    return winding.abs().sum(dim=(1, 2)) / V
