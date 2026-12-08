"""Masked affine "smearing" layer for phi^4, the deterministic learnable
component of the SNF.

Each layer updates one checkerboard sublattice with a linear, invertible map
whose neighbours sit on the FROZEN sublattice:

    phi'_x = (1 + a) * phi_x + rho * N(phi)_x        (x in active sublattice)

where N(phi)_x = sum over the 4 nearest neighbours (all on frozen
sublattice).  Per-site Jacobian = (1+a), constant -> log|J| = log(1+a)
per active site.

For stability we parametrize  a = a_max * tanh(raw_a)  with a_max=0.5 so
that 1+a in [0.5, 1.5] (strictly positive).  rho is unconstrained but
in practice converges to small values.  Each (smearing_step, sublattice)
gets its own (a, rho).

This is the closest direct analogue of the SU(3) masked stout layer for a
scalar field: a linear local map with analytic Jacobian.  More importantly
it can do something XY smearing cannot -- *rescale* the field, which for
phi^4 is essential because samples at small kappa and at large kappa have
very different variances.
"""
import math
import torch
import torch.nn as nn


def _checkerboard_masks(L, device, dtype):
    idx = torch.arange(L, device=device)
    cb = ((idx.view(L, 1) + idx.view(1, L)) % 2).to(dtype)
    even = (cb == 0).to(dtype)
    odd = (cb == 1).to(dtype)
    return [even.unsqueeze(0), odd.unsqueeze(0)]


def _sym_neighbor_sum(phi):
    return (torch.roll(phi, 1, dims=1) + torch.roll(phi, -1, dims=1) +
            torch.roll(phi, 1, dims=2) + torch.roll(phi, -1, dims=2))


class Phi4Smearing(nn.Module):
    """Masked affine smearing for scalar phi.

    phi'_x = (1 + a) * phi_x + rho * sum_{nn} phi_y      (x in active sublat)

    Both a and rho are bounded via tanh to a_max and rho_max respectively, so
    they cannot blow up during training.  log|J| per active site = log(1+a),
    a constant over the lattice (analytic, no neighbour dependence).
    """
    def __init__(self, L, device, dtype, smearing_steps=1,
                 a_max=0.2, rho_max=0.05,
                 a_init=0.0, rho_init=1e-3):
        super().__init__()
        self.L = L
        self.smearing_steps = smearing_steps
        self.a_max = a_max
        self.rho_max = rho_max
        self.masks = _checkerboard_masks(L, device, dtype)
        # raw_a -> a = a_max tanh(raw_a),    raw_rho -> rho = rho_max tanh(raw_rho)
        a_frac = max(min(a_init / a_max, 0.95), -0.95) if a_max > 0 else 0.0
        rho_frac = max(min(rho_init / rho_max, 0.95), -0.95) if rho_max > 0 else 0.0
        raw_a0 = math.atanh(a_frac) if a_frac != 0 else 0.0
        raw_rho0 = math.atanh(rho_frac) if rho_frac != 0 else 0.0
        init = torch.empty(smearing_steps, 2, 2, device=device, dtype=dtype)
        init[..., 0] = raw_a0
        init[..., 1] = raw_rho0
        self.raw = nn.Parameter(init)

    def coef(self, sm, eo):
        raw_a = self.raw[sm, eo, 0]
        raw_rho = self.raw[sm, eo, 1]
        a = self.a_max * torch.tanh(raw_a)
        rho = self.rho_max * torch.tanh(raw_rho)
        return 1.0 + a, rho

    def forward(self, phi):
        dlogJ = torch.zeros(phi.shape[0], dtype=phi.dtype, device=phi.device)
        V_per_color = phi.shape[1] * phi.shape[2] // 2
        for sm in range(self.smearing_steps):
            for eo, mask in enumerate(self.masks):
                scale, rho = self.coef(sm, eo)
                nbrs = _sym_neighbor_sum(phi)
                new = scale * phi + rho * nbrs
                phi = mask * new + (1.0 - mask) * phi
                dlogJ = dlogJ + torch.log(torch.abs(scale)) * V_per_color
        return phi, 0.0, dlogJ

    def print_parameters(self):
        out = []
        for sm in range(self.smearing_steps):
            for eo in range(2):
                s, r = self.coef(sm, eo)
                out.append((float(s.detach().cpu()), float(r.detach().cpu())))
        return out
