"""
Monte Carlo updates for the 2D XY model and the stochastic NE layer.

Mirrors snf_su3/snf_code/montecarlo.py:
  - heatbath / overrelaxation link updates  ->  XY site updates
  - init_hb(...) returns an `update(cfgs, beta, device)` closure
  - NED_update(torch.nn.Module): a stochastic layer that performs MC updates
    at a fixed beta and returns the exchanged pseudo-heat Q = Delta S.

XY heatbath: the conditional p(theta_x | neighbors) is von Mises with
  concentration kappa = beta * |z_x|, mean alpha_x = arg(z_x),
  where z_x = sum_{neighbors} e^{i theta_y}.
XY overrelaxation: theta_x -> 2*alpha_x - theta_x (microcanonical reflection).
Both satisfy detailed balance w.r.t. p_beta, so they are valid NE-MCMC kernels.
"""

import math
import torch

from .physics import wrap_angle


def checkerboard_masks(L1, L2, device, dtype):
    rr, cc = torch.meshgrid(torch.arange(L1, device=device),
                            torch.arange(L2, device=device), indexing='ij')
    parity = (rr + cc) % 2
    m0 = (parity == 0).to(dtype)
    m1 = (parity == 1).to(dtype)
    return [m0, m1]


def local_field_parts(cfgs, D=2):
    """Return (alpha, h) where z_x = sum_nbr e^{i theta_y} = h_x e^{i alpha_x}."""
    cos_acc = torch.zeros_like(cfgs)
    sin_acc = torch.zeros_like(cfgs)
    for mu in range(1, D + 1):
        for shift in (-1, 1):
            nb = torch.roll(cfgs, shift, dims=mu)
            cos_acc = cos_acc + torch.cos(nb)
            sin_acc = sin_acc + torch.sin(nb)
    h = torch.sqrt(cos_acc ** 2 + sin_acc ** 2)
    alpha = torch.atan2(sin_acc, cos_acc)
    return alpha, h


def heatbath_update(cfgs, beta, mask, D=2):
    alpha, h = local_field_parts(cfgs, D)
    kappa = (beta * h).clamp(min=1e-12)
    vm = torch.distributions.VonMises(alpha, kappa)
    proposal = vm.sample()
    return mask * proposal + (1.0 - mask) * cfgs


def overrelaxation_update(cfgs, mask, D=2):
    alpha, _ = local_field_parts(cfgs, D)
    reflected = wrap_angle(2.0 * alpha - cfgs)
    return mask * reflected + (1.0 - mask) * cfgs


def init_update(L1, L2, D, orsteps, device, dtype):
    """Return an update(cfgs, beta, device) closure (heatbath + overrelaxation)."""
    masks = checkerboard_masks(L1, L2, device, dtype)

    def update(cfgs, beta, device=None):
        for m in masks:
            cfgs = heatbath_update(cfgs, beta, m, D)
        for _ in range(orsteps):
            for m in masks:
                cfgs = overrelaxation_update(cfgs, m, D)
        return cfgs

    return update


class NED_update(torch.nn.Module):
    """Non-equilibrium stochastic layer: MC updates at fixed beta, returns heat.

    The MC kernel uses random draws (von Mises sampling, Metropolis
    accept/reject, Wolff cluster growth) whose gradients are either ill-defined
    or pathologically large.  The correct SNF formulation treats the stochastic
    kernel as a SAMPLER (not a differentiable transformation): gradients flow
    through (i) the smearing layers' analytic log-Jacobian, (ii) the
    re-evaluation of the action S_beta at the OUTPUT of this layer, but NOT
    back through the MC moves themselves.

    We therefore *detach* the configuration before running MC, then evaluate
    S_new on the result.  s_old (BEFORE MC) is computed WITH gradients so
    that the smearing layers preceding this NED step still receive a signal.

    This is the standard recipe in the SNF/Jarzynski literature and matches
    snf_su3.  Without it, the gradient norm explodes (we measured ~1e+45)
    because backprop chains through O(n_step) stochastic accept/reject ops,
    each of which has effectively infinite Lipschitz constant near the
    Metropolis decision boundary.
    """
    def __init__(self, action, beta, update, device, nupdates=1):
        super().__init__()
        self.action = action
        self.update = update
        self.beta = beta
        self.nupdates = nupdates
        self.device = device

    def forward(self, cfgs):
        s_old = self.action(cfgs, self.beta)
        cfgs_detached = cfgs.detach()
        with torch.no_grad():
            for _ in range(self.nupdates):
                cfgs_detached = self.update(cfgs_detached, self.beta, self.device)
        # Re-evaluate S_new on the MC output, in a differentiable wrapper
        # (only useful so that downstream smearing's logJ can use it; the
        # value itself is detached from the upstream smearing parameters).
        s_new = self.action(cfgs_detached, self.beta)
        return cfgs_detached, s_new - s_old, 0.0
