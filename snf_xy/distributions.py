"""
Prior distribution for the XY SNF.

Mirrors snf_su3/snf_code/distributions.py (PriorSUN), but the equilibrium base
distribution q0 at beta0 is sampled with the Wolff cluster algorithm, which has
no critical slowing down for the XY model. This removes autocorrelation bias on
the prior side of the non-equilibrium evolution.
"""

import math
import torch

from .wolff import wolff_sweep


class PriorXY:
    def __init__(self, init_shape, action, beta, therm_steps, mcmc_steps,
                 device, dtype, J=1.0):
        self.init_shape = init_shape  # (bs, L, L)
        self.action = action
        self.beta = beta
        self.therm_steps = therm_steps
        self.mcmc_steps = mcmc_steps
        self.device = device
        self.dtype = dtype
        self.J = J

    def __call__(self, cfgs=None):
        if cfgs is not None:
            for _ in range(self.mcmc_steps):
                cfgs = wolff_sweep(cfgs, self.beta, self.J)
        else:
            cfgs = self.therm()
        return cfgs, self.action(cfgs, self.beta)

    def therm(self):
        cfgs = torch.rand(self.init_shape, device=self.device,
                          dtype=self.dtype) * 2 * math.pi
        for _ in range(self.therm_steps):
            cfgs = wolff_sweep(cfgs, self.beta, self.J)
        return cfgs
