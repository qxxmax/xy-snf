"""
Masked "XY stout" smearing layer: the deterministic, learnable coupling layer
of the SNF. Mirrors snf_su3/snf_code/smearing.py (Smearing) for angle variables.

For a checkerboard-masked sublattice (neighbors frozen on the other sublattice),
each site is transformed by an invertible circle map with analytic Jacobian:

  z_x   = sum_{neighbors} e^{i theta_y} = R_x e^{i phi_x}   (frozen)
  w_x   = e^{i theta_x} + rho * z_x
  theta'_x = arg(w_x)
  d theta'_x / d theta_x = (1 + rho R_x cos(theta_x - phi_x)) / |w_x|^2
                         = num / den,
      num = 1 + rho R cos(theta - phi)
      den = 1 + 2 rho R cos(theta - phi) + (rho R)^2

rho is bounded as rho = rho_max * sigmoid(param) < 1/4, which guarantees
rho * R < 1 (R <= 4) and hence strict invertibility (num > 0). rho is the
learnable analogue of the stout-smearing parameter, one value per
(smearing_step, sublattice).
"""

import math
import numpy as np
import torch

from .montecarlo import checkerboard_masks, local_field_parts


class XYStoutSmearing(torch.nn.Module):
    def __init__(self, L1, L2, D, device, dtype,
                 smearing_steps=1, rho_max=0.24, rho_init=0.0):
        super().__init__()
        self.D = D
        self.smearing_steps = smearing_steps
        self.rho_max = rho_max
        self.masks = checkerboard_masks(L1, L2, device, dtype)

        # rho = rho_max * sigmoid(raw); choose raw so that rho ~ rho_init.
        # NOTE: we DON'T initialize at exactly 0 (raw=-10) because that
        # saturates the sigmoid (d rho / d raw -> 0), making the optimizer
        # unable to discover the right scale.  Instead we use a small but
        # non-saturated init (rho ~ 1e-3), close enough to NE-MCMC that
        # var(W) doesn't explode, but with a well-defined gradient signal.
        if rho_init <= 0.0:
            rho_init = 1e-3
        frac = min(max(rho_init / rho_max, 1e-4), 1 - 1e-4)
        raw0 = math.log(frac / (1.0 - frac))
        self.raw = torch.nn.Parameter(
            torch.full((smearing_steps, 2), raw0, device=device, dtype=dtype))

    def rho(self, sm, eo):
        return self.rho_max * torch.sigmoid(self.raw[sm, eo])

    def forward(self, cfgs):
        dims = tuple(range(1, self.D + 1))
        dlogJ = torch.zeros(cfgs.shape[0], dtype=cfgs.dtype, device=cfgs.device)
        for sm in range(self.smearing_steps):
            for eo, mask in enumerate(self.masks):
                alpha, R = local_field_parts(cfgs, self.D)  # phi, R (frozen nbrs)
                rho = self.rho(sm, eo)
                rhoR = rho * R
                cosdiff = torch.cos(cfgs - alpha)

                wr = torch.cos(cfgs) + rhoR * torch.cos(alpha)
                wi = torch.sin(cfgs) + rhoR * torch.sin(alpha)
                theta_new = torch.atan2(wi, wr)

                num = 1.0 + rhoR * cosdiff
                den = 1.0 + 2.0 * rhoR * cosdiff + rhoR ** 2
                logjac_site = torch.log(num) - torch.log(den)

                cfgs = mask * theta_new + (1.0 - mask) * cfgs
                dlogJ = dlogJ + (mask * logjac_site).sum(dim=dims)
        return cfgs, 0.0, dlogJ

    def inverse(self, cfgs):
        """Closed-form inverse of forward().

        Forward (per active site, with frozen neighbours):
            w = e^{i theta} + rhoR e^{i phi},      theta' = arg(w) = phi + Delta',
        where Delta' = theta' - phi.  Equivalently w = |w| e^{i theta'}, so
            e^{i theta} = w - rhoR e^{i phi} = |w| e^{i theta'} - rhoR e^{i phi}.
        Taking the modulus squared,
            1 = |w|^2 - 2 rhoR |w| cos(Delta') + rhoR^2,
        a quadratic in |w| with positive root
            |w| = rhoR cos(Delta') + sqrt(1 - rhoR^2 sin^2(Delta')).
        Then  theta = atan2( |w| sin(Delta'), |w| cos(Delta') - rhoR ) + phi.

        rho_max < 1/4 and R <= 4 guarantee rhoR < 1, so the radicand
        1 - rhoR^2 sin^2 Delta' >= 1 - rhoR^2 > 0 and the + root is the
        unique physical one.

        log|d theta / d theta'| = -log|d theta' / d theta|, evaluated at the
        recovered theta (same closed form as forward's logjac, with sign
        flipped).

        Applied in REVERSE sublattice order (odd then even, then over
        smearing_steps in reverse) so that the composition with forward
        gives the identity.
        """
        dims = tuple(range(1, self.D + 1))
        dlogJ = torch.zeros(cfgs.shape[0], dtype=cfgs.dtype, device=cfgs.device)
        for sm in reversed(range(self.smearing_steps)):
            for eo_idx in reversed(range(len(self.masks))):
                mask = self.masks[eo_idx]
                alpha, R = local_field_parts(cfgs, self.D)
                rho = self.rho(sm, eo_idx)
                rhoR = rho * R
                dp = cfgs - alpha            # Delta' on active sites
                c_p, s_p = torch.cos(dp), torch.sin(dp)
                disc = (1.0 - (rhoR * s_p) ** 2).clamp(min=0.0)
                w_abs = rhoR * c_p + torch.sqrt(disc)
                theta_old = torch.atan2(w_abs * s_p,
                                         w_abs * c_p - rhoR) + alpha
                cosdiff = torch.cos(theta_old - alpha)
                num = 1.0 + rhoR * cosdiff
                den = 1.0 + 2.0 * rhoR * cosdiff + rhoR ** 2
                logjac_inv = torch.log(den) - torch.log(num)
                cfgs = mask * theta_old + (1.0 - mask) * cfgs
                dlogJ = dlogJ + (mask * logjac_inv).sum(dim=dims)
        return cfgs, 0.0, dlogJ

    def print_parameters(self):
        out = []
        for sm in range(self.smearing_steps):
            for eo in range(2):
                out.append(float(self.rho(sm, eo).detach().cpu()))
        return out
