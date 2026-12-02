"""Field-dependent O(2) smearing — extends multi-shell with rho_k(R_k(x)).

Standard ``XYStoutSmearingO2`` uses a constant rho_k per shell.  This
module generalises it to

    rho_k(x) = rho_k_max * tanh(MLP_k(R_k_norm(x)))

where R_k_norm(x) = R_k(x) / |shell_k| is the per-site, per-shell
order parameter (in [0, 1]).  The MLP is shared across sites (equivariant
under translations) and depends only on the SCALAR field strength, so
the layer remains O(2)-equivariant under theta -> theta + alpha.

Why this should work better:
  * Inside ordered regions (R near 1, neighbours aligned), the linear
    smearing is "wasted" because the configuration is already smooth;
    the MLP can learn a *smaller* rho there to avoid over-correcting.
  * Near a vortex core (R near 0), the smearing tries to compute an
    average over disagreeing neighbours, generating spurious work; the
    MLP can learn a *smaller* rho to avoid breaking topology.
  * In the intermediate regime (where smearing helps), rho can be larger.

The Jacobian is no longer trivially closed-form (rho is now a per-site
function), but since the MLP depends only on FROZEN-sublattice neighbours,
when we update an active site theta_x, all rho_k(x) values are constants
during that update.  Hence the per-site forward map and its Jacobian
remain identical in form to the constant-rho case -- we just have a
per-site Z_x = sum_k rho_k(x) z_x^{(k)}.

Inverse is closed-form by the same analysis.
"""

import math
import torch
import torch.nn as nn

from .montecarlo import checkerboard_masks
from .smearing_o2 import SHELLS


class XYStoutSmearingO2Field(nn.Module):
    """Multi-shell, field-dependent O(2)-equivariant smearing.

    Parameters
    ----------
    L1, L2, D, device, dtype
    smearing_steps : int
    shells : tuple of shell names ('NN1', 'NN4', ...)
    rho_max_total : float
        Global cap on |Z_x|.
    hidden : int
        MLP hidden width (a small MLP per shell).
    rho_init : float
        Roughly the initial value of rho_k (in the limit of generic R_norm).
    """

    def __init__(self, L1, L2, D, device, dtype,
                 smearing_steps=1, shells=('NN1', 'NN4'),
                 rho_max_total=0.24, hidden=8, rho_init=1e-3):
        super().__init__()
        self.D = D
        self.smearing_steps = smearing_steps
        self.shells = list(shells)
        self.n_sh = len(self.shells)
        self.shell_sizes = [len(SHELLS[s]) for s in self.shells]
        self.rho_max_total = rho_max_total
        # Per-shell budget (worst case |z^{(k)}| = |shell_k|)
        self.rho_k_max = [rho_max_total / (self.n_sh * sz) for sz in self.shell_sizes]
        self.masks = checkerboard_masks(L1, L2, device, dtype)
        # MLP per (smearing_step, sublattice, shell):
        # input  = R_k_norm in [0,1] (one scalar)
        # hidden = `hidden` features with tanh nonlin
        # output = scalar in (-1,1) via final tanh -> rho_k = rho_k_max * out
        # Initialise so that output(any input) ~ rho_init/rho_k_max:
        self.hidden = hidden
        self.mlps = nn.ParameterList()
        # Stored as a list of dicts of params for compactness, indexed
        # [(sm * 2 + eo) * n_sh + k]
        for sm in range(smearing_steps):
            for eo in range(2):
                for k in range(self.n_sh):
                    rho_max_k = self.rho_k_max[k]
                    target = max(min(rho_init / rho_max_k, 0.5), -0.5)
                    bias_init = math.atanh(target) if target != 0 else 0.0
                    # 1 -> hidden -> 1 MLP: weights w1 (1,h), b1 (h),
                    # w2 (h,1), b2 ()
                    w1 = torch.zeros(1, hidden, device=device, dtype=dtype)
                    nn.init.normal_(w1, std=0.1)
                    b1 = torch.zeros(hidden, device=device, dtype=dtype)
                    w2 = torch.zeros(hidden, 1, device=device, dtype=dtype)
                    nn.init.normal_(w2, std=0.1)
                    b2 = torch.full((1,), bias_init, device=device, dtype=dtype)
                    self.mlps.append(nn.Parameter(
                        torch.cat([w1.flatten(), b1, w2.flatten(), b2])))

    def _mlp_index(self, sm, eo, k):
        return (sm * 2 + eo) * self.n_sh + k

    def _mlp_eval(self, sm, eo, k, R_norm):
        """Apply the small MLP at (sm, eo, k) to the per-site R_norm tensor.
        Returns a per-site tensor of rho_k values bounded by rho_k_max.
        """
        h = self.hidden
        flat = self.mlps[self._mlp_index(sm, eo, k)]
        w1 = flat[:h].view(1, h)
        b1 = flat[h:2 * h]
        w2 = flat[2 * h:3 * h].view(h, 1)
        b2 = flat[3 * h:3 * h + 1]
        x = R_norm.unsqueeze(-1)            # (..., 1)
        z = torch.tanh(x @ w1 + b1)         # (..., h)
        out = (z @ w2 + b2).squeeze(-1)     # (...)
        return self.rho_k_max[k] * torch.tanh(out)

    def _shell_complex_sum(self, cfgs, name):
        """Returns (cos_sum, sin_sum, R) for the named shell."""
        cos_acc = torch.zeros_like(cfgs)
        sin_acc = torch.zeros_like(cfgs)
        for dr, dc in SHELLS[name]:
            nb = torch.roll(cfgs, shifts=(dr, dc), dims=(1, 2))
            cos_acc = cos_acc + torch.cos(nb)
            sin_acc = sin_acc + torch.sin(nb)
        R = torch.sqrt(cos_acc ** 2 + sin_acc ** 2 + 1e-30)
        return cos_acc, sin_acc, R

    def _accumulate_Z(self, cfgs, sm, eo):
        """Z_x = sum_k rho_k(R_k(x)) * z_x^{(k)}, returning (Zr, Zi)."""
        Zr = torch.zeros_like(cfgs)
        Zi = torch.zeros_like(cfgs)
        for k, name in enumerate(self.shells):
            cos_k, sin_k, R_k = self._shell_complex_sum(cfgs, name)
            R_norm = R_k / float(self.shell_sizes[k])  # in [0, 1]
            rho_xk = self._mlp_eval(sm, eo, k, R_norm)  # per-site rho
            Zr = Zr + rho_xk * cos_k
            Zi = Zi + rho_xk * sin_k
        return Zr, Zi

    def forward(self, cfgs):
        dims = tuple(range(1, self.D + 1))
        dlogJ = torch.zeros(cfgs.shape[0], dtype=cfgs.dtype, device=cfgs.device)
        for sm in range(self.smearing_steps):
            for eo, mask in enumerate(self.masks):
                Zr, Zi = self._accumulate_Z(cfgs, sm, eo)
                R = torch.sqrt(Zr ** 2 + Zi ** 2 + 1e-30)
                alpha = torch.atan2(Zi, Zr)
                cosdiff = torch.cos(cfgs - alpha)
                wr = torch.cos(cfgs) + Zr
                wi = torch.sin(cfgs) + Zi
                theta_new = torch.atan2(wi, wr)
                num = 1.0 + R * cosdiff
                den = 1.0 + 2.0 * R * cosdiff + R ** 2
                logjac_site = torch.log(num.clamp(min=1e-30)) - torch.log(den.clamp(min=1e-30))
                cfgs = mask * theta_new + (1.0 - mask) * cfgs
                dlogJ = dlogJ + (mask * logjac_site).sum(dim=dims)
        return cfgs, 0.0, dlogJ

    def inverse(self, cfgs):
        dims = tuple(range(1, self.D + 1))
        dlogJ = torch.zeros(cfgs.shape[0], dtype=cfgs.dtype, device=cfgs.device)
        for sm in reversed(range(self.smearing_steps)):
            for eo_idx in reversed(range(len(self.masks))):
                mask = self.masks[eo_idx]
                Zr, Zi = self._accumulate_Z(cfgs, sm, eo_idx)
                R = torch.sqrt(Zr ** 2 + Zi ** 2 + 1e-30)
                alpha = torch.atan2(Zi, Zr)
                dp = cfgs - alpha
                c_p, s_p = torch.cos(dp), torch.sin(dp)
                disc = (1.0 - (R * s_p) ** 2).clamp(min=0.0)
                w_abs = R * c_p + torch.sqrt(disc)
                theta_old = torch.atan2(w_abs * s_p,
                                         w_abs * c_p - R) + alpha
                cosdiff = torch.cos(theta_old - alpha)
                num = 1.0 + R * cosdiff
                den = 1.0 + 2.0 * R * cosdiff + R ** 2
                logjac_inv = torch.log(den.clamp(min=1e-30)) - torch.log(num.clamp(min=1e-30))
                cfgs = mask * theta_old + (1.0 - mask) * cfgs
                dlogJ = dlogJ + (mask * logjac_inv).sum(dim=dims)
        return cfgs, 0.0, dlogJ

    def print_parameters(self):
        # show typical rho at R_norm = 0.5
        out = []
        with torch.no_grad():
            R_test = torch.full((1, 1), 0.5, device=self.mlps[0].device,
                                  dtype=self.mlps[0].dtype)
            for sm in range(self.smearing_steps):
                rhos = []
                for eo in range(2):
                    for k in range(self.n_sh):
                        rhos.append(float(self._mlp_eval(sm, eo, k, R_test).item()))
                out.append(rhos)
        return out
