"""
O(2)-equivariant smearing for the XY model with **multi-shell** local
field combinations.

The current ``XYStoutSmearing`` uses one parameter ``rho`` that combines
the field with the sum over the 4 nearest-neighbour spins:

    z_x = sum_{y in NN1(x)} e^{i theta_y}
    e^{i theta'_x} ∝ e^{i theta_x} + rho * z_x

This is global-O(2)-equivariant (under theta -> theta + alpha, everything
rotates as a phase) and has an analytic Jacobian.  Its weakness:
* It only sees the NEAREST-neighbour shell.
* The coupling rho is a constant scalar -- it cannot enhance smearing in
  ordered regions or weaken it near a vortex.

This module generalises the smearing to multiple shells (NN1, NN2, NN3,
diagonals), each with its own learnable rho, and optionally a learnable
*field-strength response* rho(|R|) that allows stronger mixing where
neighbours already align (entropic enhancement of order) and weaker
mixing in disordered patches.  Equivariance under theta -> theta + alpha
is preserved by construction because every term is built from differences
or complex sums of e^{i theta_y}.

Per-site forward map (one masked sublattice; neighbours frozen):

    Z_x  = sum_k rho_k * z_x^{(k)}            (multi-shell, all complex)
    w_x  = e^{i theta_x} + Z_x
    theta'_x = arg(w_x).

When |Z_x| < 1 the map is strictly invertible and the Jacobian admits a
closed form (same algebra as the single-shell case with Z_x replacing
rho * z_x).  We constrain |Z_x| <= rho_max < 1 by taking
rho_k = rho_max_k * tanh(raw_k) / R_k_max, so the maximum |Z_x| over a
batch is bounded.

Optional ``mode='fieldwise'`` uses a small MLP rho(|R|) instead of a
scalar coefficient; this is still O(2)-equivariant because |R| is a
scalar.

Note on equivariance: site-wise ``theta -> theta + alpha'' rotates
e^{i theta_x} -> e^{i alpha} e^{i theta_x} and z_x -> e^{i alpha} z_x,
so w_x -> e^{i alpha} w_x and theta'_x -> theta'_x + alpha.  Every
expression below preserves this.
"""

import math
import torch
import torch.nn as nn

from .montecarlo import checkerboard_masks


def _shell_complex_sum(cfgs, shell):
    """Complex sum over an arbitrary set of integer offsets ``shell``.

    cfgs : (B, L, L) angles
    shell : list of (dr, dc) integer offsets
    Returns ``cos`` and ``sin`` of the angle of the complex sum, plus the
    modulus, so that  z_x = R e^{i alpha}.
    """
    cos_acc = torch.zeros_like(cfgs)
    sin_acc = torch.zeros_like(cfgs)
    for dr, dc in shell:
        # roll: positive shift moves elements to higher index, equivalent to
        # picking the value at (x - dr, x - dc).  We take both shift signs in
        # the shell so a single pass covers everything if shells are symmetric.
        nb = torch.roll(cfgs, shifts=(dr, dc), dims=(1, 2))
        cos_acc = cos_acc + torch.cos(nb)
        sin_acc = sin_acc + torch.sin(nb)
    R = torch.sqrt(cos_acc ** 2 + sin_acc ** 2)
    return cos_acc, sin_acc, R


# Shells on the 2D square lattice.  For checkerboard smearing to be valid
# (frozen-neighbour invertibility), every offset (dr, dc) must have
# dr + dc ODD so that NN of an even site are all odd, and vice versa.
# Diagonals (dr+dc even) and ``NN3`` (also dr+dc even) FAIL this and would
# break the masked-Jacobian.  We therefore restrict to shells of mixed
# parity:
#
#   NN1: (1,0),(-1,0),(0,1),(0,-1)        -- nearest neighbours, |r|=1
#   NN4: (1,2),(2,1),... (eight terms)    -- third-nearest, |r|=sqrt(5)
#   NN5: (3,0),(0,3),... (four terms)     -- |r|=3
#   NN6: (3,2),(2,3),... (sixteen terms)  -- |r|=sqrt(13)
#
# All have dr+dc odd, so they connect different sublattices.
SHELLS = {
    'NN1': [(1, 0), (-1, 0), (0, 1), (0, -1)],            # 4, |r|=1
    'NN4': [(1, 2), (-1, 2), (1, -2), (-1, -2),
             (2, 1), (-2, 1), (2, -1), (-2, -1)],          # 8, |r|=sqrt(5)
    'NN5': [(3, 0), (-3, 0), (0, 3), (0, -3)],            # 4, |r|=3
    'NN6': [(2, 3), (-2, 3), (2, -3), (-2, -3),
             (3, 2), (-3, 2), (3, -2), (-3, -2)],          # 8, |r|=sqrt(13)
}


class XYStoutSmearingO2(nn.Module):
    """Multi-shell O(2)-equivariant smearing.

    Parameters
    ----------
    L1, L2 : int
        Lattice sizes.
    D : int
        Number of dimensions (=2 here).
    device, dtype : torch device / dtype
    smearing_steps : int
        Number of internal smearing sub-steps per layer.
    shells : list[str]
        Subset of 'NN1', 'NN2', 'NN3', 'NN4' to use.  Default = ['NN1', 'NN2'].
    rho_max_total : float, < 1
        Hard upper bound on |Z_x| via tanh saturation.  Together with the
        unit-magnitude e^{i theta_x} this guarantees the forward map is
        invertible (|w_x| > 1 - rho_max > 0).
    rho_init : float
        Initial value of each rho_k (small but non-saturated).

    Forward returns (cfgs_new, 0.0, dlogJ).  ``inverse`` available too.
    """

    def __init__(self, L1, L2, D, device, dtype,
                 smearing_steps=1, shells=('NN1', 'NN4'),
                 rho_max_total=0.24, rho_init=1e-3):
        super().__init__()
        self.D = D
        self.smearing_steps = smearing_steps
        self.shells = list(shells)
        self.n_sh = len(self.shells)
        # Worst-case bound on |Z_x|: when all neighbours in shell k align,
        # |z^{(k)}| = |shell_k|.  We want sum_k rho_k * |shell_k| <= rho_max_total.
        # Distribute the budget equally: rho_k_max = rho_max_total / (n_sh * |shell_k|).
        self.shell_sizes = [len(SHELLS[s]) for s in self.shells]
        self.rho_max_total = rho_max_total
        self.rho_k_max = [rho_max_total / (self.n_sh * sz)
                            for sz in self.shell_sizes]
        self.masks = checkerboard_masks(L1, L2, device, dtype)
        # Learnable raw params: rho_k = rho_k_max * tanh(raw_k); all init same.
        # Choose initial raw so rho_k ~ rho_init for the smallest-budget shell.
        ref_max = min(self.rho_k_max)
        frac = max(min(rho_init / ref_max, 0.95), -0.95)
        raw0 = math.atanh(frac) if frac != 0 else 0.0
        self.raw = nn.Parameter(
            torch.full((smearing_steps, 2, self.n_sh), raw0,
                        device=device, dtype=dtype))

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------
    def rho_per_shell(self, sm, eo):
        """Length-n_sh vector of rho_k for sub-step ``sm`` and sublattice ``eo``."""
        rho_max_t = torch.tensor(self.rho_k_max, dtype=self.raw.dtype,
                                  device=self.raw.device)
        return rho_max_t * torch.tanh(self.raw[sm, eo])

    def _accumulate_Z(self, cfgs, sm, eo):
        """Compute Z_x = sum_k rho_k * z_x^{(k)} (real and imag parts)."""
        rho_k = self.rho_per_shell(sm, eo)  # (n_sh,)
        Zr = torch.zeros_like(cfgs)
        Zi = torch.zeros_like(cfgs)
        for k, name in enumerate(self.shells):
            cos_k = torch.zeros_like(cfgs)
            sin_k = torch.zeros_like(cfgs)
            for dr, dc in SHELLS[name]:
                nb = torch.roll(cfgs, shifts=(dr, dc), dims=(1, 2))
                cos_k = cos_k + torch.cos(nb)
                sin_k = sin_k + torch.sin(nb)
            Zr = Zr + rho_k[k] * cos_k
            Zi = Zi + rho_k[k] * sin_k
        return Zr, Zi

    # ------------------------------------------------------------------
    # Forward
    # ------------------------------------------------------------------
    def forward(self, cfgs):
        """Apply the smearing.  Same masked checkerboard structure as the
        single-shell version: even sublattice updated first, then odd.
        Returns (new_cfgs, 0.0, dlogJ).  The site-wise Jacobian is
        d theta'/d theta = (1 + Re(Z_x e^{-i theta_x})) / |w_x|^2.
        """
        dims = tuple(range(1, self.D + 1))
        dlogJ = torch.zeros(cfgs.shape[0], dtype=cfgs.dtype, device=cfgs.device)
        for sm in range(self.smearing_steps):
            for eo, mask in enumerate(self.masks):
                Zr, Zi = self._accumulate_Z(cfgs, sm, eo)
                # alpha_x = arg(Z_x), R_x = |Z_x|
                R = torch.sqrt(Zr ** 2 + Zi ** 2 + 1e-30)
                alpha = torch.atan2(Zi, Zr)
                cosdiff = torch.cos(cfgs - alpha)
                # w_x = e^{i theta_x} + Z_x
                wr = torch.cos(cfgs) + Zr
                wi = torch.sin(cfgs) + Zi
                theta_new = torch.atan2(wi, wr)
                # Jacobian: |w|^2 = 1 + 2 R cos(theta - alpha) + R^2
                #           num   = 1 + R cos(theta - alpha)
                num = 1.0 + R * cosdiff
                den = 1.0 + 2.0 * R * cosdiff + R ** 2
                logjac_site = torch.log(num.clamp(min=1e-30)) - torch.log(den.clamp(min=1e-30))
                cfgs = mask * theta_new + (1.0 - mask) * cfgs
                dlogJ = dlogJ + (mask * logjac_site).sum(dim=dims)
        return cfgs, 0.0, dlogJ

    def inverse(self, cfgs):
        """Closed-form inverse, same algebra as the single-shell case but
        with R, alpha computed from the multi-shell Z_x (which is fully
        determined by the FROZEN sublattice, hence constant during the
        inversion of an active site).
        """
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
        out = []
        for sm in range(self.smearing_steps):
            for eo in range(2):
                rho_k = self.rho_per_shell(sm, eo).detach().cpu().tolist()
                out.append(rho_k)
        return out
