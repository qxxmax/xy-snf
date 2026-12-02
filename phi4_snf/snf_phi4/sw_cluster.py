"""
Brower-Tamayo / Swendsen-Wang embedded cluster algorithm for phi^4 (2D).

For the action
    S = sum_x [ (1-2*lam)*phi_x^2 + lam*phi_x^4
                - 2*kappa * phi_x * sum_{mu>0} phi_{x+mu} ],
the field decomposes as  phi_x = sigma_x * |phi_x|, with sigma_x in {-1,+1}.
For *fixed* |phi|, the conditional distribution of {sigma_x} is an Ising
model with bond weights
    K_xy = 2 kappa |phi_x| |phi_y|.
A standard Swendsen-Wang (or Wolff) cluster update on these embedded Ising
spins satisfies detailed balance for the original phi^4 distribution, and
critically -- unlike single-spin updates -- has *no critical slowing
down* near the symmetric/broken transition.  We pair each SW (or Wolff)
cluster sweep with one HMC sweep to also update |phi_x| (HMC mixes well at
fixed sign because the conditional is unimodal in |phi|).

This is the natural phi^4 analogue of the XY Wolff cluster algorithm we
already use.  Implementing it lets the phi^4 ablation be apples-to-apples
with XY: (HMC vs SW-cluster) prior x (SNF on/off) x (AIS / SMC).

Implementation: vectorized GPU Wolff single-cluster (BFS wavefront across
the batch dimension), matching the style of snf_xy/wolff.py.
"""
import math
import torch

from .physics import Phi4Action, _sym_neighbor_sum
from .hmc import hmc_step


def wolff_sw_cluster_sweep(phi, kappa):
    """One single-cluster Wolff sweep on the embedded Ising sigma = sign(phi),
    with bond weights K_xy = 2 kappa |phi_x| |phi_y|.  Flips the cluster
    (i.e. phi -> -phi inside the cluster).  Vectorized across batch.

    phi: (B, L, L) tensor.
    """
    B, L, _ = phi.shape
    device = phi.device
    dtype = phi.dtype
    absphi = phi.abs()
    sigma = torch.sign(phi)
    # avoid zero signs (set to +1, irrelevant for flips)
    sigma = torch.where(sigma == 0, torch.ones_like(sigma), sigma)

    # Random seed site per chain
    seed_r = torch.randint(0, L, (B,), device=device)
    seed_c = torch.randint(0, L, (B,), device=device)
    in_cluster = torch.zeros(B, L, L, dtype=torch.bool, device=device)
    frontier = torch.zeros(B, L, L, dtype=torch.bool, device=device)
    bidx = torch.arange(B, device=device)
    in_cluster[bidx, seed_r, seed_c] = True
    frontier[bidx, seed_r, seed_c] = True

    # Direction offsets: (+/-1, 0) and (0, +/-1)
    DIRS = [(1, 0), (-1, 0), (0, 1), (0, -1)]

    max_iter = L * L  # at most all sites
    for _ in range(max_iter):
        if not frontier.any():
            break
        new_frontier = torch.zeros_like(frontier)
        sigma_front = sigma  # current sign tensor
        for dr, dc in DIRS:
            # neighbour mask, gating: (a) neighbour not yet in cluster,
            # (b) same sign as the *current* sigma in frontier, (c) accept
            # with prob 1 - exp(-2 K_xy).
            nbr_in_cluster = torch.roll(in_cluster, shifts=(dr, dc), dims=(1, 2))
            # for each site x in frontier, look at neighbour y = x - (dr, dc):
            # equivalently y = x + (-dr, -dc); we roll frontier by (dr, dc)
            # so that at site y, "frontier_at_y_neighbour" tells us whether
            # the partner x = y + (dr, dc) is in the frontier.
            frontier_partner = torch.roll(frontier, shifts=(-dr, -dc), dims=(1, 2))
            # bond weight at the y site, with partner x
            absphi_partner = torch.roll(absphi, shifts=(-dr, -dc), dims=(1, 2))
            sigma_partner = torch.roll(sigma_front, shifts=(-dr, -dc), dims=(1, 2))
            same_sign = (sigma_front * sigma_partner > 0)
            K = 2.0 * kappa * absphi * absphi_partner
            # accept with prob 1 - exp(-2K) if same-sign and within frontier-partner
            p_acc = 1.0 - torch.exp(-2.0 * K.clamp(min=0.0))
            u = torch.rand_like(p_acc)
            add = frontier_partner & same_sign & (~in_cluster) & (u < p_acc)
            new_frontier = new_frontier | add
        in_cluster = in_cluster | new_frontier
        frontier = new_frontier

    # Flip phi inside cluster: phi -> -phi (same as sigma -> -sigma at fixed |phi|)
    flip = torch.where(in_cluster, -torch.ones_like(phi), torch.ones_like(phi))
    return phi * flip


def cluster_hmc_sweep(phi, kappa, n_leap=10, dt=0.1, lam=0.022, n_cluster=1):
    """One mixed cluster + HMC sweep: alternating cluster flip (on sign) and
    HMC update (on |phi|).  Both preserve the phi^4 distribution.
    """
    for _ in range(n_cluster):
        phi = wolff_sw_cluster_sweep(phi, kappa)
    phi, _ = hmc_step(phi, kappa, n_leap=n_leap, dt=dt, lam=lam)
    return phi


def cluster_thermalize(n_samples, L, kappa, device, dtype, n_therm=200,
                       n_leap=10, dt=0.1, lam=0.022, n_cluster=1, scale=1.0):
    """Thermalize with alternating cluster + HMC. Init from scale*N(0,1)."""
    phi = scale * torch.randn(n_samples, L, L, device=device, dtype=dtype)
    # HMC-only warm-up so |phi| settles
    for _ in range(20):
        phi, _ = hmc_step(phi, kappa, n_leap=n_leap, dt=dt, lam=lam)
    for _ in range(n_therm):
        phi = cluster_hmc_sweep(phi, kappa, n_leap=n_leap, dt=dt, lam=lam,
                                 n_cluster=n_cluster)
    return phi


def init_cluster_kernel(n_leap=10, dt=0.1, lam=0.022, n_cluster=1):
    """Update closure: 1 cluster sweep + 1 HMC sweep.  Use as the stochastic
    NED kernel inside the phi^4 SNF (it satisfies detailed balance and is
    much better mixed than HMC alone in the broken phase)."""
    def update(phi, kappa, device=None):
        return cluster_hmc_sweep(phi, float(kappa), n_leap=n_leap, dt=dt,
                                  lam=lam, n_cluster=n_cluster)
    return update
