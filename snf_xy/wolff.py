"""
Batched GPU Wolff single-cluster sampler for the 2D XY model.

Vectorized over the batch dimension via wave-front BFS: each configuration in
the batch grows its own single cluster in parallel. Used as the equilibrium
prior q0 of the SNF (Wolff has no critical slowing down for XY).

Bond / flip convention matches lattlib/xy_cluster.py:
  p_add = 1 - exp(min(0, -2*beta*J*sin(th_x-th_r)*sin(th_y-th_r)))
  flip:  th -> 2*th_r - th    (reflection about the axis at angle th_r)
Cluster growth uses ORIGINAL angles; the cluster is reflected once at the end
(standard single-cluster Wolff -> detailed balance -> exact at coupling beta*J).
"""

import math
import torch

from .physics import wrap_angle

# Neighbor directions (shift, dim) for an (bs, L, L) tensor.
_NEIGHBORS = [(-1, 1), (1, 1), (-1, 2), (1, 2)]


def wolff_sweep(theta, beta, J=1.0, max_iter=None):
    """One batched single-cluster Wolff update. theta: (B, L, L) -> (B, L, L)."""
    B, L1, L2 = theta.shape
    device, dtype = theta.device, theta.dtype
    coupling = beta * J
    if max_iter is None:
        max_iter = L1 * L2

    th_r = 2 * math.pi * torch.rand(B, 1, 1, device=device, dtype=dtype)
    s = torch.sin(theta - th_r)

    in_cluster = torch.zeros(B, L1, L2, dtype=torch.bool, device=device)
    frontier = torch.zeros(B, L1, L2, dtype=torch.bool, device=device)

    seed_r = torch.randint(0, L1, (B,), device=device)
    seed_c = torch.randint(0, L2, (B,), device=device)
    bidx = torch.arange(B, device=device)
    in_cluster[bidx, seed_r, seed_c] = True
    frontier[bidx, seed_r, seed_c] = True

    # Check the (sync-causing) termination condition only every `check_every`
    # iterations to amortize the GPU->CPU sync over the wave-front BFS.
    check_every = 8
    for it in range(max_iter):
        if (it % check_every == 0) and (not torch.any(frontier)):
            break
        newly = torch.zeros_like(frontier)
        for shift, dim in _NEIGHBORS:
            nbor_in_frontier = torch.roll(frontier, shift, dims=dim)
            s_nbor = torch.roll(s, shift, dims=dim)
            p_add = 1.0 - torch.exp(torch.clamp(-2.0 * coupling * s * s_nbor, max=0.0))
            cand = nbor_in_frontier & (~in_cluster) & (~newly)
            accept = cand & (torch.rand(B, L1, L2, device=device, dtype=dtype) < p_add)
            newly = newly | accept
        newly = newly & (~in_cluster)
        in_cluster = in_cluster | newly
        frontier = newly

    theta_flipped = wrap_angle(2 * th_r - theta)
    return torch.where(in_cluster, theta_flipped, theta)


def wolff_thermalize(n_samples, L, beta, J, device, dtype, n_therm=200,
                     anneal=True, anneal_frac=0.5, beta_start=0.4):
    """Thermalize a pool of configs with Wolff updates.

    A direct cold quench from a random (T=inf) start equilibrates slowly toward
    an ordered target (order must nucleate), so we anneal beta from `beta_start`
    up to `beta` over the first `anneal_frac` of the sweeps, then sample at the
    target beta. This reaches equilibrium in far fewer sweeps and avoids the
    under-thermalization that otherwise corrupts fluctuation observables (Cv,chi).
    """
    theta = torch.rand(n_samples, L, L, device=device, dtype=dtype) * 2 * math.pi
    if anneal and n_therm > 1:
        n_ramp = max(1, int(anneal_frac * n_therm))
        ramp = torch.linspace(beta_start, beta, n_ramp, device=device, dtype=dtype)
        for b in ramp:
            theta = wolff_sweep(theta, float(b), J)
        for _ in range(n_therm - n_ramp):
            theta = wolff_sweep(theta, beta, J)
    else:
        for _ in range(n_therm):
            theta = wolff_sweep(theta, beta, J)
    return wrap_angle(theta)
