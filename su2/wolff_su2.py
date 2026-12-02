"""Batched GPU Wolff single-cluster sampler for the 2D SU(2) PCM = O(4) model,
plus a checkerboard local Metropolis (+ optional over-relaxation) sampler as an
independent cross-check.  Structured after snf_xy/wolff.py (wave-front BFS,
one independent cluster and one independent random reflection per batch
element, per-direction fresh uniforms, amortized sync check).

Bond probability -- derivation, not guess:
  Our normalization (see pcm.py) is S = -(beta/2) sum_{x,mu} ReTr(U_x^dag
  U_{x+mu}) = -beta sum_{x,mu} u_x.u_{x+mu} with each link counted once.
  Pick r uniform on S^3 and decompose u = (u.r) r + u_perp, eps_x := u_x.r.
  Then u_x.u_y = eps_x*eps_y + u_x_perp.u_y_perp, and only the first term
  changes sign under the reflection u -> u - 2(u.r)r (which maps eps -> -eps
  and leaves u_perp fixed).  Writing eps_x = s_x |eps_x| with s_x = +-1, the
  s-dependent part of the action is an inhomogeneous ferromagnetic Ising model
      S_Ising = -sum_<xy> J_xy s_x s_y,   J_xy = beta |eps_x| |eps_y| >= 0,
  so the Fortuin-Kasteleyn/Wolff bond probability is
      p_xy = 1 - exp(-2 J_xy)   if s_x = s_y,   else 0
           = 1 - exp(min(0, -2*beta*(u_x.r)(u_y.r))).
  Hence K = beta = beta_O(4) = 2*beta_SU(2) for this normalization.
  The cluster is grown with the ORIGINAL eps field and reflected once at the
  end (standard single-cluster Wolff => detailed balance at coupling beta).
"""

import torch

from pcm import random_unit4

# Neighbor directions (shift, dim) for a (B, L, L) tensor.
_NEIGHBORS = [(-1, 1), (1, 1), (-1, 2), (1, 2)]

# Iterations executed by the most recent wolff_update (including the padding
# iterations of the last unchecked block); drivers use it to adapt growth_hint.
LAST_ITERS = 0


@torch.no_grad()
def wolff_update(u, beta, max_iter=None, return_mask=False, growth_hint=8,
                 blind_iters=None):
    """One batched single-cluster Wolff update.

    u: (B, L, L, 4) unit 4-vectors -> returns (u_new, sizes) with sizes (B,)
    the cluster size of each batch element (each element has its own random
    reflection r and its own seed site).

    The BFS runs `growth_hint` iterations per host-side emptiness check
    (device syncs are very expensive on a WDDM GPU shared with other jobs);
    extra iterations past frontier exhaustion are no-ops, and all four
    directions are attempted in one vectorized step with independent
    uniforms per direction (each undirected bond is still attempted at most
    once: candidates exclude sites already in the cluster, and frontier
    sites are in the cluster by construction).

    blind_iters: if set, run EXACTLY that many iterations with NO host-side
    sync at all and return (u_new, sizes, leftover, alive[, mask]) where
    leftover is a 0-dim GPU bool tensor that is True iff the frontier was not
    exhausted (the growth was truncated: the caller must discard the update),
    and alive is a 0-dim int32 GPU tensor counting iterations with a
    non-empty frontier (the realized growth depth, used by drivers to adapt
    blind_iters downward).  This lets a driver amortize the sync over a block
    of updates and redo the block from a checkpoint in the rare truncated
    case.
    """
    B, L1, L2 = u.shape[0], u.shape[1], u.shape[2]
    device, dtype = u.device, u.dtype
    if max_iter is None:
        max_iter = L1 * L2

    r = random_unit4(B, device, dtype)
    eps = torch.einsum("bxyc,bc->bxy", u, r)

    in_cluster = torch.zeros(B, L1, L2, dtype=torch.bool, device=device)
    frontier = torch.zeros(B, L1, L2, dtype=torch.bool, device=device)
    seed_r = torch.randint(0, L1, (B,), device=device)
    seed_c = torch.randint(0, L2, (B,), device=device)
    bidx = torch.arange(B, device=device)
    in_cluster[bidx, seed_r, seed_c] = True
    frontier[bidx, seed_r, seed_c] = True

    # p_add depends only on eps, which is frozen during growth: precompute.
    p4 = torch.stack([
        1.0 - torch.exp(torch.clamp(-2.0 * beta * eps
                                    * torch.roll(eps, shift, dims=dim), max=0.0))
        for shift, dim in _NEIGHBORS])                      # (4, B, L1, L2)

    def grow_one(frontier, in_cluster):
        f4 = torch.stack([torch.roll(frontier, shift, dims=dim)
                          for shift, dim in _NEIGHBORS])
        cand = f4 & (~in_cluster).unsqueeze(0)
        acc = cand & (torch.rand(4, B, L1, L2, device=device, dtype=dtype) < p4)
        frontier = acc.any(dim=0)
        return frontier, in_cluster | frontier

    global LAST_ITERS
    leftover = alive = None
    if blind_iters is not None:
        alive = torch.zeros((), dtype=torch.int32, device=device)
        for _ in range(min(int(blind_iters), max_iter)):
            frontier, in_cluster = grow_one(frontier, in_cluster)
            alive = alive + frontier.any()
        leftover = frontier.any()
        LAST_ITERS = int(blind_iters)
    else:
        it = 0
        K = max(4, int(growth_hint))
        while it < max_iter:
            for _ in range(min(K, max_iter - it)):
                frontier, in_cluster = grow_one(frontier, in_cluster)
                it += 1
            if not torch.any(frontier):
                break
            K = min(2 * K, max_iter)
        LAST_ITERS = it

    u_new = torch.where(in_cluster[..., None],
                        u - 2.0 * eps[..., None] * r[:, None, None, :], u)
    sizes = in_cluster.view(B, -1).sum(dim=1)
    out = (u_new, sizes)
    if leftover is not None:
        out = out + (leftover, alive)
    if return_mask:
        out = out + (in_cluster,)
    return out


# --------------------------------------------------------------------------- #
# local Metropolis + over-relaxation (independent cross-check sampler)
# --------------------------------------------------------------------------- #
def checkerboard_masks(L1, L2, device):
    rr, cc = torch.meshgrid(torch.arange(L1, device=device),
                            torch.arange(L2, device=device), indexing="ij")
    parity = (rr + cc) % 2
    return [(parity == 0), (parity == 1)]


def neighbor_sum(u):
    """h_x = sum of the 4 nearest-neighbor 4-vectors -> (B, L, L, 4)."""
    return (torch.roll(u, 1, dims=1) + torch.roll(u, -1, dims=1)
            + torch.roll(u, 1, dims=2) + torch.roll(u, -1, dims=2))


@torch.no_grad()
def metropolis_sweep(u, beta, delta, masks):
    """One checkerboard Metropolis sweep (both sublattices).

    Proposal u' = normalize(u + delta*gauss4) is symmetric (its density
    depends only on u.u').  dS = -beta (u' - u).h with h the neighbor sum;
    same-color sites do not interact, so parallel masked updates are valid.
    Returns (u, acceptance_fraction).
    """
    B, L1, L2 = u.shape[0], u.shape[1], u.shape[2]
    acc_sum = torch.zeros((), device=u.device, dtype=u.dtype)
    for m in masks:
        h = neighbor_sum(u)
        prop = u + delta * torch.randn_like(u)
        prop = prop / prop.norm(dim=-1, keepdim=True)
        dS = -beta * ((prop - u) * h).sum(-1)
        acc = (torch.rand(B, L1, L2, device=u.device, dtype=u.dtype)
               < torch.exp(torch.clamp(-dS, max=0.0))) & m
        u = torch.where(acc[..., None], prop, u)
        acc_sum = acc_sum + acc.sum()
    # returned as a 0-dim tensor: converting to float here would force a
    # device sync per sweep, which is ruinous on a shared WDDM GPU
    return u, acc_sum / (B * L1 * L2)


@torch.no_grad()
def overrelax_sweep(u):
    """Microcanonical over-relaxation: u -> 2 (u.h_hat) h_hat - u.

    Orthogonal involution that preserves u.h exactly (energy-conserving),
    hence a valid measure-preserving move; mixed with Metropolis for
    ergodicity."""
    for m in checkerboard_masks(u.shape[1], u.shape[2], u.device):
        h = neighbor_sum(u)
        h2 = (h * h).sum(-1, keepdim=True)
        hn = h / torch.sqrt(h2.clamp(min=1e-300))
        prop = 2.0 * (u * hn).sum(-1, keepdim=True) * hn - u
        prop = prop / prop.norm(dim=-1, keepdim=True)
        ok = m[None, :, :, None] & (h2 > 1e-24)
        u = torch.where(ok, prop, u)
    return u


@torch.no_grad()
def local_sweep(u, beta, delta, masks, n_or=0):
    u, acc = metropolis_sweep(u, beta, delta, masks)
    for _ in range(n_or):
        u = overrelax_sweep(u)
    return u, acc
