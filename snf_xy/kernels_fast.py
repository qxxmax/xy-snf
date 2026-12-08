"""Memory- and time-optimized drop-in replacements for the XY Monte-Carlo kernels.

Every routine here is written to produce **bitwise-identical** output to its
counterpart in ``wolff.py`` / ``mc_local.py`` / ``montecarlo.py`` for the same
seed.  That is a stronger requirement than statistical equivalence and it is
what makes these safe to switch to mid-project: a reference ensemble generated
with the fast kernels can be compared against one generated with the originals
without any caveat about the sampler having changed.

Two rules keep the bitwise property:

  * floating-point arithmetic is not reassociated.  ``(c*s)*t`` is kept as
    ``(c*s)*t`` and never rewritten as ``c*(s*t)``, because the two differ in
    the last bit.  Only genuinely exact rewrites are used: ``0 + x -> x``,
    ``1 - x -> (-x) + 1``, ``x**2 -> x*x``.
  * the random-number stream is untouched.  Draws happen in the same order,
    with the same shapes, and the same number of them, even where a smaller
    draw would have sufficed.  Buffers are reused via ``out=``, which changes
    where the numbers are written but not which numbers are produced.

The savings come from three places, none of which is arithmetic:

  1. **Hoisting loop-invariant work.**  The Wolff bond probabilities depend only
     on the spin configuration and the reflection axis, both of which are fixed
     for the whole cluster growth, yet the original recomputes all four of them
     -- four rolls, four exponentials, a dozen elementwise passes -- on every
     breadth-first iteration.  Cluster growth takes O(L) iterations, so this is
     the dominant cost of a Wolff sweep at large L.
  2. **Not materializing intermediates.**  ``local_field_parts`` allocates about
     twenty full lattice-shaped temporaries per call and is called six times per
     local sweep at ``n_or=2``.  Accumulating in place cuts that to about six.
  3. **Keeping masks as booleans.**  The checkerboard masks are stored as floats
     and re-thresholded with ``m > 0.5`` on every use, which allocates a boolean
     lattice each time and costs a full comparison pass.

Peak memory falls even where an optimization stores *more* persistent state,
because the transients it removes were larger than the state it adds.
"""

import math

import torch

from .physics import wrap_angle

_NEIGHBORS = [(-1, 1), (1, 1), (-1, 2), (1, 2)]


# --------------------------------------------------------------------------- #
# shared helpers
# --------------------------------------------------------------------------- #
def checkerboard_masks_bool(L1, L2, device):
    """The two checkerboard sublattices as boolean masks.

    ``montecarlo.checkerboard_masks`` returns them as floats, so every use site
    writes ``m > 0.5`` and allocates a boolean lattice.  Selecting ``m > 0.5``
    on a 0/1 float mask is exactly ``parity == k``, so this is a pure
    representation change.
    """
    rr, cc = torch.meshgrid(torch.arange(L1, device=device),
                            torch.arange(L2, device=device), indexing="ij")
    parity = (rr + cc) % 2
    return [parity == 0, parity == 1]


def local_field_parts_fast(cfgs, D=2):
    """``(alpha, h)`` with ``z_x = sum_nbr e^{i theta_y} = h_x e^{i alpha_x}``.

    Identical values to ``montecarlo.local_field_parts``.  The accumulation
    order over neighbours is preserved, and dropping the ``zeros_like`` seed is
    exact because ``0 + x == x`` in IEEE arithmetic for every finite ``x``.
    ``h`` is built destructively from the accumulators after ``alpha`` has been
    read off them, which removes four temporaries.
    """
    cos_acc = sin_acc = None
    for mu in range(1, D + 1):
        for shift in (-1, 1):
            nb = torch.roll(cfgs, shift, dims=mu)
            if cos_acc is None:
                cos_acc = torch.cos(nb)
                sin_acc = torch.sin(nb)
            else:
                cos_acc.add_(torch.cos(nb))
                sin_acc.add_(torch.sin(nb))
    alpha = torch.atan2(sin_acc, cos_acc)
    # h = sqrt(cos^2 + sin^2); the accumulators are dead after atan2
    h = cos_acc.mul_(cos_acc).add_(sin_acc.mul_(sin_acc)).sqrt_()
    return alpha, h


# --------------------------------------------------------------------------- #
# local Metropolis + overrelaxation
# --------------------------------------------------------------------------- #
def metropolis_sweep_fast(theta, beta, J, delta, bmasks, _bufs=None):
    """One checkerboard Metropolis sweep over both sublattices.

    The two ``rand_like`` draws per sublattice are kept in their original order
    and at full lattice shape, so the random stream matches the original
    exactly even though only half the sites can accept.
    """
    for m in bmasks:
        alpha, h = local_field_parts_fast(theta, D=2)

        # prop = wrap(theta + delta*(2*u - 1))
        prop = torch.rand_like(theta)
        prop.mul_(2.0).sub_(1.0).mul_(delta).add_(theta)
        prop = wrap_angle(prop)

        # dE = -beta*J*h*(cos(prop-alpha) - cos(theta-alpha))
        # The original groups this as ((-beta*J) * h) * diff, so the scalar is
        # folded into h first; tensor-tensor products commute exactly, so
        # diff * (c*h) reproduces it bit for bit, whereas (diff*h) * c does not.
        dE = prop.sub(alpha).cos_()
        tmp = theta.sub(alpha).cos_()
        dE.sub_(tmp)
        del tmp, alpha
        h.mul_((-beta) * J)
        dE.mul_(h)
        del h

        # acc = (u < exp(clamp(-dE, max=0))) & sublattice
        u = torch.rand_like(theta)
        dE.neg_().clamp_(max=0.0).exp_()
        acc = u.lt(dE)
        del u, dE
        acc.logical_and_(m)

        theta = torch.where(acc, prop, theta)
    return theta


def overrelax_sweep_fast(theta, bmasks):
    for m in bmasks:
        alpha, _h = local_field_parts_fast(theta, D=2)
        del _h
        refl = wrap_angle(alpha.mul_(2.0).sub_(theta))
        theta = torch.where(m, refl, theta)
    return theta


def local_sweep_fast(theta, beta, J, delta, bmasks, n_or=2):
    theta = metropolis_sweep_fast(theta, beta, J, delta, bmasks)
    for _ in range(n_or):
        theta = overrelax_sweep_fast(theta, bmasks)
    return theta


# --------------------------------------------------------------------------- #
# single-cluster Wolff
# --------------------------------------------------------------------------- #
def wolff_sweep_fast(theta, beta, J=1.0, max_iter=None, low_mem=False):
    """One batched single-cluster Wolff update.

    The bond probabilities are constant throughout the cluster growth, so all
    four directions are built once up front instead of being rebuilt on every
    breadth-first iteration.  With ``low_mem`` only the two forward directions
    are stored and the backward ones are obtained by rolling them, which halves
    the stored probabilities at the cost of one roll per direction per
    iteration; that variant is mathematically but not bitwise equivalent,
    because ``p`` for a bond then comes out of a different multiplication
    order, so it is off by design and left to the caller.

    ``in_cluster`` and ``newly`` are replaced by a single ``avail`` mask that is
    cleared as sites are taken.  The original recomputed ``~in_cluster`` and
    ``~newly`` for each of the four directions on every iteration.
    """
    B, L1, L2 = theta.shape
    device, dtype = theta.device, theta.dtype
    coupling = beta * J
    if max_iter is None:
        max_iter = L1 * L2

    th_r = 2 * math.pi * torch.rand(B, 1, 1, device=device, dtype=dtype)
    s = torch.sin(theta - th_r)

    # p_add[d] = 1 - exp(clamp(-2*coupling*s*roll(s,d), max=0)), hoisted.
    # ``cs`` reproduces the original's ((-2*coupling) * s) sub-expression so the
    # subsequent product has the same operand order and hence the same rounding.
    cs = s.mul(-2.0 * coupling)
    if low_mem:
        p_fwd = []
        for dim in (1, 2):
            t = cs * torch.roll(s, -1, dims=dim)
            p_fwd.append(t.clamp_(max=0.0).exp_().neg_().add_(1.0))
        p_add = {(-1, 1): p_fwd[0], (-1, 2): p_fwd[1]}
    else:
        p_add = {}
        for shift, dim in _NEIGHBORS:
            t = cs * torch.roll(s, shift, dims=dim)
            p_add[(shift, dim)] = t.clamp_(max=0.0).exp_().neg_().add_(1.0)
    del cs, s

    in_cluster = torch.zeros(B, L1, L2, dtype=torch.bool, device=device)
    avail = torch.ones(B, L1, L2, dtype=torch.bool, device=device)
    frontier = torch.zeros(B, L1, L2, dtype=torch.bool, device=device)

    seed_r = torch.randint(0, L1, (B,), device=device)
    seed_c = torch.randint(0, L2, (B,), device=device)
    bidx = torch.arange(B, device=device)
    in_cluster[bidx, seed_r, seed_c] = True
    avail[bidx, seed_r, seed_c] = False
    frontier[bidx, seed_r, seed_c] = True

    u = torch.empty(B, L1, L2, device=device, dtype=dtype)
    newly = torch.zeros(B, L1, L2, dtype=torch.bool, device=device)

    check_every = 8
    for it in range(max_iter):
        if (it % check_every == 0) and (not torch.any(frontier)):
            break
        newly.zero_()
        for shift, dim in _NEIGHBORS:
            cand = torch.roll(frontier, shift, dims=dim)
            cand.logical_and_(avail)
            if low_mem and shift == 1:
                p = torch.roll(p_add[(-1, dim)], 1, dims=dim)
            else:
                p = p_add[(shift, dim)]
            torch.rand(B, L1, L2, out=u)
            accept = u.lt(p)
            accept.logical_and_(cand)
            newly.logical_or_(accept)
            avail.logical_and_(accept.logical_not_())
        in_cluster.logical_or_(newly)
        frontier, newly = newly, frontier

    # th_r is (B,1,1) and broadcasts, so this product cannot be done in place
    theta_flipped = wrap_angle(th_r.mul(2.0) - theta)
    return torch.where(in_cluster, theta_flipped, theta)
