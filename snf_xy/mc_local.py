"""
Fast vectorized GPU local Monte Carlo for the 2D XY model: checkerboard
Metropolis + overrelaxation. Same scheme as ToelUl/Thermal-Phase-Transition-
MC-GPU-Simulation, but in-repo. Unlike the Wolff BFS (launch-overhead bound on
GPU), every sweep here is a handful of fully-parallel tensor ops -> orders of
magnitude faster per sweep. Overrelaxation drastically cuts autocorrelation so
local MC stays efficient even near the BKT point. Used for fast references and
as a fast SNF prior.
"""
import math
import torch

from .physics import wrap_angle
from .montecarlo import checkerboard_masks, local_field_parts


def metropolis_sweep(theta, beta, J, delta, masks):
    """One checkerboard Metropolis sweep (both sublattices). theta: (B,L,L)."""
    for m in masks:
        alpha, h = local_field_parts(theta, D=2)  # neighbor field h*e^{i alpha}
        prop = wrap_angle(theta + delta * (2 * torch.rand_like(theta) - 1))
        # dE = -beta*J*h*[cos(prop-alpha) - cos(theta-alpha)]
        dE = -beta * J * h * (torch.cos(prop - alpha) - torch.cos(theta - alpha))
        acc = (torch.rand_like(theta) < torch.exp(torch.clamp(-dE, max=0.0))) & (m > 0.5)
        theta = torch.where(acc, prop, theta)
    return theta


def overrelax_sweep(theta, masks):
    for m in masks:
        alpha, _ = local_field_parts(theta, D=2)
        refl = wrap_angle(2.0 * alpha - theta)
        theta = torch.where(m > 0.5, refl, theta)
    return theta


def local_sweep(theta, beta, J, delta, masks, n_or=2):
    theta = metropolis_sweep(theta, beta, J, delta, masks)
    for _ in range(n_or):
        theta = overrelax_sweep(theta, masks)
    return theta


def init_update_local(L1, L2, device, dtype, n_or=1, J=1.0):
    """Return an update(cfgs, beta, device) closure using fast local MC
    (checkerboard Metropolis + overrelaxation), a detailed-balance kernel
    suitable as the stochastic NED layer of the SNF. Much faster than the
    VonMises heatbath."""
    masks = checkerboard_masks(L1, L2, device, dtype)

    def update(cfgs, beta, device=None):
        delta = min(math.pi, 2.0 / max(float(beta), 0.2))
        cfgs = metropolis_sweep(cfgs, beta, J, delta, masks)
        for _ in range(n_or):
            cfgs = overrelax_sweep(cfgs, masks)
        return cfgs

    return update


def local_thermalize(n_samples, L, beta, J, device, dtype, n_therm=400,
                     n_or=2, delta=None, anneal=True, beta_start=0.4):
    """Thermalize a pool with Metropolis+overrelaxation (fast). Returns (B,L,L)."""
    if delta is None:
        delta = min(math.pi, 2.0 / max(beta, 0.2))
    masks = checkerboard_masks(L, L, device, dtype)
    theta = torch.rand(n_samples, L, L, device=device, dtype=dtype) * 2 * math.pi
    if anneal:
        n_ramp = max(1, n_therm // 2)
        for b in torch.linspace(beta_start, beta, n_ramp, device=device, dtype=dtype):
            theta = local_sweep(theta, float(b), J, delta, masks, n_or)
        for _ in range(n_therm - n_ramp):
            theta = local_sweep(theta, beta, J, delta, masks, n_or)
    else:
        for _ in range(n_therm):
            theta = local_sweep(theta, beta, J, delta, masks, n_or)
    return wrap_angle(theta)


@torch.no_grad()
def local_reference(L, beta, J, device, dtype, pool=4096, n_therm=None,
                    n_meas=50, n_skip=2, n_or=2, n_boot=150):
    """Fast direct local-MC measurement of all observables at `beta`."""
    from . import runners
    if n_therm is None:
        n_therm = max(800, 30 * L)  # local MC has CSD: use more sweeps than Wolff
    delta = min(math.pi, 2.0 / max(beta, 0.2))
    masks = checkerboard_masks(L, L, device, dtype)
    theta = local_thermalize(pool, L, beta, J, device, dtype, n_therm=n_therm, n_or=n_or)
    V = L * L
    raw = {k: [] for k in ['energy', 'mag', 'hel', 'vortex', '_M', '_E']}
    for _ in range(n_meas):
        for _ in range(n_skip):
            theta = local_sweep(theta, beta, J, delta, masks, n_or)
        d = runners._observables_from_fields(theta, beta, J)
        for k in raw:
            raw[k].append(d[k])
    raw = {k: torch.cat(v) for k, v in raw.items()}
    N = raw['_M'].numel()
    logw = torch.zeros(N, device=device, dtype=dtype)
    central = runners._combine(raw, logw, beta, V)
    boot = {k: [] for k in central}
    for _ in range(n_boot):
        idx = torch.randint(0, N, (N,), device=device)
        b = runners._combine(raw, logw, beta, V, idx=idx)
        for k in b:
            boot[k].append(b[k])
    errs = {k: float(torch.tensor(boot[k]).std()) for k in boot}
    out = {}
    for k in central:
        out[k] = central[k]
        out[k + '_err'] = errs[k]
    return out
