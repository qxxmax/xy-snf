"""Adaptive annealing schedule for the XY-model SNF (thermodynamic length).

Motivation: at fixed n_step the work variance grows with volume because the
per-step work increment of the NED anneal is
    dW_l = S_{beta_{l+1}}(x) - S_{beta_l}(x) = -dbeta * E_tot(x),
so  var(dW_l) = dbeta^2 * var(E_tot)  at equilibrium at beta_l.
A linear beta grid wastes steps where var(E_tot) is small and under-resolves
the region around the specific-heat peak.  The variance-optimal allocation
(equal thermodynamic length per step, Crooks 2007) chooses
    dbeta_l  proportional to  1 / sigma_E(beta_l),
i.e. a denser grid where the energy fluctuations are largest.

This module measures sigma_E(beta) with a short local-MC scan (no training
required) and returns the equal-length beta grid.  It is a NEW, standalone
utility: existing scripts and their linear schedules are untouched.

Usage (drop-in replacement for torch.linspace in matrix-style scripts):

    from adaptive_schedule import build_adaptive_betas
    betas = build_adaptive_betas(L, b0, bt, n_step, device, dtype)

CLI smoke test (prints the grid and the predicted var reduction):

    python adaptive_schedule.py --L 32 --beta0 1.02 --beta_tar 1.12 --n_step 64
"""
import argparse
import math

import numpy as np
import torch

from snf_xy.mc_local import local_thermalize, local_sweep
from snf_xy.montecarlo import checkerboard_masks
from snf_xy.physics import internal_energy_total


@torch.no_grad()
def measure_sigma_E(L, betas_scan, device, dtype, pool=256, n_meas=20,
                    n_skip=2, n_or=2):
    """std of the TOTAL energy at equilibrium at each scan coupling.

    Thermalizes once at the lowest beta, then anneals upward through the scan
    points (cheap: each point only needs re-equilibration from its neighbour).
    Returns np.array of sigma_E, same length as betas_scan.
    """
    betas_scan = [float(b) for b in betas_scan]
    masks = checkerboard_masks(L, L, device, dtype)
    theta = local_thermalize(pool, L, betas_scan[0], 1.0, device, dtype,
                             n_therm=max(400, 15 * L), n_or=n_or)
    sig = []
    for b in betas_scan:
        delta = min(math.pi, 2.0 / max(b, 0.2))
        for _ in range(max(20, 2 * L)):     # re-equilibrate at this beta
            theta = local_sweep(theta, b, 1.0, delta, masks, n_or)
        es = []
        for _ in range(n_meas):
            for _ in range(n_skip):
                theta = local_sweep(theta, b, 1.0, delta, masks, n_or)
            es.append(internal_energy_total(theta, 1.0).detach().cpu().numpy())
        sig.append(float(np.concatenate(es).std()))
    return np.asarray(sig)


def betas_from_sigma(b0, bt, n_step, betas_scan, sigma_E):
    """Invert the cumulative thermodynamic length to an equal-length grid.

    Lambda(beta) = int_{b0}^{beta} sigma_E db  (trapezoid on the scan grid);
    the returned grid puts the n_step nodes at equal Lambda increments and
    ends exactly at bt (first node > b0, matching the linspace convention of
    matrix_o2.py).
    """
    bs = np.asarray([float(b) for b in betas_scan])
    sg = np.maximum(np.asarray(sigma_E, dtype=np.float64), 1e-12)
    lam = np.concatenate([[0.0], np.cumsum(0.5 * (sg[1:] + sg[:-1]) * np.diff(bs))])
    targets = np.linspace(lam[-1] / n_step, lam[-1], n_step)
    nodes = np.interp(targets, lam, bs)
    nodes[-1] = bt
    return nodes


def build_adaptive_betas(L, b0, bt, n_step, device, dtype, n_scan=9,
                         pool=256, n_meas=20, n_or=2, return_diag=False):
    """Equal-thermodynamic-length annealing grid on [b0, bt] (n_step nodes)."""
    betas_scan = np.linspace(b0, bt, n_scan)
    sigma_E = measure_sigma_E(L, betas_scan, device, dtype, pool=pool,
                              n_meas=n_meas, n_or=n_or)
    nodes = betas_from_sigma(b0, bt, n_step, betas_scan, sigma_E)
    betas = torch.tensor(nodes, device=device, dtype=dtype)
    if return_diag:
        return betas, {'betas_scan': betas_scan.tolist(),
                       'sigma_E': sigma_E.tolist(),
                       'nodes': nodes.tolist()}
    return betas


def predicted_var_ratio(betas_scan, sigma_E, b0, bt, n_step):
    """Predicted var(W) ratio adaptive/linear under the local-increment model
    (sum of per-step dbeta^2 sigma_E^2; ignores kernel relaxation, so this is
    an optimistic bound useful as a quick sanity indicator)."""
    bs = np.asarray(betas_scan, dtype=np.float64)
    sg = np.asarray(sigma_E, dtype=np.float64)

    def var_of(nodes):
        edges = np.concatenate([[b0], nodes])
        mid = 0.5 * (edges[1:] + edges[:-1])
        s = np.interp(mid, bs, sg)
        return float(np.sum(np.diff(edges) ** 2 * s ** 2))

    lin = np.linspace(b0 + (bt - b0) / n_step, bt, n_step)
    ada = betas_from_sigma(b0, bt, n_step, bs, sg)
    return var_of(ada) / var_of(lin)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--L', type=int, default=32)
    ap.add_argument('--beta0', type=float, default=1.02)
    ap.add_argument('--beta_tar', type=float, default=1.12)
    ap.add_argument('--n_step', type=int, default=64)
    ap.add_argument('--n_scan', type=int, default=9)
    ap.add_argument('--device', type=str,
                    default='cuda' if torch.cuda.is_available() else 'cpu')
    args = ap.parse_args()
    dtype = torch.float32

    betas, diag = build_adaptive_betas(args.L, args.beta0, args.beta_tar,
                                       args.n_step, args.device, dtype,
                                       n_scan=args.n_scan, return_diag=True)
    nodes = np.asarray(diag['nodes'])
    lin = np.linspace(args.beta0 + (args.beta_tar - args.beta0) / args.n_step,
                      args.beta_tar, args.n_step)
    print(f'L={args.L}  [{args.beta0}, {args.beta_tar}]  n_step={args.n_step}')
    print('sigma_E(beta) scan:')
    for b, s in zip(diag['betas_scan'], diag['sigma_E']):
        print(f'  beta={b:.4f}  sigma_E={s:.3f}')
    db_a = np.diff(np.concatenate([[args.beta0], nodes]))
    db_l = np.diff(np.concatenate([[args.beta0], lin]))
    print(f'adaptive dbeta: min={db_a.min():.5f} max={db_a.max():.5f} '
          f'(linear: {db_l[0]:.5f} const)')
    r = predicted_var_ratio(diag['betas_scan'], diag['sigma_E'],
                            args.beta0, args.beta_tar, args.n_step)
    print(f'predicted var(W) ratio adaptive/linear (local model): {r:.3f}')
