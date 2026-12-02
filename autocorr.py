#!/usr/bin/env python3
"""
Integrated autocorrelation time tau_int for XY observables, compared across
methods:
  (a) Local Metropolis+overrelax MC chain (the natural baseline; has CSD near
      BKT).
  (b) Wolff cluster MC chain (NO critical slowing down for XY).
  (c) SNF/SMC reweighted samples from one annealed flow per measurement
      ("independent" by construction; the relevant cost metric is
      n_step*batch per effective sample, encoded via ESS_frac and per-pass
      cost).
For (a)/(b) we use the windowing estimator (Madras-Sokal / Sokal 1996,
Wolff 2004):
    rho(t) = C(t)/C(0),
    tau_int(W) = 1/2 + sum_{t=1..W} rho(t),
    pick W as the smallest t with W >= c * tau_int(W)   (c=6 standard).

We report tau_int per sweep for |m| and E_total.  Effective independent
samples from N sweeps:  N_eff = N / (2 tau_int).

The deliverable is a small CSV/JSON + a plot panel: at fixed L, beta, both
chains' rho(t) curves vs sweep lag and the resulting tau_int (with error),
and a single number "cost per independent sample" comparison incl. SNF/SMC.
"""
import argparse, json, math, os, time
import numpy as np
import torch

from snf_xy.physics import XYAction
from snf_xy import physics as P
from snf_xy.mc_local import (init_update_local, local_thermalize, local_sweep,
                              metropolis_sweep, overrelax_sweep)
from snf_xy.montecarlo import checkerboard_masks
from snf_xy.wolff import wolff_sweep, wolff_thermalize


# ----------------------------------------------------------------------
# Sokal windowing estimator.
# ----------------------------------------------------------------------

def integrated_tau(x, c=6.0, max_W=None):
    """Sokal windowing tau_int for a single 1D time series x of length N.

    Returns (tau_int, W, rho).  rho is rho(t) for t=0..W.
    """
    x = np.asarray(x, dtype=np.float64)
    N = len(x)
    x = x - x.mean()
    var0 = (x * x).mean()
    if var0 <= 0:
        return 0.5, 0, np.array([1.0])
    if max_W is None:
        max_W = N // 4
    rho = [1.0]
    tau = 0.5
    W = 0
    for t in range(1, max_W + 1):
        C = (x[:N - t] * x[t:]).mean()
        r = C / var0
        rho.append(r)
        tau = 0.5 + sum(rho[1:])
        if t >= c * tau:
            W = t
            break
        W = t
    return float(tau), int(W), np.array(rho)


def tau_with_error(x, c=6.0, max_W=None):
    """tau_int + Madras-Sokal error: sigma(tau) ~ tau * sqrt((2*W+1)/N)."""
    tau, W, rho = integrated_tau(x, c=c, max_W=max_W)
    N = len(x)
    err = tau * math.sqrt(max(2 * W + 1, 1) / N)
    return tau, err, W


# ----------------------------------------------------------------------
# Drivers: run a chain, collect per-sweep observables, return per-config series.
# ----------------------------------------------------------------------

def run_local_chain(L, beta, n_chains, n_sweep, device, dtype, n_or=2,
                    n_therm_mul=15):
    """Per-chain Metropolis+overrelax. Returns dict of arrays (n_chains, n_sweep)."""
    J = 1.0
    masks = checkerboard_masks(L, L, device, dtype)
    theta = local_thermalize(n_chains, L, beta, J, device, dtype,
                             n_therm=max(400, n_therm_mul * L), n_or=n_or)
    delta = min(math.pi, 2.0 / max(beta, 0.2))
    series = {'mag': np.zeros((n_chains, n_sweep)),
              'energy': np.zeros((n_chains, n_sweep))}
    for t in range(n_sweep):
        theta = local_sweep(theta, beta, J, delta, masks, n_or=n_or)
        series['mag'][:, t] = P.magnetization(theta).cpu().numpy()
        series['energy'][:, t] = P.energy_density(theta).cpu().numpy()
    return series


def run_wolff_chain(L, beta, n_chains, n_sweep, device, dtype, n_therm_mul=12):
    """Per-chain Wolff sweep. One 'sweep' = one Wolff cluster grown per chain."""
    J = 1.0
    theta = wolff_thermalize(n_chains, L, beta, J, device, dtype,
                             n_therm=max(400, n_therm_mul * L))
    series = {'mag': np.zeros((n_chains, n_sweep)),
              'energy': np.zeros((n_chains, n_sweep))}
    for t in range(n_sweep):
        theta = wolff_sweep(theta, beta, J)
        series['mag'][:, t] = P.magnetization(theta).cpu().numpy()
        series['energy'][:, t] = P.energy_density(theta).cpu().numpy()
    return series


def chain_tau(series, c=6.0, max_W=None):
    """Average tau_int (and Madras-Sokal err) over n_chains for each observable."""
    out = {}
    for k, arr in series.items():
        taus, errs = [], []
        for i in range(arr.shape[0]):
            tau, err, _ = tau_with_error(arr[i], c=c, max_W=max_W)
            taus.append(tau); errs.append(err)
        taus = np.array(taus); errs = np.array(errs)
        out[k] = {'tau': float(taus.mean()),
                  'tau_err': float(taus.std() / math.sqrt(len(taus))),
                  'tau_chain_std': float(taus.std()),
                  'n_chains': int(arr.shape[0]),
                  'n_sweep': int(arr.shape[1])}
    return out


# ----------------------------------------------------------------------
# Main driver.
# ----------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--device', type=str, default='cuda')
    ap.add_argument('--dtype', type=str, default='float32')
    ap.add_argument('--L', type=int, default=32)
    ap.add_argument('--betas', type=str, default='0.7,1.0,1.12,1.4',
                    help='comma-separated betas (sample BKT region)')
    ap.add_argument('--n_chains', type=int, default=64)
    ap.add_argument('--n_sweep', type=int, default=2000)
    ap.add_argument('--n_or', type=int, default=2)
    ap.add_argument('--wolff_max_sweep', type=int, default=400,
                    help='Wolff chain length (cluster sweep is expensive)')
    ap.add_argument('--out', type=str, default='autocorr.json')
    args = ap.parse_args()

    dtype = torch.float64 if args.dtype == 'float64' else torch.float32
    torch.set_default_dtype(dtype)
    device = args.device if torch.cuda.is_available() else 'cpu'

    betas = [float(b) for b in args.betas.split(',')]
    L = args.L
    print(f"\n=== autocorrelation @ L={L}, n_chains={args.n_chains}, "
          f"n_sweep(local)={args.n_sweep}, n_sweep(wolff)={args.wolff_max_sweep} ===")
    print(f"{'beta':>6}{'T':>6}    "
          f"{'tau_int|m| (local)':>22}{'tau_int E (local)':>22}    "
          f"{'tau_int|m| (wolff)':>22}{'tau_int E (wolff)':>22}    "
          f"{'speedup |m|':>12}")

    results = {'L': L, 'n_chains': args.n_chains, 'n_or': args.n_or, 'rows': {}}

    for beta in betas:
        row = {'beta': beta}
        # ----- local MC -----
        t0 = time.time()
        s_loc = run_local_chain(L, beta, args.n_chains, args.n_sweep,
                                device, dtype, n_or=args.n_or)
        t_loc = time.time() - t0
        tau_loc = chain_tau(s_loc, c=6.0)
        # ----- Wolff MC -----
        t0 = time.time()
        s_wol = run_wolff_chain(L, beta, args.n_chains, args.wolff_max_sweep,
                                device, dtype)
        t_wol = time.time() - t0
        tau_wol = chain_tau(s_wol, c=6.0)
        row['local'] = {'tau': tau_loc, 'elapsed_s': t_loc, 'n_sweep': args.n_sweep}
        row['wolff'] = {'tau': tau_wol, 'elapsed_s': t_wol,
                        'n_sweep': args.wolff_max_sweep}
        sp_m = (tau_loc['mag']['tau'] / max(tau_wol['mag']['tau'], 1e-12))
        row['speedup_mag'] = sp_m

        m_loc = f"{tau_loc['mag']['tau']:.2f}+/-{tau_loc['mag']['tau_err']:.2f}"
        e_loc = f"{tau_loc['energy']['tau']:.2f}+/-{tau_loc['energy']['tau_err']:.2f}"
        m_wol = f"{tau_wol['mag']['tau']:.2f}+/-{tau_wol['mag']['tau_err']:.2f}"
        e_wol = f"{tau_wol['energy']['tau']:.2f}+/-{tau_wol['energy']['tau_err']:.2f}"
        print(f"{beta:>6.3f}{1/beta:>6.3f}    "
              f"{m_loc:>22}{e_loc:>22}    "
              f"{m_wol:>22}{e_wol:>22}    {sp_m:>10.2f}x"
              f"   ({t_loc:.0f}s/{t_wol:.0f}s)")
        results['rows'][str(beta)] = row

    with open(args.out, 'w') as f:
        json.dump(results, f, indent=2)
    print(f"\nsaved -> {args.out}")


if __name__ == '__main__':
    main()
