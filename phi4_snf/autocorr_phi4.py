#!/usr/bin/env python3
"""Integrated autocorrelation time tau_int for phi^4 observables, comparing
HMC vs SW-cluster+HMC chains across the symmetric/broken transition."""
import argparse, json, math, time
import numpy as np
import torch

from snf_phi4.physics import magnetization, magnetization_abs, phi_squared_mean
from snf_phi4.hmc import hmc_step, hmc_thermalize
from snf_phi4.sw_cluster import cluster_thermalize, cluster_hmc_sweep


def integrated_tau(x, c=6.0, max_W=None):
    x = np.asarray(x, dtype=np.float64)
    N = len(x); x = x - x.mean()
    var0 = (x * x).mean()
    if var0 <= 0:
        return 0.5, 0
    if max_W is None: max_W = N // 4
    rho = [1.0]
    tau = 0.5; W = 0
    for t in range(1, max_W + 1):
        C = (x[:N - t] * x[t:]).mean()
        r = C / var0
        rho.append(r)
        tau = 0.5 + sum(rho[1:])
        if t >= c * tau:
            W = t; break
        W = t
    return tau, W


def chain_tau(arr):
    out = {}
    taus, errs = [], []
    for i in range(arr.shape[0]):
        tau, W = integrated_tau(arr[i])
        N = arr.shape[1]
        err = tau * math.sqrt(max(2 * W + 1, 1) / N)
        taus.append(tau); errs.append(err)
    return float(np.mean(taus)), float(np.std(taus) / math.sqrt(len(taus)))


def run_chain(L, kappa, n_chains, n_sweep, device, dtype, kind, lam=0.022):
    if kind == 'hmc':
        phi, _ = hmc_thermalize(n_chains, L, kappa, device, dtype, n_therm=200,
                                lam=lam)
    else:
        phi = cluster_thermalize(n_chains, L, kappa, device, dtype, n_therm=200,
                                  lam=lam)
    mag = np.zeros((n_chains, n_sweep))
    p2 = np.zeros((n_chains, n_sweep))
    msigned = np.zeros((n_chains, n_sweep))
    for t in range(n_sweep):
        if kind == 'hmc':
            phi, _ = hmc_step(phi, kappa, lam=lam)
        else:
            phi = cluster_hmc_sweep(phi, kappa, lam=lam)
        mag[:, t] = magnetization_abs(phi).cpu().numpy()
        p2[:, t] = phi_squared_mean(phi).cpu().numpy()
        msigned[:, t] = magnetization(phi).cpu().numpy()
    return {'|m|': mag, '<phi^2>': p2, 'm_signed': msigned}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--device', type=str, default='cuda')
    ap.add_argument('--L', type=int, default=16)
    ap.add_argument('--kappas', type=str, default='0.22,0.26,0.27,0.30')
    ap.add_argument('--n_chains', type=int, default=32)
    ap.add_argument('--n_sweep', type=int, default=1200)
    ap.add_argument('--out', type=str, default='autocorr_phi4.json')
    args = ap.parse_args()
    dtype = torch.float32; torch.set_default_dtype(dtype)
    device = args.device if torch.cuda.is_available() else 'cpu'

    print(f"\n=== phi^4 autocorrelation @ L={args.L}, n_chains={args.n_chains}, "
          f"n_sweep={args.n_sweep} ===")
    print(f"{'kappa':>7s}  {'tau|m|(HMC)':>18s}{'tau|m|(SW+HMC)':>20s}"
          f"{'tau<phi^2>(HMC)':>20s}{'tau<phi^2>(SW)':>18s}"
          f"{'speedup |m|':>14s}{'t_HMC':>9s}{'t_SW':>9s}")
    rows = {}
    for k in args.kappas.split(','):
        k = float(k)
        t0 = time.time()
        s_h = run_chain(args.L, k, args.n_chains, args.n_sweep, device, dtype, 'hmc')
        t_h = time.time() - t0
        t0 = time.time()
        s_s = run_chain(args.L, k, args.n_chains, args.n_sweep, device, dtype,
                         'cluster')
        t_s = time.time() - t0
        tau_h = {obs: chain_tau(s_h[obs]) for obs in s_h}
        tau_s = {obs: chain_tau(s_s[obs]) for obs in s_s}
        sp = tau_h['|m|'][0] / max(tau_s['|m|'][0], 1e-12)
        line_h_m = f"{tau_h['|m|'][0]:.2f}+/-{tau_h['|m|'][1]:.2f}"
        line_s_m = f"{tau_s['|m|'][0]:.2f}+/-{tau_s['|m|'][1]:.2f}"
        line_h_p = f"{tau_h['<phi^2>'][0]:.2f}+/-{tau_h['<phi^2>'][1]:.2f}"
        line_s_p = f"{tau_s['<phi^2>'][0]:.2f}+/-{tau_s['<phi^2>'][1]:.2f}"
        print(f"{k:>7.3f}  {line_h_m:>18s}{line_s_m:>20s}"
              f"{line_h_p:>20s}{line_s_p:>18s}{sp:>12.2f}x"
              f"{t_h:>9.1f}{t_s:>9.1f}")
        rows[str(k)] = {'kappa': k,
                        'hmc': {obs: {'tau': tau_h[obs][0], 'tau_err': tau_h[obs][1]}
                                 for obs in tau_h},
                        'cluster': {obs: {'tau': tau_s[obs][0], 'tau_err': tau_s[obs][1]}
                                     for obs in tau_s},
                        't_hmc_s': t_h, 't_cluster_s': t_s,
                        'speedup_mag': sp}

    with open(args.out, 'w') as f:
        json.dump({'L': args.L, 'n_chains': args.n_chains,
                    'n_sweep': args.n_sweep, 'rows': rows}, f, indent=2)
    print(f"\nsaved -> {args.out}")


if __name__ == '__main__':
    main()
