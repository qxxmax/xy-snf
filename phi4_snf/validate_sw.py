#!/usr/bin/env python3
"""Quick correctness check: phi^4 observables from SW-cluster vs HMC at
several kappa. They should agree within statistical error."""
import argparse, math, time
import torch

from snf_phi4.physics import (Phi4Action, magnetization, magnetization_abs,
                                phi_squared_mean, energy_density)
from snf_phi4.hmc import hmc_step, hmc_thermalize
from snf_phi4.sw_cluster import cluster_thermalize, cluster_hmc_sweep


def measure(phi):
    return {
        '|m|': float(magnetization_abs(phi).mean()),
        '<phi^2>': float(phi_squared_mean(phi).mean()),
        'm_signed': float(magnetization(phi).mean()),
        'm_signed_abs': float(magnetization(phi).abs().mean()),
    }


def main():
    import json
    ap = argparse.ArgumentParser()
    ap.add_argument('--device', type=str, default='cuda')
    ap.add_argument('--L', type=int, default=16)
    ap.add_argument('--kappas', type=str, default='0.20,0.24,0.27,0.30')
    ap.add_argument('--n_meas', type=int, default=150)
    ap.add_argument('--pool', type=int, default=512)
    ap.add_argument('--out', type=str, default='validate_sw_L16.json')
    args = ap.parse_args()
    dtype = torch.float32; torch.set_default_dtype(dtype)
    device = args.device if torch.cuda.is_available() else 'cpu'

    print(f"\nValidating SW-cluster (Wolff embedded) vs HMC for phi^4, L={args.L}\n")
    print(f"{'kappa':>7s}    {'HMC: |m|/<phi^2>/<|m_signed|>':<40s}"
          f"  {'SW+HMC: |m|/<phi^2>/<|m_signed|>':<40s}  t(s)")
    results = {'L': args.L, 'n_meas': args.n_meas, 'pool': args.pool, 'rows': {}}
    for k in args.kappas.split(','):
        k = float(k)
        # HMC reference
        phi_h, acc = hmc_thermalize(args.pool, args.L, k, device, dtype,
                                    n_therm=300)
        h = {kk: 0.0 for kk in ['|m|', '<phi^2>', 'm_signed', 'm_signed_abs']}
        h2 = {kk: 0.0 for kk in h}
        for _ in range(args.n_meas):
            phi_h, _ = hmc_step(phi_h, k)
            r = measure(phi_h)
            for kk in h: h[kk] += r[kk] / args.n_meas
            for kk in h2: h2[kk] += r[kk] ** 2 / args.n_meas
        h_err = {kk: float(((h2[kk] - h[kk] ** 2) / args.n_meas) ** 0.5)
                  for kk in h}
        # SW + HMC
        t0 = time.time()
        phi_s = cluster_thermalize(args.pool, args.L, k, device, dtype,
                                    n_therm=300)
        s = {kk: 0.0 for kk in h}
        s2 = {kk: 0.0 for kk in h}
        for _ in range(args.n_meas):
            phi_s = cluster_hmc_sweep(phi_s, k)
            r = measure(phi_s)
            for kk in s: s[kk] += r[kk] / args.n_meas
            for kk in s2: s2[kk] += r[kk] ** 2 / args.n_meas
        s_err = {kk: float(((s2[kk] - s[kk] ** 2) / args.n_meas) ** 0.5)
                  for kk in s}
        t_sw = time.time() - t0
        line_h = (f"{h['|m|']:.4f}/{h['<phi^2>']:.4f}/{h['m_signed_abs']:.4f}")
        line_s = (f"{s['|m|']:.4f}/{s['<phi^2>']:.4f}/{s['m_signed_abs']:.4f}")
        print(f"{k:>7.3f}    {line_h:<40s}  {line_s:<40s}  {t_sw:.1f}")
        results['rows'][str(k)] = {
            'kappa': k,
            'hmc': {'value': {kk: float(v) for kk, v in h.items()},
                     'err': h_err},
            'sw_hmc': {'value': {kk: float(v) for kk, v in s.items()},
                        'err': s_err},
        }
    with open(args.out, 'w') as f:
        json.dump(results, f, indent=2)
    print(f"saved -> {args.out}")


if __name__ == '__main__':
    main()
