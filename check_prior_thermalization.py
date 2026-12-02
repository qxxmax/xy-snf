#!/usr/bin/env python3
"""Check whether the prior pool is fully thermalised at beta0.

Procedure: thermalise the pool with the standard `local_thermalize` recipe
(n_therm = max(400, 15*L)), then continue running local sweeps and track
<E>, <|m|>, <chi> over time.  If thermalised, these traces should already
be at their equilibrium values from sweep 0 with no further drift.

If the trace drifts toward a different value, the standard recipe is not
sufficient at that L; we then estimate the required n_therm.

Also compare to a longer-thermalised reference and report the discrepancy.
"""
import argparse, math, time, json, os
import numpy as np
import torch
from snf_xy.physics import XYAction, magnetization, energy_density, internal_energy_total
from snf_xy.mc_local import (init_update_local, local_thermalize, local_sweep)
from snf_xy.montecarlo import checkerboard_masks


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--device', type=str, default='cuda')
    ap.add_argument('--Ls', type=str, default='16,32,64,128')
    ap.add_argument('--beta', type=float, default=0.85)
    ap.add_argument('--n_chains', type=int, default=64)
    ap.add_argument('--n_track_sweeps', type=int, default=300)
    ap.add_argument('--n_long_therm', type=int, default=4000,
                    help='reference thermalisation length')
    ap.add_argument('--out', type=str, default='check_prior_thermalization.json')
    args = ap.parse_args()

    dtype = torch.float32; torch.set_default_dtype(dtype)
    device = args.device if torch.cuda.is_available() else 'cpu'
    Ls = [int(x) for x in args.Ls.split(',')]
    results = {'beta': args.beta, 'rows': {}}

    print(f"\n=== Prior-thermalisation audit @ beta={args.beta} ===")
    print(f"{'L':>4s}  {'recipe nth':>11s}  {'<E/V>(std)':>17s}  "
          f"{'<E/V>(long)':>17s}  {'drift':>10s}")
    for L in Ls:
        masks = checkerboard_masks(L, L, device, dtype)
        delta = min(math.pi, 2.0 / max(args.beta, 0.2))
        n_therm_std = max(400, 15 * L)
        n_therm_long = max(args.n_long_therm, 30 * L)

        # 1) Standard recipe pool
        t0 = time.time()
        pool_std = local_thermalize(args.n_chains, L, args.beta, 1.0, device,
                                     dtype, n_therm=n_therm_std, n_or=2)
        t_std = time.time() - t0

        # Track observables for n_track_sweeps additional sweeps
        track_E = []; track_m = []
        pool = pool_std.clone()
        for t in range(args.n_track_sweeps):
            pool = local_sweep(pool, args.beta, 1.0, delta, masks, n_or=2)
            track_E.append(float(energy_density(pool).mean().cpu()))
            track_m.append(float(magnetization(pool).mean().cpu()))
        track_E = np.array(track_E); track_m = np.array(track_m)

        # 2) Long-thermalised reference
        t0 = time.time()
        pool_long = local_thermalize(args.n_chains, L, args.beta, 1.0, device,
                                      dtype, n_therm=n_therm_long, n_or=2)
        t_long = time.time() - t0
        E_long = []; m_long = []
        pool = pool_long.clone()
        for t in range(args.n_track_sweeps):
            pool = local_sweep(pool, args.beta, 1.0, delta, masks, n_or=2)
            E_long.append(float(energy_density(pool).mean().cpu()))
            m_long.append(float(magnetization(pool).mean().cpu()))
        E_long = np.array(E_long); m_long = np.array(m_long)

        # Quality metrics
        std_first_E = track_E[:20].mean()
        std_last_E = track_E[-20:].mean()
        long_E = E_long.mean()
        drift_E = abs(std_last_E - std_first_E)
        bias_E = abs(track_E.mean() - long_E)
        # Stat error
        sigma_E = E_long.std()

        line = (f"{L:>4d}  {n_therm_std:>11d}  "
                f"{track_E.mean():>10.5f}+/-{sigma_E:<5.4f}  "
                f"{long_E:>10.5f}+/-{E_long.std():<5.4f}  "
                f"{bias_E/sigma_E:>9.2f}σ")
        print(line, flush=True)
        results['rows'][L] = {
            'n_therm_std': n_therm_std, 'n_therm_long': n_therm_long,
            'std_E_mean': float(track_E.mean()),
            'std_E_first20': float(std_first_E),
            'std_E_last20': float(std_last_E),
            'std_E_drift': float(drift_E),
            'long_E_mean': float(long_E),
            'long_E_std': float(sigma_E),
            'bias_in_sigma': float(bias_E / sigma_E),
            'std_thermalize_time_s': float(t_std),
            'long_thermalize_time_s': float(t_long),
            'track_E_series': track_E.tolist(),
            'long_E_series': E_long.tolist(),
        }
    with open(args.out, 'w') as f:
        json.dump(results, f, indent=2)
    print(f"saved -> {args.out}")


if __name__ == '__main__':
    main()
