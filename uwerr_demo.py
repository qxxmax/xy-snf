#!/usr/bin/env python3
"""
Demonstrate the Wolff Gamma-method (UWerr) error analyzer on real XY chains,
and use it to give honest, autocorrelation-aware error bars for the
physical observables we care about: <|m|>, chi = beta V Var(|m|),
Cv = beta^2 Var(E_tot)/V, vortex density, Binder.

The error of an autocorrelated chain of length N is

    sigma_F = sqrt(2 tau_int * Var(F) / N) = sqrt(Var(F) / N_eff),

with N_eff = N / (2 tau_int).  This is what we plot in the right panel
("effective sample sizes per observable") -- it's the *honest* count of
how many independent samples our chains carry.

Inputs: a long Wolff or local-MC chain at fixed beta (we produce it inline,
batch of 1 to keep tau_int well-defined per chain).
"""
import argparse, math, time, json
import numpy as np
import torch

from snf_xy.physics import (XYAction, magnetization, vortex_density,
                              internal_energy_total, energy_density)
from snf_xy.mc_local import (init_update_local, local_thermalize, local_sweep,
                              metropolis_sweep, overrelax_sweep)
from snf_xy.montecarlo import checkerboard_masks
from snf_xy.wolff import wolff_sweep, wolff_thermalize
from snf_xy.uwerr import uwerr, chi_uwerr, cv_uwerr, binder_uwerr, mean_uwerr


@torch.no_grad()
def collect_chain(L, beta, n_chains, n_sweep, device, dtype, kind='local',
                   n_or=2):
    if kind == 'wolff':
        theta = wolff_thermalize(n_chains, L, beta, 1.0, device, dtype,
                                  n_therm=max(400, 12 * L))
    else:
        theta = local_thermalize(n_chains, L, beta, 1.0, device, dtype,
                                  n_therm=max(400, 15 * L), n_or=n_or)
    masks = checkerboard_masks(L, L, device, dtype)
    delta = min(math.pi, 2.0 / max(beta, 0.2))
    out = {'mag_abs': np.zeros((n_chains, n_sweep)),
            'energy_total': np.zeros((n_chains, n_sweep)),
            'energy_density': np.zeros((n_chains, n_sweep)),
            'vortex': np.zeros((n_chains, n_sweep)),
            'm_signed_x': np.zeros((n_chains, n_sweep)),
            'm_signed_y': np.zeros((n_chains, n_sweep))}
    V = L * L
    for t in range(n_sweep):
        if kind == 'wolff':
            theta = wolff_sweep(theta, beta, 1.0)
        else:
            theta = local_sweep(theta, beta, 1.0, delta, masks, n_or=n_or)
        m = magnetization(theta).cpu().numpy()
        out['mag_abs'][:, t] = m
        mx = torch.cos(theta).mean(dim=(1, 2)).cpu().numpy()
        my = torch.sin(theta).mean(dim=(1, 2)).cpu().numpy()
        out['m_signed_x'][:, t] = mx
        out['m_signed_y'][:, t] = my
        out['energy_total'][:, t] = internal_energy_total(theta).cpu().numpy()
        out['energy_density'][:, t] = energy_density(theta).cpu().numpy()
        out['vortex'][:, t] = vortex_density(theta).cpu().numpy()
    return out


def analyze(series, beta, V, replica=None, S=1.5):
    """Run UWerr on each derived observable, with replica = chain lengths."""
    res = {}
    # primary means
    for name in ['mag_abs', 'energy_density', 'vortex']:
        flat = series[name].reshape(-1)
        rep = [series[name].shape[1]] * series[name].shape[0] if replica is None else replica
        res[name] = mean_uwerr(flat, S=S, replica=rep)
    # chi and cv
    M = series['mag_abs'].reshape(-1)
    Et = series['energy_total'].reshape(-1)
    rep = [series['mag_abs'].shape[1]] * series['mag_abs'].shape[0]
    res['chi'] = chi_uwerr(M, beta, V, S=S, replica=rep)
    res['cv']  = cv_uwerr(Et, beta, V, S=S, replica=rep)
    # Binder cumulant
    Mx = series['m_signed_x'].reshape(-1)
    My = series['m_signed_y'].reshape(-1)
    # use |m| = sqrt(Mx^2 + My^2) so Binder is rotationally invariant
    Mvec = np.sqrt(Mx ** 2 + My ** 2)
    res['binder'] = binder_uwerr(Mvec, S=S, replica=rep)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--device', type=str, default='cuda')
    ap.add_argument('--dtype', type=str, default='float32')
    ap.add_argument('--L', type=int, default=32)
    ap.add_argument('--betas', type=str, default='0.7,1.0,1.12,1.4')
    ap.add_argument('--n_chains', type=int, default=8)
    ap.add_argument('--n_sweep', type=int, default=4000)
    ap.add_argument('--n_or', type=int, default=2)
    ap.add_argument('--kind', type=str, default='local',
                    choices=['local', 'wolff'])
    ap.add_argument('--S', type=float, default=1.5)
    ap.add_argument('--out', type=str, default='uwerr_demo_L32.json')
    args = ap.parse_args()

    dtype = torch.float64 if args.dtype == 'float64' else torch.float32
    torch.set_default_dtype(dtype)
    device = args.device if torch.cuda.is_available() else 'cpu'
    L = args.L; V = L * L

    out = {'L': L, 'kind': args.kind, 'n_chains': args.n_chains,
           'n_sweep': args.n_sweep, 'S': args.S, 'rows': {}}
    print(f"\n=== UWerr demo @ L={L}, kind={args.kind}, "
          f"n_chains={args.n_chains} x n_sweep={args.n_sweep}, S={args.S} ===\n")
    print(f"{'beta':>6}  {'obs':<14s} {'value':>14s} {'dvalue':>10s}  {'tau_int':>9s} "
          f"{'dtau':>7s}  {'W':>4s}  {'N_eff':>9s}  {'Q':>6s}")
    for b in args.betas.split(','):
        b = float(b)
        t0 = time.time()
        series = collect_chain(L, b, args.n_chains, args.n_sweep, device, dtype,
                                kind=args.kind, n_or=args.n_or)
        res = analyze(series, b, V, S=args.S)
        out['rows'][str(b)] = {k: {kk: (vv.tolist() if hasattr(vv, 'tolist') else vv)
                                    for kk, vv in v.items() if kk not in
                                    ('rho', 'gamma', 'replica_F')}
                                for k, v in res.items()}
        # also store rho for the most interesting obs
        out['rows'][str(b)]['rho_|m|'] = res['mag_abs']['rho'].tolist()
        for k, r in res.items():
            print(f"{b:>6.3f}  {k:<14s}{r['value']:>14.6f}+/-{r['dvalue']:<8.4f}"
                  f" {r['tau_int']:>9.3f}+/-{r['dtau_int']:<5.2f}"
                  f"  {r['W']:>4d}  {r['N_eff']:>9.0f}  {r['Q']:>6.2f}")
        print(f"   (chain length {time.time()-t0:.0f}s)")
        print()
    with open(args.out, 'w') as f:
        json.dump(out, f, indent=2)
    print(f"saved -> {args.out}")


if __name__ == '__main__':
    main()
