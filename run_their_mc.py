#!/usr/bin/env python3
"""Run the Flow-Matching-at-Scale paper's own GPU MCMC (arXiv:2508.15318,
github.com/ToelUl/Thermal-Phase-Transition-MC-GPU-Simulation) at the same
(L, T) points we use, for an independent three-way cross-check:
    their MC  vs  our MC  vs  our O2-SNF.

Their convention: T = 1/beta (J=1).  Observables per site.
We run a dense T-ladder so their parallel tempering works, then read off the
observables at T = 1/beta for our beta grid {0.80,1.00,1.12,1.25,1.40}.
"""
import sys, os, json, time
import numpy as np
import torch

# Triton/torch.compile is unavailable on Windows -> neutralise it (eager mode)
_ident = lambda f=None, *a, **k: (f if callable(f) else (lambda g: g))
torch.compile = _ident
try:
    torch._dynamo.disable()
except Exception:
    pass

sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'their_mc'))
from gpu_mc import XYModel

BETAS = [0.80, 1.00, 1.12, 1.25, 1.40]
OBS = ['energy', 'mag', 'chi', 'cv', 'vortex']


def run_L(L, device='cuda', n_chains=30, n_therm=None, ensemble=3000,
           decorrelate=None, T_lo=0.5, T_hi=1.7, dT=0.05, n_therm_override=None):
    T = torch.arange(T_lo, T_hi + 1e-9, dT, device=device)
    tau = L * L
    if n_therm_override is not None:
        n_therm = int(n_therm_override)
    elif n_therm is None:
        # cap the (15*tau) recipe so large L stays tractable; PT aids mixing
        n_therm = int(min(15 * tau, max(3000, 60 * L)))
    if decorrelate is None:
        decorrelate = max(10, min(2 * tau, 40))
    n_sweeps = max(1, ensemble // n_chains) * decorrelate
    print(f'[L={L}] {len(T)} temps, n_chains={n_chains}, n_therm={n_therm}, '
          f'decorr={decorrelate}, n_sweeps={n_sweeps}', flush=True)
    s = XYModel(L=L, T=T, n_chains=n_chains, device=torch.device(device),
                use_amp=True, pt_enabled=True)
    t0 = time.time()
    samples = s(n_sweeps=n_sweeps, n_therm=n_therm, decorrelate=decorrelate,
                pt_interval=2)
    s.spins = samples
    res = {
        'T': T.cpu().numpy(),
        'energy': s.compute_average_energy().cpu().numpy(),
        'mag': s.compute_magnetization().cpu().numpy(),
        'chi': s.compute_susceptibility().cpu().numpy(),
        'cv': s.compute_specific_heat_capacity().cpu().numpy(),
        'vortex': s.compute_vortex_density().cpu().numpy(),
    }
    print(f'  done {time.time()-t0:.0f}s, samples {tuple(samples.shape)}',
          flush=True)
    return res


def pick(res, beta):
    T = res['T']; Ttar = 1.0 / beta
    i = int(np.argmin(np.abs(T - Ttar)))
    return {ob: float(res[ob][i]) for ob in OBS}, float(T[i])


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument('--Ls', type=str, default='16,32,64,128')
    ap.add_argument('--ensemble', type=int, default=3000)
    ap.add_argument('--n_therm', type=int, default=None,
                    help='override thermalization sweeps (fair budget for large L)')
    ap.add_argument('--out', type=str, default='their_mc_results.json')
    args = ap.parse_args()
    Ls = [int(x) for x in args.Ls.split(',')]
    out = {}
    for L in Ls:
        res = run_L(L, ensemble=args.ensemble, n_therm_override=args.n_therm)
        cells = {}
        for b in BETAS:
            vals, Tused = pick(res, b)
            cells[f'{b:.2f}'] = {'beta': b, 'T': Tused, **vals}
        out[str(L)] = cells
        # incremental save
        with open(args.out, 'w') as f:
            json.dump(out, f, indent=2)
        print(f'  saved {args.out} (L={L} done)\n', flush=True)
    print('ALL DONE ->', args.out)


if __name__ == '__main__':
    main()
