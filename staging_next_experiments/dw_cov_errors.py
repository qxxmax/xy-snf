#!/usr/bin/env python3
r"""Chain-bootstrap errors and a real slow-mode test for the dW covariance.

PURPOSE
    The dw_covariance.py run produced point estimates only: tau_int, the
    off-diagonal fraction, the participation ratio and the eigenvalue spectrum
    all came without uncertainties, so the monotone tau_int trend across
    volumes could not be quantified.  This adds chain-bootstrap errors.

    It also replaces a diagnostic that turned out to be vacuous.  For the NE
    arm the increments obey the exact identity dW_l = dbeta * E_tot(x_{l-1}),
    so the per-step correlation between dW_l and the vortex density is
    identically the energy-vortex correlation and carries no information about
    which mode is slow (measured: both 0.547 at L=64).  The replacement asks a
    question that identity cannot answer: build the same lag covariance for the
    vortex density and for the energy, take the dominant temporal eigenvector
    of each, and measure its overlap with the dominant eigenvector of the work
    increments.  A slow mode carried by vortices would show a large overlap
    with the vortex eigenvector specifically, beyond what the energy overlap
    already explains.

INPUTS   staging_next_experiments/out_dw_cov/dw_L{L}_{method}.npz
OUTPUTS  staging_next_experiments/out_dw_cov/dw_cov_errors.json
GPU-or-CPU: CPU only; a few minutes, a few hundred MB.

LAUNCH
    C:\Users\mxq\miniconda3\envs\torch_env\python.exe ^
        staging_next_experiments\dw_cov_errors.py
"""
from __future__ import annotations

import argparse
import json
import math
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(HERE, 'out_dw_cov')
SRC_JSON = os.path.join(OUT_DIR, 'dw_covariance.json')
OUT_JSON = os.path.join(OUT_DIR, 'dw_cov_errors.json')


def tau_int(rho):
    s, t = 0.5, 1
    while t < len(rho):
        s += rho[t]
        if t >= 6.0 * s:
            break
        t += 1
    return float(s), int(t)


def lag_profile(C):
    n = C.shape[0]
    lag = np.array([np.mean([C[i, i + t] for i in range(n - t)]) for t in range(n)])
    return lag


def stats_from(X):
    """X is (N, n_step); return the derived scalars and the top eigenvector."""
    C = np.cov(X, rowvar=False, ddof=1)
    d = np.diag(C)
    tot = C.sum()
    lag = lag_profile(C)
    rho = lag / lag[0]
    ti, tw = tau_int(rho)
    ev, evec = np.linalg.eigh(C)
    order = ev.argsort()[::-1]
    ev, evec = ev[order], evec[:, order]
    return {
        'var_total': float(tot),
        'offdiag_frac': float((tot - d.sum()) / tot),
        'tau_int': ti, 'tau_window': tw,
        'lam1': float(ev[0]), 'lam2': float(ev[1]),
        'participation_ratio': float(ev.sum() ** 2 / (ev ** 2).sum()),
        'lam1_frac': float(ev[0] / ev.sum()),
    }, evec[:, 0], ev


def boot_stats(X, n_round, n_pool, n_boot, seed):
    """Resample whole chains; X is (n_round*n_pool, n_step) in round-major order."""
    n_step = X.shape[1]
    X3 = X.reshape(n_round, n_pool, n_step)
    rng = np.random.default_rng(seed)
    keys = ('var_total', 'offdiag_frac', 'tau_int', 'lam1',
            'participation_ratio', 'lam1_frac')
    acc = {k: [] for k in keys}
    for _ in range(n_boot):
        pick = rng.integers(0, n_pool, n_pool)
        s, _, _ = stats_from(X3[:, pick, :].reshape(-1, n_step))
        for k in keys:
            acc[k].append(s[k])
    return {k: float(np.std(v, ddof=1)) for k, v in acc.items()}


def partial_corr(a, b, c):
    """corr(a, b) with the linear effect of c removed from both."""
    a, b, c = map(lambda x: np.asarray(x, float), (a, b, c))
    def resid(y):
        A = np.vstack([np.ones_like(c), c]).T
        beta, *_ = np.linalg.lstsq(A, y, rcond=None)
        return y - A @ beta
    ra, rb = resid(a), resid(b)
    return float(np.corrcoef(ra, rb)[0, 1])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--n_boot', type=int, default=200)
    ap.add_argument('--seed', type=int, default=20260901)
    args = ap.parse_args()

    src = json.loads(open(SRC_JSON, encoding='utf-8').read())
    out = {'meta': {'script': 'dw_cov_errors.py', 'n_boot': args.n_boot,
                    'blocks': 'independent chains (pool rows)',
                    'note': 'replaces the per-step dW-vortex correlation, which '
                            'is identically the energy-vortex correlation for NE'},
           'results': {}}

    for key, rec in src['results'].items():
        npz = os.path.join(OUT_DIR, rec['npz'])
        if not os.path.exists(npz):
            print(f'skip {key}: missing {npz}', flush=True)
            continue
        z = np.load(npz)
        dW, E, Vx = z['dW'], z['E_tot'].astype(np.float64), z['vortex'].astype(np.float64)
        nr, npl = int(rec['n_round']), int(rec['n_chains'])
        print(f'--- {key}  N={dW.shape[0]} n_step={dW.shape[1]} ---', flush=True)

        s_dw, v_dw, ev_dw = stats_from(dW)
        s_e, v_e, _ = stats_from(E)
        s_v, v_vx, _ = stats_from(Vx)
        err = boot_stats(dW, nr, npl, args.n_boot, args.seed)

        # sign-free overlaps of the dominant temporal modes
        ov_e = float(abs(v_dw @ v_e))
        ov_v = float(abs(v_dw @ v_vx))
        # projection of each trajectory on the dominant work mode
        p1 = dW @ v_dw
        Em, Vm = E.mean(1), Vx.mean(1)
        c_p_v = float(np.corrcoef(p1, Vm)[0, 1])
        c_p_e = float(np.corrcoef(p1, Em)[0, 1])
        pc_p_v = partial_corr(p1, Vm, Em)

        # Marchenko-Pastur reference for the bulk edge
        p_over_N = dW.shape[1] / dW.shape[0]
        mp = float(np.diag(np.cov(dW, rowvar=False, ddof=1)).mean()
                   * (1 + math.sqrt(p_over_N)) ** 2)

        out['results'][key] = {
            'L': rec['L'], 'method': rec['method'],
            'N': int(dW.shape[0]), 'n_chains': npl, 'n_round': nr,
            'dW': s_dw, 'dW_err': err,
            'E_tot': s_e, 'vortex': s_v,
            'mp_edge': mp, 'lam1_over_mp': float(s_dw['lam1'] / mp),
            'mode_overlap_with_energy': ov_e,
            'mode_overlap_with_vortex': ov_v,
            'corr_proj_vortex': c_p_v,
            'corr_proj_energy': c_p_e,
            'partial_corr_proj_vortex_given_energy': pc_p_v,
        }
        print('  tau_int   = %.3f +- %.3f   (window %d of %d)'
              % (s_dw['tau_int'], err['tau_int'], s_dw['tau_window'], dW.shape[1]), flush=True)
        print('  offdiag   = %.4f +- %.4f' % (s_dw['offdiag_frac'], err['offdiag_frac']), flush=True)
        print('  lam1/tr   = %.4f +- %.4f   lam1/MP = %.2f'
              % (s_dw['lam1_frac'], err['lam1_frac'], s_dw['lam1'] / mp), flush=True)
        print('  tau_int(E)=%.3f   tau_int(vortex)=%.3f' % (s_e['tau_int'], s_v['tau_int']), flush=True)
        print('  dominant-mode overlap:  with E = %.3f   with vortex = %.3f' % (ov_e, ov_v), flush=True)
        print('  corr(proj, vortex) = %+.3f   given E: %+.3f   [corr(proj,E) = %+.3f]'
              % (c_p_v, pc_p_v, c_p_e), flush=True)

    with open(OUT_JSON, 'w', encoding='utf-8') as fh:
        json.dump(out, fh, indent=1)
    print('\nwrote', OUT_JSON, flush=True)


if __name__ == '__main__':
    main()
