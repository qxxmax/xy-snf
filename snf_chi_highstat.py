#!/usr/bin/env python3
"""High-statistics reweighted SNF susceptibility at beta=1.12 (CPU-only).

Same stored SNF ensembles, same per-L source selection and same reweighting as
eta_channels.py / eta_refit_v2.py:

    logw = -W,   w = exp(logw - max(logw))
    <X>  = sum_i w_i X_i / sum_i w_i                (self-normalized)
    |m|_i = |(<cos theta>_sites, <sin theta>_sites)|_i
    chi  = beta * V * ( <|m|^2> - <|m|>^2 )         (eval_physics._combine_obs
                                                     / ref_chain_aware
                                                     .obs_from_means)

Errors: bootstrap over configurations of the full self-normalized weighted
estimator (multinomial resampling of configuration multiplicities, which is the
resampling of indices with replacement).

The per-configuration |m| stored in the npz files ('M', float64) is used for the
quoted numbers; it is independently recomputed by streaming 'theta_f16' in
chunks so the convention is verified rather than assumed.  Nothing but
per-configuration scalars is ever held in memory.

Output: reports/snf_chi_highstat_b112.json
"""
import glob
import json
import math
import os

import numpy as np

BETA = 1.12
V2_DIR = 'configs_eta_v2'
V1_DIR = 'configs_eta'
LS = [16, 32, 48, 64, 96, 128]
NBOOT = 1000
SEED = 20260812
OUT = os.path.join('reports', 'snf_chi_highstat_b112.json')

# new independent MC reference (annealed local Metropolis + overrelaxation,
# chain-level jackknife errors)
REF_CHI = {16: (0.815903, 2.8e-03), 32: (2.541860, 8.5e-03),
           48: (5.044455, 1.7e-02), 64: (8.230833, 6.8e-02),
           96: (16.346834, 8.9e-02), 128: (26.939923, 1.4e-01)}
REF_R = {16: 0.07420, 32: 0.07102, 48: 0.06995,
         64: 0.06932, 96: 0.06830, 128: 0.06803}


def file_list(L):
    """Identical per-L ensemble choice as eta_channels.file_list."""
    v2 = sorted(glob.glob(os.path.join(V2_DIR, f'L{L}_snf_b{BETA:.2f}_c*.npz')))
    if v2:
        return v2, 'v2'
    p = os.path.join(V1_DIR, f'L{L}_snf_b{BETA:.2f}.npz')
    if not os.path.exists(p):
        raise FileNotFoundError(f'no ensemble found for L={L} at beta={BETA}')
    return [p], 'v1'


def scalars(L, files):
    """Stream the ensemble; return (W, M_stored, M_theta) per configuration."""
    Ws, Ms, Mt = [], [], []
    step = max(128, 1024 * 4096 // (L * L))
    for p in files:
        with np.load(p) as d:
            Ws.append(np.asarray(d['W'], dtype=np.float64))
            Ms.append(np.asarray(d['M'], dtype=np.float64))
            th = d['theta_f16']
            n = len(Ws[-1])
            out = np.empty(n, dtype=np.float64)
            for s in range(0, n, step):
                b = th[s:s + step].astype(np.float32)
                mx = np.cos(b).mean(axis=(1, 2), dtype=np.float64)
                my = np.sin(b).mean(axis=(1, 2), dtype=np.float64)
                out[s:s + len(mx)] = np.hypot(mx, my)
                del b
            del th
            Mt.append(out)
    return (np.concatenate(Ws), np.concatenate(Ms), np.concatenate(Mt))


def estimate(w, m, V):
    sw = w.sum()
    mbar = float((w * m).sum() / sw)
    m2bar = float((w * m * m).sum() / sw)
    return mbar, BETA * V * (m2bar - mbar * mbar)


def bootstrap(w, m, V, nboot=NBOOT, seed=SEED):
    """Resample configurations with replacement; recompute the self-normalized
    weighted mean and second moment, hence chi, on every replicate."""
    rng = np.random.default_rng(seed)
    n = len(w)
    wm = w * m
    wm2 = wm * m
    mb = np.empty(nboot)
    cb = np.empty(nboot)
    pk = np.full(n, 1.0 / n)
    for b in range(nboot):
        c = rng.multinomial(n, pk)
        sw = float(c @ w)
        mu = float(c @ wm) / sw
        mu2 = float(c @ wm2) / sw
        mb[b] = mu
        cb[b] = BETA * V * (mu2 - mu * mu)
    rb = np.sqrt(cb / (BETA * V)) / mb
    return float(mb.std(ddof=1)), float(cb.std(ddof=1)), float(rb.std(ddof=1))


def main():
    os.makedirs('reports', exist_ok=True)
    res = {'beta': BETA, 'nboot': NBOOT, 'seed': SEED,
           'convention': 'chi = beta*V*(<|m|^2>-<|m|>^2), self-normalized '
                         'weights w=exp(-W-max(-W))',
           'per_L': {}}
    rows = []
    for L in LS:
        files, src = file_list(L)
        V = L * L
        W, M, Mth = scalars(L, files)
        dev = float(np.abs(M - Mth).max())
        lw = -W
        w = np.exp(lw - lw.max())
        ess = float(w.sum() ** 2 / (w * w).sum())
        n = len(W)
        mag, chi = estimate(w, M, V)
        mag_t, chi_t = estimate(w, Mth, V)
        mag_e, chi_e, r_e = bootstrap(w, M, V)
        r = math.sqrt(chi / (BETA * V)) / mag
        rec = {'src': src, 'n_files': len(files), 'N': n,
               'ESS': ess, 'ESS_frac': ess / n,
               'ESS_frac_below_0.05': bool(ess / n < 0.05),
               'mag': mag, 'mag_err_boot': mag_e,
               'chi': chi, 'chi_err_boot': chi_e,
               'r': r, 'r_err_boot': r_e,
               'chi_from_theta_f16': chi_t, 'mag_from_theta_f16': mag_t,
               'max_abs_dev_M_vs_theta': dev}
        if L in REF_CHI:
            c0, e0 = REF_CHI[L]
            rec['ref_chi'] = c0
            rec['ref_chi_err'] = e0
            rec['pull_sigma'] = (chi - c0) / math.sqrt(chi_e ** 2 + e0 ** 2)
            rec['ref_r'] = REF_R[L]
            rec['r_pull_sigma'] = (r - REF_R[L]) / r_e if r_e > 0 else float('nan')
        res['per_L'][str(L)] = rec
        rows.append((L, rec))
        print(f'L={L:>3} [{src}] N={n:>6} ESSf={ess/n:8.5f} '
              f'|m|={mag:.5f}({mag_e:.5f}) chi={chi:.4f}({chi_e:.4f}) '
              f'r={r:.5f}  pull={rec.get("pull_sigma", float("nan")):+.2f}',
              flush=True)

    lines = []
    lines.append(f'SNF reweighted susceptibility, beta = {BETA}')
    lines.append(f'chi = beta*V*(<|m|^2> - <|m|>^2), self-normalized weights, '
                 f'{NBOOT} bootstrap replicates over configurations')
    lines.append('')
    lines.append(f'{"L":>4} {"src":>4} {"N":>7} {"ESS":>9} {"ESSfrac":>8} '
                 f'{"<|m|>":>18} {"chi":>20} {"r":>18} {"ref chi":>12} '
                 f'{"pull":>7}')
    for L, d in rows:
        lines.append(
            f'{L:>4} {d["src"]:>4} {d["N"]:>7} {d["ESS"]:>9.1f} '
            f'{d["ESS_frac"]:>8.5f} '
            f'{d["mag"]:>10.5f}({d["mag_err_boot"]:.5f}) '
            f'{d["chi"]:>11.4f}({d["chi_err_boot"]:.4f}) '
            f'{d["r"]:>10.5f}({d["r_err_boot"]:.5f}) {d["ref_chi"]:>12.4f} '
            f'{d["pull_sigma"]:>+7.2f}'
            + ('   <-- ESS frac < 0.05' if d['ESS_frac_below_0.05'] else ''))
    lines.append('')
    lines.append('reference r: ' + '  '.join(f'{L}:{REF_R[L]:.5f}' for L in LS))
    lines.append('SNF       r: ' + '  '.join(f'{L}:{d["r"]:.5f}'
                                             for L, d in rows))
    lines.append('r pull    : ' + '  '.join(f'{L}:{d["r_pull_sigma"]:+.2f}'
                                            for L, d in rows))
    summary = '\n'.join(lines)
    res['summary'] = summary
    with open(OUT, 'w') as f:
        json.dump(res, f, indent=2)
    print('\n' + summary)
    print('\nsaved ->', OUT)


if __name__ == '__main__':
    main()
