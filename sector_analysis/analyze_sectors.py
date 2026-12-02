#!/usr/bin/env python3
"""Aggregate the sector scans, Wolff references, and instrumented runs into
the numbers and figures for theory/sector_tail.tex.

Reads   out_scan/sector_*.npz   (stored production streams, per-sample)
        out_wolff/wolff_*.npz   (equilibrium references, per-sample)
        out_instr/instr_*.npz   (instrumented transport trajectories)
        out/ckpt_bounds.json    (certified / realized transport bounds)
Writes  out/sector_results.json (all statistics with uncertainties)
        out/sector_numbers.tex  (macros consumed by the writeup)
        figs/fig_sector_dependence.(pdf|png)
        figs/fig_transport_crossing.(pdf|png)

Everything is pure post-processing; safe to re-run at any time (it uses
whatever chunks exist).
"""
import glob
import json
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, r'D:\thermohmcsnf2d\xy_snf')
from sector_common import (EPS_GRID, psis_khat, weight_summary, norm_weights,
                           mann_whitney_z, spearman_rho)   # noqa: E402

OUT = os.path.join(HERE, 'out')
FIGS = os.path.join(HERE, 'figs')

ENSEMBLES = {
    'eq128':   ('out_scan/sector_L128_snf_b1.12_chunk*.npz', 128),
    'eq64':    ('out_scan/sector_L64_snf_b1.12_chunk*.npz', 64),
    'eq32':    ('out_scan/sector_L32_snf_b1.12_chunk*.npz', 32),
    'v2_96':   ('out_scan/sector_L96_snf_b1.12_c*.npz', 96),
    'v2_128':  ('out_scan/sector_L128_snf_b1.12_c*.npz', 128),
    'v1_64':   ('out_scan/sector_L64_snf_b1.12.npz', 64),
    'v1_128':  ('out_scan/sector_L128_snf_b1.12.npz', 128),
    'v1_128ne': ('out_scan/sector_L128_ne_b1.12.npz', 128),
    'v1_64ne': ('out_scan/sector_L64_ne_b1.12.npz', 64),
}

SCAN_KEYS = ('W', 'M', 'E', 'vortex_stored', 'q_abs', 'q_net', 'wx_med',
             'wy_med', 'wx0', 'wy0', 'wx_mean', 'wy_mean', 'ndis_x', 'ndis_y',
             'wmax_row', 'min_margin', 'margin_counts',
             'sumcos_x', 'sumsin_x', 'sumcos_y', 'sumsin_y')


def load_group(pattern):
    files = sorted(glob.glob(os.path.join(HERE, pattern)))
    if not files:
        return None
    acc = {k: [] for k in SCAN_KEYS}
    chunk_id = []
    for ci, f in enumerate(files):
        try:
            with np.load(f, allow_pickle=False) as d:
                if 'done' not in d.files:
                    continue
                n = int(d['W'].shape[0])
                for k in SCAN_KEYS:
                    acc[k].append(np.asarray(d[k]))
                chunk_id.append(np.full(n, ci, dtype=np.int32))
        except Exception as e:
            print(f'[load] skip {f}: {e}', flush=True)
    if not chunk_id:
        return None
    out = {k: np.concatenate(v, axis=0) for k, v in acc.items() if v}
    out['chunk_id'] = np.concatenate(chunk_id)
    out['n_files'] = len(chunk_id)
    return out


def load_wolff(L, beta):
    files = sorted(
        glob.glob(os.path.join(HERE,
                               f'out_wolff/wolff_L{L}_b{beta:.2f}_c*.npz'))
        + glob.glob(os.path.join(HERE,
                                 f'out_wolff_gpu/wolff_L{L}_b{beta:.2f}_c*.npz')))
    if not files:
        return None
    keys = ('q_abs', 'wx_med', 'wy_med', 'wmax_row', 'ndis_x', 'ndis_y',
            'min_margin', 'margin_counts', 'M', 'E', 'wind_changed')
    acc = {k: [] for k in keys}
    chunk_id = []
    for ci, f in enumerate(files):
        try:
            with np.load(f, allow_pickle=False) as d:
                n = int(d['q_abs'].shape[0])
                for k in keys:
                    acc[k].append(np.asarray(d[k]))
                chunk_id.append(np.full(n, ci, dtype=np.int32))
        except Exception as e:
            print(f'[load] skip {f}: {e}', flush=True)
    if not chunk_id:
        return None
    out = {k: np.concatenate(v, axis=0) for k, v in acc.items()}
    out['chunk_id'] = np.concatenate(chunk_id)
    out['n_files'] = len(chunk_id)
    return out


def load_instr(L):
    files = sorted(glob.glob(os.path.join(HERE, f'out_instr/instr_L{L}_c*.npz')))
    if not files:
        return None
    acc, chunk_id = {}, []
    for ci, f in enumerate(files):
        try:
            with np.load(f, allow_pickle=False) as d:
                n = int(d['W'].shape[0])
                for k in d.files:
                    if k in ('L', 'beta_tar', 'gap', 'batch', 'seed',
                             'eps_grid', 'ckpt', 'replication_check'):
                        continue
                    acc.setdefault(k, []).append(np.asarray(d[k]))
                chunk_id.append(np.full(n, ci, dtype=np.int32))
        except Exception as e:
            print(f'[load] skip {f}: {e}', flush=True)
    if not chunk_id:
        return None
    out = {k: np.concatenate(v, axis=0) for k, v in acc.items()}
    out['chunk_id'] = np.concatenate(chunk_id)
    return out


def wilson_ci(k, n, z=1.0):
    """Wilson interval for a binomial rate (z=1 -> ~68%)."""
    if n == 0:
        return (float('nan'),) * 3
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return p, max(0.0, c - h), c + h


def jack_chunks(stat_fn, arrays, chunk_id):
    """Delete-one-chunk jackknife: returns (mean, err, values)."""
    ids = np.unique(chunk_id)
    if len(ids) < 2:
        return float('nan'), float('nan'), []
    vals = []
    for c in ids:
        sel = chunk_id != c
        vals.append(stat_fn(*[a[sel] for a in arrays]))
    vals = np.asarray(vals, dtype=np.float64)
    m = vals.mean()
    err = math.sqrt((len(ids) - 1) / len(ids) * ((vals - m) ** 2).sum())
    return float(m), float(err), vals.tolist()


def blocks_of(n, size):
    return np.arange(n) // size


def sector_chi2_between(p_norm, labels):
    """chi^2 between-sector component of the normalized weights."""
    tot = 0.0
    n = len(p_norm)
    for s in np.unique(labels):
        sel = labels == s
        tot += float(p_norm[sel].sum()) ** 2 / (sel.sum() / n)
    return tot - 1.0


def decile_labels(x, n_bins=10):
    qs = np.quantile(x, np.linspace(0, 1, n_bins + 1)[1:-1])
    return np.searchsorted(qs, x, side='right'), qs


def strict_wind(wx_med, wy_med, ndis_x, ndis_y, L):
    """Unambiguously wound configurations: nonzero median label with at
    most L/8 disagreeing rows (excludes the wide-dipole class)."""
    t = L // 8
    return (((np.abs(wx_med) >= 1) & (ndis_x <= t))
            | ((np.abs(wy_med) >= 1) & (ndis_y <= t)))


def analyze_ensemble(name, g, wolff, results, L):
    W = g['W']
    N = len(W)
    p = norm_weights(W)
    ws = weight_summary(W)
    khat_std = psis_khat(-W, tail='standard')
    khat_20 = psis_khat(-W, tail=0.2)
    nz = ((g['wx_med'] != 0) | (g['wy_med'] != 0))
    nzs = strict_wind(g['wx_med'], g['wy_med'], g['ndis_x'], g['ndis_y'], L)
    wrow = g['wmax_row'] >= 1
    nv = g['q_abs'].astype(np.float64)
    chunk_id = g['chunk_id']
    blk = chunk_id if len(np.unique(chunk_id)) >= 8 else blocks_of(N, 2048)

    res = {'N': N, 'n_files': int(g['n_files']), **ws,
           'khat_standard': khat_std, 'khat_fixed20': khat_20,
           'P_wind_nz': wilson_ci(int(nz.sum()), N),
           'n_wind_nz': int(nz.sum()),
           'P_wind_strict': wilson_ci(int(nzs.sum()), N),
           'n_wind_strict': int(nzs.sum()),
           'P_anyrow_wound': wilson_ci(int(wrow.sum()), N),
           'nv_mean': float(nv.mean()), 'nv_sd': float(nv.std()),
           'nv_reweighted': float((p * nv).sum()),
           'E_mean': float(g['E'].mean()),
           'E_reweighted': float((p * g['E']).sum())}

    # --- dependence tests ------------------------------------------------
    res['spearman_W_nv'] = spearman_rho(W, nv)

    def _sp(a, b):
        return spearman_rho(a, b)
    m, e, _ = jack_chunks(_sp, (W, nv), blk)
    res['spearman_W_nv_jack'] = [m, e]
    res['spearman_W_E'] = spearman_rho(W, g['E'])
    res['spearman_W_minmargin'] = spearman_rho(W, g['min_margin'])
    sw2 = (g['sumsin_x'] ** 2 + g['sumsin_y'] ** 2)
    res['spearman_W_sumsin2'] = spearman_rho(W, sw2)

    if nz.sum() >= 3:
        z, pval = mann_whitney_z(W[nz], W[~nz])
        res['mw_wind'] = {'z': z, 'p': pval,
                          'dmean_over_sd': float((W[nz].mean() - W[~nz].mean())
                                                 / W[~nz].std()),
                          'mean_nz': float(W[nz].mean()),
                          'mean_z': float(W[~nz].mean()),
                          'sd_z': float(W[~nz].std()),
                          'sd_nz': float(W[nz].std())}
    if nzs.sum() >= 3:
        z, pval = mann_whitney_z(W[nzs], W[~nzs])
        res['mw_wind_strict'] = {
            'z': z, 'p': pval,
            'dmean_over_sd': float((W[nzs].mean() - W[~nzs].mean())
                                   / W[~nzs].std())}
        res['Lambda_wind_strict'] = float(
            math.log(max(p[nzs].sum(), 1e-300) / (nzs.sum() / N)))
    # vortex deciles
    dec, edges = decile_labels(nv)
    cm = [float(W[dec == d].mean()) for d in range(dec.max() + 1)]
    cs = [float(W[dec == d].std()) for d in range(dec.max() + 1)]
    res['W_by_nv_decile'] = {'mean': cm, 'sd': cs,
                             'edges': edges.tolist(),
                             'grand_sd': float(W.std())}
    between = np.var([c for c in cm]) if len(cm) > 1 else 0.0
    res['eta2_W_nv_decile'] = float(between / np.var(W))

    # weight-scale decomposition
    chi2_tot = float(N * (p ** 2).sum() - 1.0)
    res['chi2_total'] = chi2_tot
    res['chi2_between_wind'] = sector_chi2_between(p, nz.astype(np.int8))
    res['chi2_between_wind_strict'] = sector_chi2_between(p, nzs.astype(np.int8))
    res['chi2_between_nvdec'] = sector_chi2_between(p, dec)
    res['Lambda_wind_nz'] = (float(math.log((p[nz].sum() / max(nz.sum(), 1))
                                            * N)) if nz.sum() > 0 else None)
    lam_dec = []
    for d in range(dec.max() + 1):
        sel = dec == d
        lam_dec.append(float(math.log(p[sel].sum() / (sel.sum() / N))))
    res['Lambda_nv_decile'] = lam_dec

    # --- top-K localization ----------------------------------------------
    order = np.argsort(p)
    res['topK'] = {}
    pct_nv = (np.argsort(np.argsort(nv)) + 0.5) / N
    pct_E = (np.argsort(np.argsort(g['E'])) + 0.5) / N
    pct_mm = (np.argsort(np.argsort(g['min_margin'])) + 0.5) / N
    for K in (10, 100, 1000):
        if K >= N:
            continue
        top = order[-K:]
        knz = int(nz[top].sum())
        knzs = int(nzs[top].sum())
        exp_nz = K * nz.mean()
        # binomial tail p-value P(X >= knz)
        pv = 1.0
        if knz > 0:
            from scipy import stats as st
            pv = float(st.binom.sf(knz - 1, K, nz.mean()))
        res['topK'][K] = {
            'mass': float(p[top].sum()),
            'n_wind_nz': knz, 'expected_wind_nz': float(exp_nz),
            'n_wind_strict': int(nzs[top].sum()),
            'p_binom': pv,
            'nv_pct_mean': float(pct_nv[top].mean()),
            'nv_pct_q10_q90': [float(np.quantile(pct_nv[top], 0.1)),
                               float(np.quantile(pct_nv[top], 0.9))],
            'E_pct_mean': float(pct_E[top].mean()),
            'minmargin_pct_mean': float(pct_mm[top].mean()),
            'n_chunks_hit': int(len(np.unique(chunk_id[top]))),
            'nv_mean': float(nv[top].mean()),
        }
        from scipy import stats as st
        ks = st.kstest(pct_nv[top], 'uniform')
        res['topK'][K]['ks_nv_pct_p'] = float(ks.pvalue)
        ks2 = st.kstest(pct_E[top], 'uniform')
        res['topK'][K]['ks_E_pct_p'] = float(ks2.pvalue)

    # khat with sectors removed / restricted
    res['khat_wind0_only'] = psis_khat(-W[~nz]) if (~nz).sum() > 100 else None
    res['khat_nostrict'] = psis_khat(-W[~nzs]) if (~nzs).sum() > 100 else None
    core = (nv >= np.quantile(nv, 0.1)) & (nv <= np.quantile(nv, 0.9))
    res['khat_nv_core80'] = psis_khat(-W[core & ~nz]) if (core & ~nz).sum() > 100 else None

    # --- comparison with the Wolff target --------------------------------
    if wolff is not None:
        wnv = wolff['q_abs'].astype(np.float64)
        wnz = ((wolff['wx_med'] != 0) | (wolff['wy_med'] != 0))
        wnzs = strict_wind(wolff['wx_med'], wolff['wy_med'],
                           wolff['ndis_x'], wolff['ndis_y'], L)
        Nw = len(wnv)
        res['wolff'] = {
            'N': Nw,
            'nv_mean': float(wnv.mean()), 'nv_sd': float(wnv.std()),
            'P_wind_nz': wilson_ci(int(wnz.sum()), Nw),
            'n_wind_nz': int(wnz.sum()),
            'P_wind_strict': wilson_ci(int(wnzs.sum()), Nw),
            'n_wind_strict': int(wnzs.sum()),
            'wind_change_rate': float(wolff['wind_changed'].mean()),
            'M_mean': float(wolff['M'].mean()),
            'E_mean': float(wolff['E'].mean()),
        }
        if wnzs.sum() > 0 and res['n_wind_strict'] > 0:
            res['wind_lag_strict_ratio'] = float(
                (res['n_wind_strict'] / N) / (wnzs.sum() / Nw))
        res['nv_lag_sd'] = float((nv.mean() - wnv.mean())
                                 / math.sqrt(wnv.var() / 1.0))
        res['nv_mean_diff'] = float(nv.mean() - wnv.mean())
        res['nv_reweighted_minus_wolff'] = float(res['nv_reweighted'] - wnv.mean())
        # identity check per nv decile: Lambda_hat vs log(P_tar/P_path)
        lam_th = []
        for d in range(dec.max() + 1):
            lo = -np.inf if d == 0 else edges[d - 1]
            hi = np.inf if d == dec.max() else edges[d]
            pt = ((wnv > lo) & (wnv <= hi)).mean()
            pp = ((nv > lo) & (nv <= hi)).mean()
            lam_th.append(float(math.log(max(pt, 0.5 / Nw)
                                         / max(pp, 0.5 / N))))
        res['Lambda_nv_decile_wolff'] = lam_th
        # winding lag ratio
        pp = res['P_wind_nz'][0]
        pt = res['wolff']['P_wind_nz'][0]
        res['wind_lag_ratio_path_over_target'] = (pp / pt if pt > 0 else None)
    results[name] = res
    print(f'[analyze] {name}: N={N} khat={khat_std:.3f} '
          f'P_nz={res["P_wind_nz"][0]:.3g} nv_mean={res["nv_mean"]:.2f}',
          flush=True)


def analyze_instr(L, results):
    g = load_instr(L)
    if g is None:
        return None
    N = len(g['W'])
    det = g['det_cross_links'].astype(np.int64)
    res = {
        'N': N,
        'replication': 'see instr meta json',
        'det_cross_mean': float(det.mean()),
        'det_cross_max': int(det.max()),
        'frac_traj_det_cross': float((det > 0).mean()),
        'det_flips_mean': float(g['det_flips'].mean()),
        'det_flip_substeps_mean': float(g['det_flip_substeps'].mean()),
        'stoch_flips_mean': float(g['stoch_flips'].mean()),
        'det_over_stoch_flips': float(g['det_flips'].sum()
                                      / max(1, g['stoch_flips'].sum())),
        'det_wind_changes_total': int(g['det_wind_changes'].sum()),
        'stoch_wind_changes_mean': float(g['stoch_wind_changes'].mean()),
        'stoch_wind_changes_total': int(g['stoch_wind_changes'].sum()),
        'max_dtheta_traj_max': float(g['max_dtheta_traj'].max()),
        'min_margin_traj_median': float(np.median(g['min_margin_traj'])),
        'frac_traj_margin_gt_4delta': float(
            (g['min_margin_traj'] > 4 * 0.242316).mean()),
        'qabs_path_mean': g['qabs_path'].mean(axis=0).tolist()
        if g['qabs_path'].size else [],
        'W_var': float(g['W'].var()),
        'khat_standard': psis_khat(-g['W']),
    }
    # does W depend on transport crossings?
    if (det > 0).sum() >= 3 and (det == 0).sum() >= 3:
        z, pv = mann_whitney_z(g['W'][det > 0], g['W'][det == 0])
        res['mw_W_detcross'] = {
            'z': z, 'p': pv,
            'dmean_over_sd': float((g['W'][det > 0].mean()
                                    - g['W'][det == 0].mean())
                                   / g['W'][det == 0].std())}
        p = norm_weights(g['W'])
        order = np.argsort(p)
        for K in (10, 100):
            if K < N:
                top = order[-K:]
                res[f'top{K}_frac_det_cross'] = float((det[top] > 0).mean())
    res['spearman_W_detcross'] = spearman_rho(g['W'], det)
    results[f'instr_L{L}'] = res
    print(f'[analyze] instr_L{L}: N={N} det_cross_mean='
          f'{res["det_cross_mean"]:.3f} frac={res["frac_traj_det_cross"]:.3f} '
          f'det_wind={res["det_wind_changes_total"]}', flush=True)
    return g


def margin_curu(margin_counts, V):
    """Per-link boundary-tail fraction for each eps in EPS_GRID.

    Rows with margin_counts == -1 (subsampled by scan_stored_fast) are
    excluded; column 0 flags the row."""
    ok = margin_counts[:, 0] >= 0
    if not ok.any():
        return [float('nan')] * margin_counts.shape[1]
    return (margin_counts[ok].mean(axis=0) / (2.0 * V)).tolist()


def margin_tail_at(eps_grid, tail, eps):
    """Log-log interpolate the per-link boundary-tail fraction at eps."""
    x = np.log(np.asarray(eps_grid))
    y = np.log(np.maximum(np.asarray(tail), 1e-300))
    return float(np.exp(np.interp(math.log(eps), x, y)))


def main():
    os.makedirs(OUT, exist_ok=True)
    os.makedirs(FIGS, exist_ok=True)
    results = {'eps_grid': EPS_GRID.tolist()}

    try:
        with open(os.path.join(OUT, 'ckpt_bounds.json'), encoding='utf-8') as f:
            results['bounds'] = {
                'certified': json.load(f)['certified']}
        with open(os.path.join(OUT, 'ckpt_bounds.json'), encoding='utf-8') as f:
            b = json.load(f)
        results['bounds']['per_volume'] = {
            k: {'R_max_realized': v['R_max_realized'],
                'delta_max_realized': v['delta_max_realized'],
                'max_layer_margin_sum4': v['max_layer_margin_sum4']}
            for k, v in b['volumes'].items()}
    except Exception as e:
        print(f'[analyze] no ckpt bounds: {e}', flush=True)

    wolff = {}
    for L in (32, 64, 128):
        for beta in (1.12, 1.02):
            w = load_wolff(L, beta)
            if w is not None:
                wolff[(L, beta)] = w
                V = L * L
                results[f'wolff_L{L}_b{beta:.2f}'] = {
                    'N': len(w['q_abs']),
                    'nv_mean': float(w['q_abs'].mean()),
                    'nv_sd': float(w['q_abs'].std()),
                    'rho_v': float(w['q_abs'].mean() / V),
                    'P_wind_nz': wilson_ci(
                        int(((w['wx_med'] != 0) | (w['wy_med'] != 0)).sum()),
                        len(w['q_abs'])),
                    'wind_change_rate': float(w['wind_changed'].mean()),
                    'margin_tail_per_link': margin_curu(w['margin_counts'], V),
                    'M_mean': float(w['M'].mean()),
                    'E_per_link': float(w['E'].mean() / (2 * V)),
                }
                print(f'[analyze] wolff L{L} b{beta}: N={len(w["q_abs"])}',
                      flush=True)

    groups = {}
    for name, (pat, L) in ENSEMBLES.items():
        g = load_group(pat)
        if g is None:
            print(f'[analyze] missing group {name}', flush=True)
            continue
        groups[name] = (g, L)
        wref = wolff.get((L, 1.12))
        analyze_ensemble(name, g, wref, results, L)
        results[name]['L'] = L
        results[name]['margin_tail_per_link'] = margin_curu(
            g['margin_counts'], L * L)

    for L in (64, 96, 128):
        analyze_instr(L, results)

    with open(os.path.join(OUT, 'sector_results.json'), 'w',
              encoding='utf-8') as f:
        json.dump(results, f, indent=1, default=float)
    print('[analyze] wrote out/sector_results.json', flush=True)

    try:
        make_figures(groups, wolff, results)
    except Exception as e:
        import traceback
        traceback.print_exc()
        print(f'[analyze] figures failed: {e}', flush=True)

    try:
        write_macros(results)
    except Exception as e:
        print(f'[analyze] macros failed: {e}', flush=True)


# --------------------------------------------------------------------------
# figures
# --------------------------------------------------------------------------

def make_figures(groups, wolff, results):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    sys.path.insert(0, r'D:\thermohmcsnf2d\xy_snf')
    import prd_style
    prd_style.apply()
    C = prd_style.COLORS

    def tag(ax, s):
        ax.text(0.03, 0.97, s, transform=ax.transAxes, va='top', ha='left',
                fontsize=9)

    # ---------------- figure 1: sector dependence of the weights ----------
    if 'eq128' in groups:
        g, L = groups['eq128']
        W = g['W']
        N = len(W)
        p = norm_weights(W)
        nv = g['q_abs'].astype(np.float64)
        nz = ((g['wx_med'] != 0) | (g['wy_med'] != 0))
        fig, axs = plt.subplots(2, 2, figsize=prd_style.TWO_COL_2X2)

        ax = axs[0, 0]
        w0 = W[~nz] - W.mean()
        w1 = W[nz] - W.mean()
        bins = np.linspace(min(w0.min(), w1.min() if w1.size else -1),
                           max(w0.max(), w1.max() if w1.size else 1), 80)
        ax.hist(w0, bins=bins, density=True, histtype='stepfilled',
                alpha=0.35, color=C['blue'], label=r'$(W_x,W_y)=(0,0)$')
        if w1.size:
            ax.hist(w1, bins=bins, density=True, histtype='step',
                    color=C['red'], label=r'$(W_x,W_y)\neq(0,0)$')
        ax.set_yscale('log')
        ax.set_xlabel(r'$W-\overline{W}$')
        ax.set_ylabel('density')
        ax.legend(loc='upper right')
        tag(ax, '(a)')

        ax = axs[0, 1]
        lam = results['eq128'].get('Lambda_nv_decile')
        lamw = results['eq128'].get('Lambda_nv_decile_wolff')
        if lam:
            x = np.arange(1, len(lam) + 1)
            ax.plot(x, lam, 'o-', color=C['blue'],
                    label=r'$\log\,\hat E[w\,|\,\sigma]/\hat E[w]$')
            if lamw:
                ax.plot(x, lamw, 's--', color=C['orange'],
                        label=r'$\log\,\hat P_{\rm tar}(\sigma)/'
                              r'\hat P_{\rm path}(\sigma)$')
            ax.axhline(0, color='k', lw=0.5)
            ax.set_xlabel(r'vortex-count decile $\sigma$')
            ax.set_ylabel(r'$\Lambda_\sigma$')
            ax.legend(loc='lower left')
        tag(ax, '(b)')

        ax = axs[1, 0]
        pct_nv = (np.argsort(np.argsort(nv)) + 0.5) / N
        order = np.argsort(p)
        top100 = order[-100:]
        top10 = order[-10:]
        logw_exc = (-W) - (-W)[order[: int(0.99 * N)]].max()
        sel = np.random.default_rng(1).choice(N, 20000, replace=False)
        ax.plot(pct_nv[sel], -W[sel] + W.mean(), '.', ms=1, alpha=0.2,
                color=C['gray'], rasterized=True)
        ax.plot(pct_nv[top100], -W[top100] + W.mean(), 'o', ms=3,
                mfc='none', color=C['blue'], label='top 100 weights')
        ax.plot(pct_nv[top10], -W[top10] + W.mean(), 's', ms=4,
                color=C['red'], label='top 10')
        if nz[top100].any():
            t = top100[nz[top100]]
            ax.plot(pct_nv[t], -W[t] + W.mean(), 'x', ms=6, color=C['green'],
                    label=r'top100 with $W\neq0$')
        ax.set_xlabel(r'vortex-count percentile of sample')
        ax.set_ylabel(r'$-(W-\overline{W})$')
        ax.legend(loc='upper center', ncol=2)
        tag(ax, '(c)')

        ax = axs[1, 1]
        labels, kvals = [], []
        for key, lab in [('khat_standard', 'all'),
                         ('khat_wind0_only', r'$W=(0,0)$ only'),
                         ('khat_nv_core80', r'central 80% $n_v$,'
                                            '\n' r'$W=(0,0)$')]:
            v = results['eq128'].get(key)
            if v is not None:
                labels.append(lab)
                kvals.append(v)
        ax.bar(range(len(kvals)), kvals, color=[C['blue'], C['sky'],
                                                C['green']][:len(kvals)])
        ax.axhline(0.7, color=C['red'], ls='--', lw=0.8)
        ax.axhline(0.5, color='k', ls=':', lw=0.8)
        ax.set_xticks(range(len(kvals)))
        ax.set_xticklabels(labels, fontsize=6.5)
        ax.set_ylabel(r'PSIS $\widehat{k}$ (standard tail)')
        tag(ax, '(d)')

        fig.tight_layout()
        fig.savefig(os.path.join(FIGS, 'fig_sector_dependence.pdf'))
        fig.savefig(os.path.join(FIGS, 'fig_sector_dependence.png'), dpi=220)
        plt.close(fig)
        print('[figs] fig_sector_dependence done', flush=True)

    # ---------------- figure 2: transport crossings and lag ---------------
    fig, axs = plt.subplots(2, 2, figsize=prd_style.TWO_COL_2X2)
    ax = axs[0, 0]
    eps = np.asarray(results['eps_grid'])
    for key, lab, col in [('eq128', 'SNF path endpoint $L{=}128$', C['blue']),
                          ('wolff_L128_b1.12',
                           r'equilibrium $\beta{=}1.12$', C['orange']),
                          ('wolff_L128_b1.02',
                           r'equilibrium $\beta{=}1.02$', C['green'])]:
        r = results.get(key)
        if r and 'margin_tail_per_link' in r:
            ax.loglog(eps, r['margin_tail_per_link'], 'o-', ms=2.5,
                      color=col, label=lab)
    bounds = results.get('bounds', {})
    if bounds:
        dmax = bounds['certified']['delta_max']
        ax.axvline(dmax, color='k', ls='--', lw=0.7)
        ax.axvline(4 * dmax, color='k', ls=':', lw=0.7)
        dre = bounds.get('per_volume', {}).get('128', {})
        if dre:
            ax.axvline(dre['max_layer_margin_sum4'], color=C['red'],
                       ls='-', lw=0.7)
    ax.set_xlabel(r'margin $\epsilon$ to the wrapping boundary [rad]')
    ax.set_ylabel(r'per-link $P(\pi-|\Delta\theta_\ell|<\epsilon)$')
    ax.legend(loc='upper left', fontsize=6)
    tag(ax, '(a)')

    ax = axs[0, 1]
    gi = load_instr(128)
    if gi is not None:
        det = gi['det_cross_links']
        mx = max(5, int(det.max()) + 1)
        ax.hist(det, bins=np.arange(-0.5, mx + 0.5), color=C['blue'],
                histtype='stepfilled', alpha=0.6,
                label=f'deterministic (mean {det.mean():.2f})')
        ax.axvline(gi['stoch_flips'].mean() / 512.0, color=C['orange'],
                   lw=0.8, ls='--',
                   label='stochastic flips / 512')
        ax.set_yscale('log')
        ax.set_xlabel('boundary crossings per trajectory')
        ax.set_ylabel('trajectories')
        ax.legend(fontsize=6)
    tag(ax, '(b)')

    ax = axs[1, 0]
    if gi is not None and gi['qabs_path'].size:
        layers = np.arange(1, gi['qabs_path'].shape[1] + 1) * 8
        ax.plot(layers, gi['qabs_path'].mean(axis=0), 'o-', color=C['blue'],
                label='path (instrumented SNF)')
        r = results.get('wolff_L128_b1.12')
        if r:
            ax.axhline(r['nv_mean'], color=C['orange'], ls='--',
                       label=r'equilibrium $\beta{=}1.12$')
        r0 = results.get('wolff_L128_b1.02')
        if r0:
            ax.axhline(r0['nv_mean'], color=C['green'], ls=':',
                       label=r'equilibrium $\beta{=}1.02$')
        ax.set_xlabel('annealing layer $l$')
        ax.set_ylabel(r'$\langle\sum_p|q_p|\rangle$')
        ax.legend(fontsize=6)
    tag(ax, '(c)')

    ax = axs[1, 1]
    xs, ys, es, cols = [], [], [], []
    lbl = []
    for i, (key, wkey) in enumerate([
            ('eq128', 'wolff_L128_b1.12')]):
        r = results.get(key)
        w = results.get(wkey)
        w0 = results.get('wolff_L128_b1.02')
        if r:
            pth = r['P_wind_nz']
            xs.append(0); ys.append(pth[0])
            es.append([pth[0] - pth[1], pth[2] - pth[0]])
            cols.append(C['blue']); lbl.append('SNF path $L{=}128$')
        if w:
            pt = w['P_wind_nz']
            xs.append(1); ys.append(pt[0])
            es.append([pt[0] - pt[1], pt[2] - pt[0]])
            cols.append(C['orange']); lbl.append(r'eq.\ $\beta{=}1.12$')
        if w0:
            pt = w0['P_wind_nz']
            xs.append(2); ys.append(pt[0])
            es.append([pt[0] - pt[1], pt[2] - pt[0]])
            cols.append(C['green']); lbl.append(r'eq.\ $\beta{=}1.02$')
    if xs:
        ticklab = {0: 'path', 1: r'$\beta{=}1.12$', 2: r'$\beta{=}1.02$'}
        for x, y, e, c, la in zip(xs, ys, np.array(es).T.reshape(2, -1).T,
                                  cols, lbl):
            ax.errorbar([x], [y], yerr=[[e[0]], [e[1]]], fmt='o', color=c,
                        label=la)
        ax.set_yscale('log')
        ax.set_xticks(xs)
        ax.set_xticklabels([ticklab[x] for x in xs], fontsize=7)
        ax.set_ylabel(r'$P[(W_x,W_y)\neq(0,0)]$')
    tag(ax, '(d)')

    fig.tight_layout()
    fig.savefig(os.path.join(FIGS, 'fig_transport_crossing.pdf'))
    fig.savefig(os.path.join(FIGS, 'fig_transport_crossing.png'), dpi=220)
    plt.close(fig)
    print('[figs] fig_transport_crossing done', flush=True)


def _fmt(v, digits=3):
    if v is None or (isinstance(v, float) and not math.isfinite(v)):
        return r'\textbf{TODO}'
    if isinstance(v, float):
        return f'{v:.{digits}g}'
    return str(v)


def _sci(v, digits=2):
    """LaTeX scientific notation for math mode."""
    if v is None or not math.isfinite(v) or v <= 0:
        return r'\textbf{TODO}'
    ex = int(math.floor(math.log10(v)))
    man = v / 10 ** ex
    if ex == 0:
        return f'{v:.{digits}g}'
    return f'{man:.{digits}g}\\times10^{{{ex}}}'


def _grouped(n):
    s = str(int(n))
    out = []
    while len(s) > 3:
        out.insert(0, s[-3:])
        s = s[:-3]
    out.insert(0, s)
    return '\\,'.join(out)


def write_macros(results):
    lines = ['% auto-generated by analyze_sectors.py -- do not edit']

    def add(name, val):
        lines.append(f'\\newcommand{{\\{name}}}{{{val}}}')

    b = results.get('bounds', {})
    lay128 = None
    if b:
        add('StDeltaCert', f"{b['certified']['delta_max']:.6f}")
        add('StFourDeltaCert', f"{4 * b['certified']['delta_max']:.6f}")
        pv = b.get('per_volume', {}).get('128', {})
        if pv:
            add('StDeltaRealA', _sci(pv['delta_max_realized']))
            add('StLayerMargin', _sci(pv['max_layer_margin_sum4']))
            lay128 = pv['max_layer_margin_sum4']

    e = results.get('eq128')
    eps = results.get('eps_grid')
    if e:
        add('StKhatStd', _fmt(e['khat_standard']))
        add('StKhatTwenty', _fmt(e['khat_fixed20']))
        add('StKhatWindZero', _fmt(e.get('khat_wind0_only')))
        add('StKhatCore', _fmt(e.get('khat_nv_core80')))
        add('StNeq', _grouped(e['N']))
        add('StESSabs', _fmt(e['ESS_abs'], 5))
        add('StPnz', _sci(e['P_wind_nz'][0]))
        add('StPnzStrict', _sci(e['P_wind_strict'][0]))
        add('StNnzStrict', str(e['n_wind_strict']))
        add('StSpearWnv', _fmt(e['spearman_W_nv']))
        add('StSpearWnvErr', _fmt(e['spearman_W_nv_jack'][1], 2))
        add('StSpearWE', _fmt(e['spearman_W_E']))
        add('StSpearWSw', _fmt(e['spearman_W_sumsin2']))
        mw = e.get('mw_wind')
        if mw:
            add('StMWzWind', _fmt(mw['z']))
            add('StMWdmean', _fmt(mw['dmean_over_sd'], 2))
        add('StChiTot', _sci(e['chi2_total'], 3))
        add('StChiWind', _sci(e['chi2_between_wind'], 2)
            if e['chi2_between_wind'] > 0 else _fmt(e['chi2_between_wind'], 2))
        add('StChiNv', _sci(e['chi2_between_nvdec'], 2)
            if e['chi2_between_nvdec'] > 0 else _fmt(e['chi2_between_nvdec'], 2))
        t100 = e.get('topK', {}).get(100)
        t10 = e.get('topK', {}).get(10)
        if t100:
            add('StTopHundredNvPct', _fmt(t100['nv_pct_mean'], 2))
            add('StTopHundredEPct', _fmt(t100['E_pct_mean'], 2))
            add('StTopHundredWind', str(t100['n_wind_nz']))
            add('StTopHundredMass', _fmt(t100['mass'], 2))
        if t10:
            add('StTopTenWind', str(t10['n_wind_nz']))
        w = e.get('wolff')
        if w:
            add('StWolffPnz', _sci(w['P_wind_nz'][0]))
            add('StWolffPnzLo', _sci(w['P_wind_nz'][1]))
            add('StWolffPnzHi', _sci(w['P_wind_nz'][2]))
            add('StWolffPnzStrict', _sci(w['P_wind_strict'][0]))
            add('StWolffNsamp', _grouped(w['N']))
            add('StNvWolff', _fmt(w['nv_mean'], 4))
            r = e.get('wind_lag_ratio_path_over_target')
            if r:
                k1 = max(e['n_wind_nz'], 1)
                k2 = max(w['n_wind_nz'], 1)
                dr = r * math.sqrt(1.0 / k1 + 1.0 / k2)
                add('StWindLag', f'{r:.2g}\\,({dr:.1g})')
            rs = e.get('wind_lag_strict_ratio')
            if rs:
                k1 = max(e['n_wind_strict'], 1)
                k2 = max(w['n_wind_strict'], 1)
                drs = rs * math.sqrt(1.0 / k1 + 1.0 / k2)
                add('StWindLagStrict', f'{rs:.2g}\\,({drs:.1g})')
            add('StNvLagSd', _fmt(e['nv_mean_diff'] / w['nv_sd'], 2))
        add('StNvPath', _fmt(e['nv_mean'], 4))
        add('StNvRew', _fmt(e['nv_reweighted'], 4))
        if eps and 'margin_tail_per_link' in e and lay128:
            add('StMarginTailLayerEq',
                _sci(margin_tail_at(eps, e['margin_tail_per_link'], lay128)))
    wref = results.get('wolff_L128_b1.12')
    if wref and eps and lay128:
        add('StMarginTailLayerWolff',
            _sci(margin_tail_at(eps, wref['margin_tail_per_link'], lay128)))

    i = results.get('instr_L128')
    if i:
        add('StDetCrossMean', _fmt(i['det_cross_mean']))
        add('StDetFrac', _fmt(i['frac_traj_det_cross']))
        add('StDetWind', str(i['det_wind_changes_total']))
        add('StStochWindTot', str(i['stoch_wind_changes_total']))
        add('StStochFlips', _sci(i['stoch_flips_mean'], 3))
        add('StDetFlips', _fmt(i['det_flips_mean']))
        add('StFlipRatio', _sci(i['det_over_stoch_flips']))
        add('StMaxDth', _sci(i['max_dtheta_traj_max'], 3))
        add('StInstrN', _grouped(i['N']))
        add('StFracSafeCert', _fmt(i['frac_traj_margin_gt_4delta']))
        for K in (100,):
            v = i.get(f'top{K}_frac_det_cross')
            if v is not None:
                add('StTopHundredDetCross', _fmt(v, 2))
    with open(os.path.join(OUT, 'sector_numbers.tex'), 'w',
              encoding='utf-8') as f:
        f.write('\n'.join(lines) + '\n')
    print('[analyze] wrote out/sector_numbers.tex', flush=True)


if __name__ == '__main__':
    main()
