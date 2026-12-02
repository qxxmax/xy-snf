#!/usr/bin/env python3
"""Regenerate phi^4 (APPENDIX) figures in PRD style: no titles."""
import os, json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from prd_style import (apply, ONE_COL, ONE_COL_SQUARE, TWO_COL, TWO_COL_TALL,
                        TWO_COL_2X2, COLORS, remove_title)

apply()
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'figures_prd_phi4')
os.makedirs(OUT, exist_ok=True)


def jarz(W):
    Wm = W.mean()
    return -np.log(np.mean(np.exp(-(W - Wm)))) + Wm


# ----------------------------------------------------------------------
# A1. phi^4 SW-cluster vs HMC autocorrelation (TWO_COL wide, 3 panels)
# ----------------------------------------------------------------------
def figA_autocorr():
    path = 'autocorr_phi4_L16.json'
    if not os.path.exists(path):
        print('skip figA_autocorr'); return
    with open(path) as f: d = json.load(f)
    L = d['L']; rows = d['rows']
    ks = sorted(float(k) for k in rows)
    KC = 0.27
    fig, axes = plt.subplots(1, 3, figsize=TWO_COL)
    for ax, (obs, lbl) in zip(axes[:2], [('|m|', r'$\tau_{\rm int}(|m|)$ [sweeps]'),
                                            ('<phi^2>', r'$\tau_{\rm int}(\langle\phi^2\rangle)$ [sweeps]')]):
        h = [rows[str(k)]['hmc'][obs]['tau'] for k in ks]
        he = [rows[str(k)]['hmc'][obs]['tau_err'] for k in ks]
        s = [rows[str(k)]['cluster'][obs]['tau'] for k in ks]
        se = [rows[str(k)]['cluster'][obs]['tau_err'] for k in ks]
        ax.errorbar(ks, h, yerr=he, fmt='o-', color=COLORS['blue'], ms=3.2,
                     lw=0.8, capsize=2, label='HMC', mfc='white', mew=0.6)
        ax.errorbar(ks, s, yerr=se, fmt='s-', color=COLORS['red'], ms=3.2,
                     lw=0.8, capsize=2, label='SW-cluster + HMC', mfc='white', mew=0.6)
        ax.axvline(KC, color=COLORS['gray'], ls=':', lw=0.6, alpha=0.7)
        ax.set_xlabel(r'$\kappa$'); ax.set_ylabel(lbl); ax.set_yscale('log')
        if obs == '|m|': ax.legend(loc='upper left')
    # cost
    ax = axes[2]
    nsw = d['n_sweep']
    hc = np.array([rows[str(k)]['t_hmc_s'] / nsw for k in ks])
    sc = np.array([rows[str(k)]['t_cluster_s'] / nsw for k in ks])
    ht = np.array([rows[str(k)]['hmc']['|m|']['tau'] for k in ks])
    st = np.array([rows[str(k)]['cluster']['|m|']['tau'] for k in ks])
    ax.plot(ks, 2 * ht * hc, 'o-', color=COLORS['blue'], ms=3.2, lw=0.8,
             mfc='white', mew=0.6, label='HMC')
    ax.plot(ks, 2 * st * sc, 's-', color=COLORS['red'], ms=3.2, lw=0.8,
             mfc='white', mew=0.6, label='SW+HMC')
    ax.axvline(KC, color=COLORS['gray'], ls=':', lw=0.6, alpha=0.7)
    ax.set_xlabel(r'$\kappa$')
    ax.set_ylabel(r'cost per indep. $|m|$ sample [s]')
    ax.set_yscale('log')
    ax.legend()
    remove_title(*axes)
    fig.tight_layout(pad=0.3)
    fig.savefig(os.path.join(OUT, 'figA_autocorr_phi4.pdf'))
    fig.savefig(os.path.join(OUT, 'figA_autocorr_phi4.png'), dpi=300)
    print('saved figA_autocorr_phi4')


# ----------------------------------------------------------------------
# A2. phi^4 2x2x2 ablation (TWO_COL, 3 panels)
# ----------------------------------------------------------------------
def figA_ablation():
    # Prefer v3 (post-fix) if available
    path = ('ablation_phi4_v3_L16.json' if os.path.exists('ablation_phi4_v3_L16.json')
            else 'ablation_phi4_L16.json')
    if not os.path.exists(path):
        print('skip figA_ablation'); return
    with open(path) as f: d = json.load(f)
    cells = d['cells']
    names, ess, ess_err, eta, pull = [], [], [], [], []
    for kernel in ['hmc', 'cluster']:
        for snf in [False, True]:
            for res in [False, True]:
                for c in cells:
                    if c['kernel'] == kernel and c['snf'] == snf and c['resample'] == res:
                        names.append(c['name'])
                        ess.append(c['ess_frac']); ess_err.append(c['ess_frac_err'])
                        eta.append(c['eta_eff']); pull.append(c['maxpull'])
                        break
    colors_bar = [COLORS['blue'] if 'hmc' in n else COLORS['red'] for n in names]
    hatches = ['' if 'NE' in n else '//' for n in names]
    fig, axes = plt.subplots(1, 3, figsize=TWO_COL)
    x = np.arange(len(names))
    short = [n.replace('hmc+', 'H,').replace('cluster+', 'C,')
              .replace('NE+', 'NE,').replace('SNF+', 'SNF,') for n in names]
    for ax, vals, errs, ylabel, ylog, hline in [
            (axes[0], ess, ess_err, r'$\mathrm{ESS}_{\rm frac}$', True, None),
            (axes[1], eta, None,
              r'$\eta_{\rm eff}$ [s$^{-1}$]', True, None),
            (axes[2], pull, None,
              r'max pull vs reference [$\sigma$]', False, 2.0)]:
        bars = ax.bar(x, vals, yerr=errs, capsize=1.5,
                       color=colors_bar, edgecolor='black', linewidth=0.5)
        for b, h in zip(bars, hatches):
            b.set_hatch(h)
        ax.set_xticks(x)
        ax.set_xticklabels(short, rotation=30, ha='right', fontsize=6.2)
        ax.set_ylabel(ylabel)
        if ylog: ax.set_yscale('log')
        if hline is not None:
            ax.axhline(hline, color=COLORS['gray'], ls='--', lw=0.6)
    remove_title(*axes)
    fig.tight_layout(pad=0.3)
    fig.savefig(os.path.join(OUT, 'figA_ablation_phi4.pdf'))
    fig.savefig(os.path.join(OUT, 'figA_ablation_phi4.png'), dpi=300)
    print(f'saved figA_ablation_phi4 (from {path})')


# ----------------------------------------------------------------------
# A3. phi^4 work distributions for the 4 AIS cells (TWO_COL wide)
# ----------------------------------------------------------------------
def figA_work_distributions():
    path = ('ablation_phi4_v3_W_L16.npz' if os.path.exists('ablation_phi4_v3_W_L16.npz')
            else 'ablation_phi4_W_L16.npz')
    if not os.path.exists(path):
        print('skip figA_work'); return
    d = np.load(path, allow_pickle=False)
    keys = sorted([k for k in d.files if k.endswith('+AIS')])
    if not keys: keys = sorted(d.files)
    fig, ax = plt.subplots(figsize=ONE_COL)
    cmap = {'hmc+NE+AIS': (COLORS['blue'], '-'),
             'hmc+SNF+AIS': (COLORS['red'], '-'),
             'cluster+NE+AIS': (COLORS['blue'], '--'),
             'cluster+SNF+AIS': (COLORS['red'], '--')}
    all_W = np.concatenate([d[k] for k in keys if d[k].size > 0])
    bins = np.linspace(np.percentile(all_W, 1), np.percentile(all_W, 99), 70)
    for name in keys:
        W = d[name]
        if W.size == 0: continue
        c, ls = cmap.get(name, (COLORS['gray'], '-'))
        ax.hist(W, bins=bins, density=True, histtype='step', lw=1.0,
                 color=c, linestyle=ls,
                 label=name.replace('+AIS', '').replace('+', ', '))
        dF = jarz(W)
        ax.axvline(dF, color=c, ls=ls, lw=0.5, alpha=0.5)
    ax.set_xlabel(r'$W$')
    ax.set_ylabel(r'$P_F(W)$')
    ax.legend(loc='upper left', fontsize=6.5)
    remove_title(ax)
    fig.tight_layout(pad=0.3)
    fig.savefig(os.path.join(OUT, 'figA_work_dist_phi4.pdf'))
    fig.savefig(os.path.join(OUT, 'figA_work_dist_phi4.png'), dpi=300)
    print(f'saved figA_work_dist_phi4 (from {path})')


# ----------------------------------------------------------------------
# A4. SNF effectiveness phi^4 vs XY (single comparison bar plot, ONE_COL)
# ----------------------------------------------------------------------
def figA_phi4_vs_xy():
    paths = ['phi4_snf_L16_ns16.json', 'phi4_snf_L16_ns32.json']
    rows = []
    for p in paths:
        if not os.path.exists(p): continue
        with open(p) as f: d = json.load(f)
        rows.append({'ns': d['n_step'],
                      'NE': d['ne_mcmc']['ESS_frac'],
                      'SNF': d['snf']['ESS_frac'],
                      'gain': d['ess_gain']})
    xy_path = r'..\xy_snf\ablation_components_L16.json'
    if os.path.exists(xy_path):
        with open(xy_path) as f: d = json.load(f)
        ne = snf = None
        for c in d['cells']:
            if c['prior'] == 'local' and not c['resample']:
                if c['snf']: snf = c
                else: ne = c
        if ne is not None and snf is not None:
            rows.append({'ns': d['n_step'], 'NE': ne['ess_frac'],
                          'SNF': snf['ess_frac'],
                          'gain': snf['ess_frac'] / max(ne['ess_frac'], 1e-12),
                          'label': 'XY'})
    if not rows:
        print('skip figA_phi4_vs_xy'); return
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(TWO_COL[0] * 0.6, ONE_COL[1] * 1.0))
    labels = [(r.get('label', r'$\phi^4$') + fr' $n_s={r["ns"]}$') for r in rows]
    x = np.arange(len(rows)); w = 0.36
    ax1.bar(x - w/2, [r['NE'] for r in rows], w, color=COLORS['blue'],
             label='NE-MCMC')
    ax1.bar(x + w/2, [r['SNF'] for r in rows], w, color=COLORS['red'],
             label='SNF')
    ax1.set_xticks(x); ax1.set_xticklabels(labels, rotation=15, ha='right', fontsize=6.5)
    ax1.set_yscale('log')
    ax1.set_ylabel(r'$\mathrm{ESS}_{\rm frac}$')
    ax1.legend()
    bars = ax2.bar(x, [r['gain'] for r in rows], color=COLORS['orange'])
    ax2.axhline(1.0, color=COLORS['gray'], ls='--', lw=0.6)
    for i, r in enumerate(rows):
        ax2.text(i, r['gain'] * 1.05, fr"${r['gain']:.2f}\times$",
                  ha='center', fontsize=6.5)
    ax2.set_xticks(x); ax2.set_xticklabels(labels, rotation=15, ha='right', fontsize=6.5)
    ax2.set_ylabel('ESS gain (SNF / NE-MCMC)')
    remove_title(ax1, ax2)
    fig.tight_layout(pad=0.3)
    fig.savefig(os.path.join(OUT, 'figA_phi4_vs_xy.pdf'))
    fig.savefig(os.path.join(OUT, 'figA_phi4_vs_xy.png'), dpi=300)
    print('saved figA_phi4_vs_xy')


# ----------------------------------------------------------------------
# A5. SW cluster validity vs HMC (ONE_COL)
# ----------------------------------------------------------------------
def figA_sw_validation():
    """Bar chart: HMC vs SW+HMC for <|m|> and <phi^2>; data from
    validate_sw_L16.json if present, else from a hardcoded fallback."""
    path = 'validate_sw_L16.json'
    if os.path.exists(path):
        with open(path) as f: d = json.load(f)
        rows = d['rows']
        ks = sorted(float(k) for k in rows)
        h_m = [rows[str(k)]['hmc']['value']['|m|'] for k in ks]
        h_p2 = [rows[str(k)]['hmc']['value']['<phi^2>'] for k in ks]
        s_m = [rows[str(k)]['sw_hmc']['value']['|m|'] for k in ks]
        s_p2 = [rows[str(k)]['sw_hmc']['value']['<phi^2>'] for k in ks]
        h_m_err = [rows[str(k)]['hmc']['err']['|m|'] for k in ks]
        h_p2_err = [rows[str(k)]['hmc']['err']['<phi^2>'] for k in ks]
        s_m_err = [rows[str(k)]['sw_hmc']['err']['|m|'] for k in ks]
        s_p2_err = [rows[str(k)]['sw_hmc']['err']['<phi^2>'] for k in ks]
    else:
        ks = [0.20, 0.27, 0.30]
        h_m = [0.0742, 0.7379, 2.0789]; s_m = [0.0739, 0.7624, 2.0896]
        h_p2 = [0.6033, 1.4383, 4.7535]; s_p2 = [0.6022, 1.4590, 4.7737]
        h_m_err = s_m_err = h_p2_err = s_p2_err = [0]*3

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(TWO_COL[0] * 0.6, ONE_COL[1] * 1.1))
    x = np.arange(len(ks)); w = 0.36
    ax1.bar(x - w/2, h_m, w, yerr=h_m_err, capsize=1.5,
             color=COLORS['blue'], label='HMC', edgecolor='black', linewidth=0.4)
    ax1.bar(x + w/2, s_m, w, yerr=s_m_err, capsize=1.5,
             color=COLORS['red'], label='SW + HMC', edgecolor='black', linewidth=0.4)
    ax1.set_xticks(x)
    ax1.set_xticklabels([fr'${k:.2f}$' for k in ks])
    ax1.set_xlabel(r'$\kappa$')
    ax1.set_ylabel(r'$\langle|m|\rangle$')
    ax1.legend(loc='upper left')

    ax2.bar(x - w/2, h_p2, w, yerr=h_p2_err, capsize=1.5,
             color=COLORS['blue'], label='HMC', edgecolor='black', linewidth=0.4)
    ax2.bar(x + w/2, s_p2, w, yerr=s_p2_err, capsize=1.5,
             color=COLORS['red'], label='SW + HMC', edgecolor='black', linewidth=0.4)
    ax2.set_xticks(x)
    ax2.set_xticklabels([fr'${k:.2f}$' for k in ks])
    ax2.set_xlabel(r'$\kappa$')
    ax2.set_ylabel(r'$\langle\phi^{2}\rangle$')
    ax2.legend(loc='upper left')

    remove_title(ax1, ax2)
    fig.tight_layout(pad=0.3)
    fig.savefig(os.path.join(OUT, 'figA_sw_validation.pdf'))
    fig.savefig(os.path.join(OUT, 'figA_sw_validation.png'), dpi=300)
    print(f'saved figA_sw_validation (from {path if os.path.exists(path) else "hardcoded"})')


def figA_crooks_phi4():
    """phi^4 Crooks overlap: NE-MCMC vs SNF.  Note: HMC kernel cannot
    tunnel between Z2 broken modes, so reverse work distribution is wildly
    different from forward (huge |F-R|).  This is the physics, not a bug."""
    path = 'crooks_overlap_phi4_v3_L16.npz'
    if not os.path.exists(path):
        print('skip figA_crooks_phi4'); return
    d = np.load(path, allow_pickle=True)
    cfg = d['config'][0]
    fig, axes = plt.subplots(1, 2, figsize=(TWO_COL[0] * 0.65, ONE_COL[1] * 1.1))
    for ax, WF, WR, title in [
            (axes[0], d['WF_ne'], d['WR_ne'], 'NE-MCMC (HMC)'),
            (axes[1], d['WF_snf'], d['WR_snf'], 'trained SNF (HMC)')]:
        dF_F = jarz(WF); dF_R = -jarz(WR)
        lo = min(WF.min(), -WR.max()); hi = max(WF.max(), -WR.min())
        pad = 0.05 * (hi - lo)
        bins = np.linspace(lo - pad, hi + pad, 70)
        ax.hist(WF, bins=bins, density=True, color=COLORS['blue'], alpha=0.55,
                 label=r'$P_F(W)$')
        ax.hist(-WR, bins=bins, density=True, color=COLORS['red'], alpha=0.55,
                 label=r'$P_R(-W)$')
        ax.axvline(dF_F, color=COLORS['blue'], ls='--', lw=0.6, alpha=0.8)
        ax.axvline(dF_R, color=COLORS['red'], ls='--', lw=0.6, alpha=0.8)
        ax.text(0.04, 0.97, title + '\n' + fr'$|F-R|={abs(dF_F-dF_R):.1f}$' + '\n'
                  + fr'$\sigma^2_F={WF.var():.1f}$, $\sigma^2_R={WR.var():.1f}$',
                  transform=ax.transAxes, va='top', fontsize=6.5)
        ax.set_xlabel(r'$W$ (fwd) / $-W$ (rev)')
        ax.set_ylabel(r'$P(W)$')
        ax.legend(loc='upper right', fontsize=6.5)
    remove_title(*axes)
    fig.tight_layout(pad=0.3)
    fig.savefig(os.path.join(OUT, 'figA_crooks_phi4.pdf'))
    fig.savefig(os.path.join(OUT, 'figA_crooks_phi4.png'), dpi=300)
    print('saved figA_crooks_phi4')


if __name__ == '__main__':
    figA_autocorr()
    figA_ablation()
    figA_work_distributions()
    figA_phi4_vs_xy()
    figA_sw_validation()
    figA_crooks_phi4()
