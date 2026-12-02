#!/usr/bin/env python3
"""Regenerate ALL XY-model figures in PRD style: no titles, serif font,
correct column widths, tight axes.  Each figure saves to figures_prd/.

Figures produced (single-column unless noted):
  fig_span.pdf            - 6-panel: observables vs beta for L=16,32,64,128,256
                            (two-column wide)
  fig_bkt_scaling.pdf     - chi_peak ~ L^{1.75}, T*(L) extrapolation
  fig_uwerr.pdf           - per-observable tau_int and N_eff vs beta
  fig_autocorr_local_vs_wolff.pdf
  fig_crooks_evolution.pdf  - 3 SNF versions, P_F and P_R
  fig_kernel_training.pdf - ESS vs era for local/wolff/weak kernels
  fig_components_ablation.pdf - 2x2x2 cell bar chart (XY)
"""
import os, json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from prd_style import (apply, ONE_COL, ONE_COL_SQUARE, TWO_COL, TWO_COL_TALL,
                        TWO_COL_2X2, COLORS, remove_title)

apply()
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'figures_prd')
os.makedirs(OUT, exist_ok=True)

HMC_PATHS = {
    16: r'd:\thermocode\thermosampling\xy_nhmc\xy_mc_reference_L16.json',
    64: r'd:\thermocode\thermosampling\xy_nhmc\xy_mc_reference_L64.json',
}


def jarz(W):
    Wm = W.mean()
    return -np.log(np.mean(np.exp(-(W - Wm)))) + Wm


# ----------------------------------------------------------------------
# Fig 1: SMC span across full beta range, multiple L (TWO_COL)
# ----------------------------------------------------------------------
def fig_span():
    # Panel order matches the 6-panel layout: top row intensive observables,
    # bottom row fluctuation observables + the SMC effective sample size.
    PANELS = [('energy', r'$E/V$',                 False),
               ('mag',    r'$\langle |m|\rangle$', False),
               ('vortex', r'$\rho_v$',             False),
               ('chi',    r'$\chi$',               False),
               ('cv',     r'$C_v$',                False),
               ('ess_frac', r'SMC ESS',            True)]
    BETA_BKT = 1.1199
    # L=256 omitted: span-SMC from a disordered prior does not fully order a
    # 256^2 lattice in the QLRO phase, biasing |m| and chi low (E/V, rho_v are
    # fine).  L=8..128 are quantitatively reliable.
    Ls = [8, 16, 32, 64, 128]
    paths = [(L, f'span_smc_L{L}.json') for L in Ls
              if os.path.exists(f'span_smc_L{L}.json')]

    fig, axes = plt.subplots(2, 3, figsize=TWO_COL_2X2)
    axes = axes.flatten()
    palette = [COLORS['sky'], COLORS['blue'], COLORS['orange'],
                COLORS['green'], COLORS['pink'], COLORS['red']]

    # pre-load curves once
    curves = {}
    for L, path in paths:
        with open(path) as f:
            d = json.load(f)
        c = d['curve']
        betas = np.array(sorted(float(b) for b in c))
        def col(b, key):
            rec = c.get(f'{b:.6f}', c.get(str(b), {}))
            return rec.get(key, np.nan)
        curves[L] = (betas, c)

    for ax_i, (key, lbl, is_ess) in enumerate(PANELS):
        ax = axes[ax_i]
        for j, (L, _) in enumerate(paths):
            colr = palette[j % len(palette)]
            betas, c = curves[L]
            ys = np.array([c.get(f'{b:.6f}', c.get(str(b), {})).get(key, np.nan)
                            for b in betas])
            err = np.array([c.get(f'{b:.6f}', c.get(str(b), {})).get(key + '_err', 0.0)
                             for b in betas])
            ax.plot(betas, ys, '-', color=colr, lw=0.9, label=fr'$L={L}$')
            if (err > 0).any() and not is_ess:
                ax.fill_between(betas, ys - err, ys + err, color=colr,
                                 alpha=0.18, linewidth=0)
        ax.axvline(BETA_BKT, color=COLORS['gray'], ls=':', lw=0.6, alpha=0.8)
        ax.set_xlabel(r'$\beta$')
        ax.set_ylabel(lbl)
        if is_ess:
            ax.set_ylim(0.0, 1.05)
        if ax_i == 1:
            ax.legend(loc='lower right', ncol=2, fontsize=6.0,
                       handletextpad=0.3, columnspacing=0.6)
    remove_title(*axes)
    fig.tight_layout(pad=0.4)
    fig.savefig(os.path.join(OUT, 'fig_span.pdf'))
    fig.savefig(os.path.join(OUT, 'fig_span.png'), dpi=300)
    print('saved fig_span (PDF and PNG)')


# ----------------------------------------------------------------------
# Fig 2: BKT chi_peak scaling + T*(L) extrapolation (ONE_COL with 2 subplots side-by-side)
# ----------------------------------------------------------------------
def fig_bkt_scaling():
    files = [('span_smc_L16.json', 16), ('span_smc_L32.json', 32),
              ('span_smc_L64.json', 64), ('span_smc_L128.json', 128)]
    Ls, bstar, chip, chie = [], [], [], []
    for path, L in files:
        if not os.path.exists(path): continue
        with open(path) as f: d = json.load(f)
        c = d['curve']
        betas = np.array(sorted(float(b) for b in c))
        chi = np.array([c[f'{b:.6f}'].get('chi') if f'{b:.6f}' in c
                         else c[str(b)].get('chi') for b in betas])
        cerr = np.array([c.get(f'{b:.6f}', c.get(str(b), {})).get('chi_err', 0.0)
                          for b in betas])
        chis = np.convolve(chi, np.ones(5)/5, mode='same')
        i = int(np.argmax(chis))
        Ls.append(L); bstar.append(float(betas[i])); chip.append(float(chi[i]))
        chie.append(float(cerr[i]))
    Ls = np.array(Ls, float); bstar = np.array(bstar)
    chip = np.array(chip); chie = np.array(chie); Tstar = 1.0 / bstar

    # Fit chi_peak ~ L^(2-eta)
    lnL = np.log(Ls); lnchi = np.log(chip)
    w = 1.0 / (chie / chip) ** 2
    A = np.vstack([lnL, np.ones_like(lnL)]).T
    W = np.diag(w)
    coef = np.linalg.solve(A.T @ W @ A, A.T @ W @ lnchi)
    slope, inter = coef
    eta = 2.0 - slope

    # Fit T*(L) = T_BKT + a/(ln L)^2
    x = 1.0 / lnL ** 2
    pT = np.polyfit(x, Tstar, 1)
    T_bkt = pT[1]; beta_bkt = 1.0 / T_bkt

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(TWO_COL[0] * 0.72, ONE_COL[1] * 1.1))
    # (a) chi_peak vs L
    Lf = np.geomspace(Ls.min() * 0.8, Ls.max() * 1.25, 50)
    ax1.plot(Lf, np.exp(inter) * Lf ** slope, '-', color=COLORS['blue'],
              lw=0.9, label=fr'fit $L^{{2-\eta}}$, $\eta={eta:.2f}$')
    ax1.plot(Lf, np.exp(inter) * Lf ** 1.75, '--', color=COLORS['gray'],
              lw=0.7, label=r'$L^{7/4}$ (BKT)')
    ax1.errorbar(Ls, chip, yerr=chie, fmt='o', color=COLORS['red'],
                  ms=3.8, capsize=2, label='SNF/SMC', mew=0.7, lw=0.7,
                  mfc='white', zorder=10)
    ax1.set_xscale('log'); ax1.set_yscale('log')
    ax1.set_xlabel(r'$L$')
    ax1.set_ylabel(r'$\chi_{\rm peak}$')
    ax1.legend(loc='upper left', fontsize=6.5)

    # (b) T*(L) extrapolation
    xf = np.linspace(0, x.max() * 1.15, 50)
    ax2.plot(xf, pT[0] * xf + pT[1], '-', color=COLORS['blue'], lw=0.9,
              label=fr'fit, $T_{{\rm BKT}}={T_bkt:.3f}$')
    ax2.axhline(0.893, color=COLORS['gray'], ls='--', lw=0.7,
                 label=r'lit. $T_{\rm BKT}=0.893$')
    ax2.errorbar(x, Tstar, yerr=0, fmt='o', color=COLORS['red'],
                  ms=3.8, mfc='white', mew=0.7, label=r'$T^{*}(L)$',
                  zorder=10)
    ax2.set_xlabel(r'$1/(\ln L)^2$')
    ax2.set_ylabel(r'$T^{*}(L)$')
    ax2.set_xlim(left=0)
    ax2.legend(loc='upper left', fontsize=6.5)

    remove_title(ax1, ax2)
    fig.tight_layout(pad=0.3)
    fig.savefig(os.path.join(OUT, 'fig_bkt_scaling.pdf'))
    fig.savefig(os.path.join(OUT, 'fig_bkt_scaling.png'), dpi=300)
    print(f'saved fig_bkt_scaling  (eta={eta:.3f}, T_BKT={T_bkt:.3f})')


# ----------------------------------------------------------------------
# Fig 3: UWerr tau_int + N_eff vs beta (ONE_COL wide, 2 panels)
# ----------------------------------------------------------------------
def fig_uwerr():
    path = 'uwerr_demo_local_L32.json'
    if not os.path.exists(path):
        print('skip fig_uwerr: missing data'); return
    with open(path) as f: d = json.load(f)
    rows = d['rows']
    betas = sorted(float(b) for b in rows)
    OBS = [('mag_abs', r'$|m|$', COLORS['blue']),
            ('energy_density', r'$E/V$', COLORS['orange']),
            ('chi', r'$\chi$', COLORS['red']),
            ('cv', r'$C_v$', COLORS['pink']),
            ('vortex', r'$\rho_v$', COLORS['green']),
            ('binder', r'$U_4$', COLORS['sky'])]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(TWO_COL[0] * 0.72, ONE_COL[1] * 1.0))
    for key, lbl, col in OBS:
        ts = [rows[str(b)][key]['tau_int'] for b in betas]
        es = [rows[str(b)][key]['dtau_int'] for b in betas]
        ax1.errorbar(betas, ts, yerr=es, fmt='o-', color=col, ms=2.8,
                      capsize=2, lw=0.8, label=lbl, mfc='white', mew=0.6)
    ax1.axvline(1.12, color=COLORS['gray'], ls=':', lw=0.6, alpha=0.7)
    ax1.set_xlabel(r'$\beta$'); ax1.set_ylabel(r'$\tau_{\rm int}$ [sweeps]')
    ax1.set_yscale('log')
    ax1.legend(ncol=2, loc='upper left', columnspacing=0.8, handletextpad=0.3,
                fontsize=6.2)

    for key, lbl, col in OBS:
        ne = [rows[str(b)][key]['N_eff'] for b in betas]
        ax2.plot(betas, ne, 'o-', color=col, ms=2.8, lw=0.8, mfc='white',
                  mew=0.6, label=lbl)
    raw_N = rows[str(betas[0])]['mag_abs']['N']
    ax2.axhline(raw_N, color=COLORS['gray'], ls='--', lw=0.7,
                 label=fr'$N={int(raw_N)}$')
    ax2.axvline(1.12, color=COLORS['gray'], ls=':', lw=0.6, alpha=0.7)
    ax2.set_xlabel(r'$\beta$'); ax2.set_ylabel(r'$N_{\rm eff}$')
    ax2.set_yscale('log')
    ax2.legend(ncol=2, loc='lower right', fontsize=6.2,
                columnspacing=0.8, handletextpad=0.3)

    remove_title(ax1, ax2)
    fig.tight_layout(pad=0.3)
    fig.savefig(os.path.join(OUT, 'fig_uwerr.pdf'))
    fig.savefig(os.path.join(OUT, 'fig_uwerr.png'), dpi=300)
    print('saved fig_uwerr')


# ----------------------------------------------------------------------
# Fig 4: Local vs Wolff autocorrelation (TWO_COL wide, 3 panels)
# ----------------------------------------------------------------------
def fig_autocorr():
    path = 'autocorr_L32.json'
    if not os.path.exists(path):
        print('skip fig_autocorr: missing data'); return
    with open(path) as f: d = json.load(f)
    L = d['L']; rows = d['rows']
    betas = sorted(float(b) for b in rows)
    fig, axes = plt.subplots(1, 3, figsize=(TWO_COL_WIDTH(), ONE_COL[1]*0.95))
    for ax, (obs, lbl) in zip(axes[:2], [('mag', r'$\tau_{\rm int}(|m|)$'),
                                             ('energy', r'$\tau_{\rm int}(E)$')]):
        lt = [rows[str(b)]['local']['tau'][obs]['tau'] for b in betas]
        le = [rows[str(b)]['local']['tau'][obs]['tau_err'] for b in betas]
        wt = [rows[str(b)]['wolff']['tau'][obs]['tau'] for b in betas]
        we = [rows[str(b)]['wolff']['tau'][obs]['tau_err'] for b in betas]
        ax.errorbar(betas, lt, yerr=le, fmt='o-', color=COLORS['blue'], ms=3.2,
                     lw=0.8, capsize=2, label='Local (Metro+OR)', mfc='white', mew=0.6)
        ax.errorbar(betas, wt, yerr=we, fmt='s-', color=COLORS['red'], ms=3.2,
                     lw=0.8, capsize=2, label='Wolff cluster', mfc='white', mew=0.6)
        ax.axvline(1.12, color=COLORS['gray'], ls=':', lw=0.6, alpha=0.7)
        ax.set_xlabel(r'$\beta$'); ax.set_ylabel(lbl + ' [sweeps]')
        ax.set_yscale('log')
        if obs == 'mag': ax.legend(loc='upper left')
    # cost / indep sample
    ax = axes[2]
    lcost = np.array([rows[str(b)]['local']['elapsed_s']
                       / rows[str(b)]['local']['n_sweep'] for b in betas])
    wcost = np.array([rows[str(b)]['wolff']['elapsed_s']
                       / rows[str(b)]['wolff']['n_sweep'] for b in betas])
    lt = np.array([rows[str(b)]['local']['tau']['mag']['tau'] for b in betas])
    wt = np.array([rows[str(b)]['wolff']['tau']['mag']['tau'] for b in betas])
    ax.plot(betas, 2 * lt * lcost, 'o-', color=COLORS['blue'], ms=3.2, lw=0.8,
             mfc='white', mew=0.6, label='Local')
    ax.plot(betas, 2 * wt * wcost, 's-', color=COLORS['red'], ms=3.2, lw=0.8,
             mfc='white', mew=0.6, label='Wolff')
    ax.axvline(1.12, color=COLORS['gray'], ls=':', lw=0.6, alpha=0.7)
    ax.set_xlabel(r'$\beta$')
    ax.set_ylabel(r'cost per indep. $|m|$ [s]')
    ax.set_yscale('log')
    ax.legend()
    remove_title(*axes)
    fig.tight_layout(pad=0.3)
    fig.savefig(os.path.join(OUT, 'fig_autocorr.pdf'))
    fig.savefig(os.path.join(OUT, 'fig_autocorr.png'), dpi=300)
    print('saved fig_autocorr')


def TWO_COL_WIDTH():
    return TWO_COL[0]


# ----------------------------------------------------------------------
# Fig 5: Crooks overlap evolution (TWO_COL wide, 3 panels)
# ----------------------------------------------------------------------
def fig_crooks_evolution():
    files = [('crooks_overlap_L16.npz', r'(a) overtrained SNF (no fix)'),
              ('crooks_overlap_v3_L16.npz', r'(b) trained SNF, local kernel'),
              ('crooks_overlap_v3_wolff_L16.npz', r'(c) trained SNF, Wolff kernel')]
    items = [(p, t) for p, t in files if os.path.exists(p)]
    fig, axes = plt.subplots(1, len(items), figsize=(TWO_COL[0], ONE_COL[1] * 1.05))
    if len(items) == 1: axes = [axes]
    for ax, (path, lbl) in zip(axes, items):
        d = np.load(path, allow_pickle=True)
        WF, WR = d['WF_snf'], d['WR_snf']
        dF_F = jarz(WF); dF_R = -jarz(WR)
        lo = min(WF.min(), -WR.max()); hi = max(WF.max(), -WR.min())
        pad = 0.07 * (hi - lo)
        bins = np.linspace(lo - pad, hi + pad, 60)
        ax.hist(WF, bins=bins, density=True, color=COLORS['blue'],
                 alpha=0.55, label=fr'$P_F(W)$')
        ax.hist(-WR, bins=bins, density=True, color=COLORS['red'],
                 alpha=0.55, label=fr'$P_R(-W)$')
        ax.axvline(dF_F, color=COLORS['blue'], ls='--', lw=0.6, alpha=0.8)
        ax.axvline(dF_R, color=COLORS['red'], ls='--', lw=0.6, alpha=0.8)
        ax.text(0.04, 0.97, lbl + '\n' + fr'$|F-R|={abs(dF_F-dF_R):.2f}$' +
                  '\n' + fr'$\sigma_F^2={WF.var():.2f}$, $\sigma_R^2={WR.var():.2f}$',
                  transform=ax.transAxes, va='top', fontsize=6.5)
        ax.set_xlabel(r'$W$ (forward) / $-W$ (reverse)')
        ax.set_ylabel(r'$P(W)$')
        ax.legend(loc='upper right', fontsize=6.5)
    remove_title(*axes)
    fig.tight_layout(pad=0.3)
    fig.savefig(os.path.join(OUT, 'fig_crooks_evolution.pdf'))
    fig.savefig(os.path.join(OUT, 'fig_crooks_evolution.png'), dpi=300)
    print('saved fig_crooks_evolution')


# ----------------------------------------------------------------------
# Fig 6: Kernel training ESS vs era (ONE_COL)
# ----------------------------------------------------------------------
def fig_kernel_training():
    path = 'train_cluster_vs_local_L16_ns64_v3.json'
    if not os.path.exists(path):
        print('skip fig_kernel_training: missing data'); return
    with open(path) as f: d = json.load(f)
    runs = d['runs']
    fig, ax = plt.subplots(figsize=ONE_COL)
    cmap = {'local': COLORS['blue'], 'wolff': COLORS['red'],
             'weak': COLORS['green']}
    label_map = {'local': 'Local Metro+OR', 'wolff': 'Wolff cluster',
                  'weak': 'Local (no OR)'}
    for name, r in runs.items():
        h = r['history']
        if not h.get('era'): continue
        ess = np.array(h['ESS'])
        era = np.array(h['era'])
        mask = np.isfinite(ess)
        best = np.maximum.accumulate(np.where(mask, ess, -1))
        col = cmap.get(name, COLORS['gray'])
        ax.plot(era, best, '-', color=col, lw=1.0,
                 label=label_map.get(name, name) +
                 fr' (best ESS$={r.get("best_ESS", float("nan")):.3f}$)')
        ax.plot(era[mask], ess[mask], 'o', color=col, ms=1.6, alpha=0.30,
                 mew=0)
    ax.set_xlabel('training era')
    ax.set_ylabel(r'$\mathrm{ESS}_{\rm frac}$')
    ax.set_ylim(0, max(0.5, ax.get_ylim()[1]))
    ax.legend(loc='center right')
    remove_title(ax)
    fig.tight_layout(pad=0.3)
    fig.savefig(os.path.join(OUT, 'fig_kernel_training.pdf'))
    fig.savefig(os.path.join(OUT, 'fig_kernel_training.png'), dpi=300)
    print('saved fig_kernel_training')


# ----------------------------------------------------------------------
# Fig 7: 2x2x2 component ablation (TWO_COL, 3 panels)
# ----------------------------------------------------------------------
def fig_components_ablation():
    path = 'ablation_components_L16.json'
    if not os.path.exists(path):
        print('skip fig_components_ablation: missing'); return
    with open(path) as f: d = json.load(f)
    cells = d['cells']
    names, ess, ess_err, eta, pull = [], [], [], [], []
    for prior in ['local', 'wolff']:
        for snf in [False, True]:
            for res in [False, True]:
                for c in cells:
                    if c['prior'] == prior and c['snf'] == snf and c['resample'] == res:
                        names.append(c['name'])
                        ess.append(c['ess_frac']); ess_err.append(c['ess_frac_err'])
                        eta.append(c['eta_eff']); pull.append(c['maxpull'])
                        break
    colors_bar = [COLORS['blue'] if 'local' in n else COLORS['red'] for n in names]
    hatches = ['' if 'NE' in n else '//' for n in names]
    fig, axes = plt.subplots(1, 3, figsize=(TWO_COL[0], TWO_COL[0] * 0.32))
    x = np.arange(len(names))
    # very short names (LN/LS/WN/WS + AIS/SMC)
    def short_name(n):
        p = 'L' if 'local' in n else 'W'
        m = 'NE' if 'NE' in n else 'SNF'
        r = 'SMC' if 'SMC' in n else 'AIS'
        return fr'${p}\!+\!{{\rm {m}}}\!+\!{{\rm {r}}}$'
    short = [short_name(n) for n in names]
    for ax, vals, errs, ylabel, ylog, hline in [
            (axes[0], ess, ess_err, r'$\mathrm{ESS}_{\rm frac}$', True, None),
            (axes[1], eta, None, r'$\eta_{\rm eff}$ [s$^{-1}$]', True, None),
            (axes[2], pull, None, r'pull vs ref [$\sigma$]', False, 2.0)]:
        bars = ax.bar(x, vals, yerr=errs, capsize=1.5,
                       color=colors_bar, edgecolor='black', linewidth=0.5)
        for b, h in zip(bars, hatches):
            b.set_hatch(h)
        ax.set_xticks(x)
        ax.set_xticklabels(short, rotation=40, ha='right', fontsize=6.0)
        ax.set_ylabel(ylabel)
        if ylog: ax.set_yscale('log')
        if hline is not None:
            ax.axhline(hline, color=COLORS['gray'], ls='--', lw=0.6)
    remove_title(*axes)
    fig.tight_layout(pad=0.3)
    fig.savefig(os.path.join(OUT, 'fig_components_ablation.pdf'))
    fig.savefig(os.path.join(OUT, 'fig_components_ablation.png'), dpi=300)
    print('saved fig_components_ablation')


def fig_kernel_training_scaling():
    """Compare trained-SNF ESS at L=16 vs L=32 to show scaling."""
    paths = [('train_cluster_vs_local_L16_ns64_v3.json', 16),
              ('train_cluster_vs_local_L32_ns64_v3.json', 32)]
    fig, ax = plt.subplots(figsize=ONE_COL)
    cmap_kernel = {'local': (COLORS['blue'], '-'),
                    'wolff': (COLORS['red'], '-')}
    Ls_have = []
    data = {}
    for path, L in paths:
        if not os.path.exists(path): continue
        with open(path) as f: d = json.load(f)
        Ls_have.append(L)
        for name, r in d['runs'].items():
            h = r.get('history', {})
            era = np.array(h.get('era', []))
            ess = np.array(h.get('ESS', []))
            if len(era) == 0: continue
            mask = np.isfinite(ess)
            best = np.maximum.accumulate(np.where(mask, ess, -1))
            data.setdefault(L, {})[name] = {'era': era, 'ess': ess, 'best': best,
                                              'best_ESS': r.get('best_ESS', float('nan'))}
    if not data:
        print('skip fig_kernel_training_scaling'); return
    style = {16: '-', 32: '--'}
    for L in sorted(data.keys()):
        for kname, rec in data[L].items():
            col, _ = cmap_kernel.get(kname, (COLORS['gray'], '-'))
            ls = style[L]
            ax.plot(rec['era'], rec['best'], color=col, ls=ls, lw=1.0,
                     label=fr'$L={L}$, {kname} (best$={rec["best_ESS"]:.3f}$)')
    ax.set_xlabel('training era')
    ax.set_ylabel(r'$\mathrm{ESS}_{\rm frac}$')
    ax.legend(loc='upper left', fontsize=6.5)
    ax.set_ylim(bottom=0)
    remove_title(ax)
    fig.tight_layout(pad=0.3)
    fig.savefig(os.path.join(OUT, 'fig_kernel_training_scaling.pdf'))
    fig.savefig(os.path.join(OUT, 'fig_kernel_training_scaling.png'), dpi=300)
    print('saved fig_kernel_training_scaling')


if __name__ == '__main__':
    fig_span()
    fig_bkt_scaling()
    fig_uwerr()
    fig_autocorr()
    fig_crooks_evolution()
    fig_kernel_training()
    fig_kernel_training_scaling()
    fig_components_ablation()
