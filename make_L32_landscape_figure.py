#!/usr/bin/env python3
"""PRD-style figure: L=32 SNF landscape over (beta_0, Delta_beta).

Combines:
  - sweep_beta_window_L32.json     : beta_0 in [0.40, 0.60, 0.85, 1.20, 1.50] at gap=0.40
  - sweep_beta_window_L32_extra.json: beta_0 in [0.30, 0.50, 0.70] at gap=0.40
  - sweep_beta_gap_L32_highT.json  : beta_tar=0.80, gap in [0.40, 0.20, 0.10, 0.05]
  - sweep_beta_gap_L64.json        : beta_tar=1.25, gap in [0.40, 0.20, 0.10, 0.05]
  - sweep_beta_gap_L32_lowT.json   : beta_tar=1.50, gap in [...]
  - sweep_beta_gap_L32_highT_dense : beta_tar=0.80, gap in [0.30, 0.25, 0.18, 0.15]

The figure has two panels:
  (a) SNF ESS vs beta_0 at fixed gap=0.40 (window scan)
  (b) SNF ESS vs Delta_beta at three different beta_tar values (gap scan)
Plus a third panel with var(W) and gain summary.
"""
import json, os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from prd_style import apply, TWO_COL, ONE_COL, COLORS, remove_title

apply()
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'figures_prd')
os.makedirs(OUT, exist_ok=True)


def safe(p):
    if not os.path.exists(p): return None
    with open(p) as f: return json.load(f)


def main():
    # Combine the two window files
    main_w = safe('sweep_beta_window_L32.json')
    extra_w = safe('sweep_beta_window_L32_extra.json')
    rows = {}
    if main_w: rows.update(main_w['rows'])
    if extra_w: rows.update(extra_w['rows'])

    fig, axes = plt.subplots(1, 3, figsize=TWO_COL)

    # (a) Window scan: SNF ESS vs beta_0 at gap=0.40
    ax = axes[0]
    if rows:
        keys = sorted(rows, key=lambda k: float(k))
        b0s = [float(k) for k in keys]
        bts = [rows[k]['beta_tar'] for k in keys]
        ne = [rows[k]['NE_ESS'] for k in keys]
        snf = [rows[k]['SNF_ESS'] for k in keys]
        gain = [rows[k]['gain'] for k in keys]
        ax.plot(b0s, ne, 'o-', color=COLORS['blue'], ms=4, mfc='white',
                 mew=0.7, lw=1.0, label='NE-MCMC')
        ax.plot(b0s, snf, 's-', color=COLORS['red'], ms=4, mfc='white',
                 mew=0.7, lw=1.0, label='trained SNF')
        ax.axvspan(1.07, 1.17, color=COLORS['gray'], alpha=0.12,
                    label=r'$\beta_{\rm BKT}\!\sim\!1.12$')
        ax.set_xlabel(r'$\beta_0$ ($\Delta\beta=0.40$ fixed)')
        ax.set_ylabel(r'$\mathrm{ESS}_{\rm frac}$')
        ax.set_yscale('log')
        ax.legend(loc='lower right', fontsize=6.5)

    # (b) Gap scan at three beta_tar
    ax = axes[1]
    for label, color, marker, path in [
            (r'$\beta_{\rm tar}=0.80$ (high-T)', COLORS['orange'], 'o',
             'sweep_beta_gap_L32_highT.json'),
            (r'$\beta_{\rm tar}=1.25$ (BKT)', COLORS['red'], 's',
             'sweep_beta_gap_L64.json'),  # use L=64 BKT data; L=32 BKT not separately available
            (r'$\beta_{\rm tar}=1.50$ (low-T)', COLORS['blue'], '^',
             'sweep_beta_gap_L32_lowT.json'),
            (r'$\beta_{\rm tar}=0.80$ dense', COLORS['orange'], 'd',
             'sweep_beta_gap_L32_highT_dense.json')]:
        d = safe(path)
        if not d: continue
        sk = sorted(d['rows'], key=lambda k: float(d['rows'][k]['gap']))
        gaps = [d['rows'][k]['gap'] for k in sk]
        snf = [d['rows'][k]['SNF_ESS'] for k in sk]
        ax.plot(gaps, snf, marker + '-', color=color, ms=4, mfc='white',
                 mew=0.7, lw=1.0, label=label)
    ax.set_xlabel(r'$\Delta\beta$')
    ax.set_ylabel(r'SNF $\mathrm{ESS}_{\rm frac}$')
    ax.set_xscale('log'); ax.set_yscale('log')
    ax.legend(loc='lower left', fontsize=5.8)

    # (c) Gain SNF/NE for the same datasets
    ax = axes[2]
    for label, color, marker, path in [
            (r'$\beta_{\rm tar}=0.80$', COLORS['orange'], 'o',
             'sweep_beta_gap_L32_highT.json'),
            (r'$\beta_{\rm tar}=1.25$', COLORS['red'], 's',
             'sweep_beta_gap_L64.json'),
            (r'$\beta_{\rm tar}=1.50$', COLORS['blue'], '^',
             'sweep_beta_gap_L32_lowT.json')]:
        d = safe(path)
        if not d: continue
        sk = sorted(d['rows'], key=lambda k: float(d['rows'][k]['gap']))
        gaps = [d['rows'][k]['gap'] for k in sk]
        gains = [d['rows'][k]['gain'] for k in sk]
        ax.plot(gaps, gains, marker + '-', color=color, ms=4, mfc='white',
                 mew=0.7, lw=1.0, label=label)
    ax.axhline(1.0, color=COLORS['gray'], ls='--', lw=0.6)
    ax.set_xlabel(r'$\Delta\beta$')
    ax.set_ylabel('SNF / NE-MCMC ESS gain')
    ax.set_xscale('log'); ax.set_yscale('log')
    ax.legend(fontsize=6.5)

    remove_title(*axes)
    fig.tight_layout(pad=0.3)
    fig.savefig(os.path.join(OUT, 'fig_L32_landscape.pdf'))
    fig.savefig(os.path.join(OUT, 'fig_L32_landscape.png'), dpi=300)
    print(f'saved fig_L32_landscape')


if __name__ == '__main__':
    main()
