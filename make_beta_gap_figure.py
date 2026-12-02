#!/usr/bin/env python3
"""PRD-style figure: varW and ESS vs (Delta beta) at fixed L=64, n_step=64.

Demonstrates the (Delta beta)^2 V / n_step scaling of dissipation.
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


def main():
    path = 'sweep_beta_gap_L64.json'
    with open(path) as f: d = json.load(f)
    rows = d['rows']
    keys = sorted(rows, key=lambda k: float(k), reverse=False)
    gaps = np.array([rows[k]['gap'] for k in keys])
    ne_var = np.array([rows[k]['NE_varW'] for k in keys])
    snf_var = np.array([rows[k]['SNF_varW'] for k in keys])
    ne_ess = np.array([rows[k]['NE_ESS'] for k in keys])
    snf_ess = np.array([rows[k]['SNF_ESS'] for k in keys])
    gain = np.array([rows[k]['gain'] for k in keys])

    fig, axes = plt.subplots(1, 3, figsize=TWO_COL)

    # (a) var(W) vs Delta beta with quadratic reference
    ax = axes[0]
    gf = np.geomspace(gaps.min() * 0.8, gaps.max() * 1.25, 50)
    c = ne_var[0] / gaps[0] ** 2
    ax.plot(gf, c * gf ** 2, ':', color=COLORS['gray'], lw=0.7,
             label=r'$\propto(\Delta\beta)^2$')
    ax.plot(gaps, ne_var, 'o-', color=COLORS['blue'], ms=4, mfc='white',
             mew=0.7, lw=1.0, label='NE-MCMC')
    ax.plot(gaps, snf_var, 's-', color=COLORS['red'], ms=4, mfc='white',
             mew=0.7, lw=1.0, label='trained SNF')
    ax.set_xlabel(r'$\Delta\beta = \beta_{\rm tar} - \beta_0$')
    ax.set_ylabel(r'var$(W)$')
    ax.set_xscale('log'); ax.set_yscale('log')
    ax.legend()

    # (b) ESS_frac vs Delta beta
    ax = axes[1]
    ax.plot(gaps, ne_ess, 'o-', color=COLORS['blue'], ms=4, mfc='white',
             mew=0.7, lw=1.0, label='NE-MCMC')
    ax.plot(gaps, snf_ess, 's-', color=COLORS['red'], ms=4, mfc='white',
             mew=0.7, lw=1.0, label='trained SNF')
    ax.set_xlabel(r'$\Delta\beta$')
    ax.set_ylabel(r'$\mathrm{ESS}_{\rm frac}$')
    ax.set_xscale('log'); ax.set_yscale('log')
    ax.legend()

    # (c) ESS gain SNF/NE
    ax = axes[2]
    ax.plot(gaps, gain, 'D-', color=COLORS['orange'], ms=4.5, mfc='white',
             mew=0.7, lw=1.0)
    ax.axhline(1.0, color=COLORS['gray'], ls='--', lw=0.6)
    for g, gv in zip(gaps, gain):
        ax.annotate(fr'${gv:.2f}\times$', xy=(g, gv),
                     xytext=(0, 5), textcoords='offset points',
                     ha='center', fontsize=6.5)
    ax.set_xlabel(r'$\Delta\beta$')
    ax.set_ylabel(r'ESS gain (SNF / NE-MCMC)')
    ax.set_xscale('log'); ax.set_yscale('log')

    remove_title(*axes)
    fig.tight_layout(pad=0.3)
    fig.savefig(os.path.join(OUT, 'fig_beta_gap_sweep.pdf'))
    fig.savefig(os.path.join(OUT, 'fig_beta_gap_sweep.png'), dpi=300)
    print(f'saved fig_beta_gap_sweep (gaps {gaps.tolist()})')


if __name__ == '__main__':
    main()
