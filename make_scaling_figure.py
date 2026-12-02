#!/usr/bin/env python3
"""Plot ESS-frac and var(W) vs L for NE-MCMC and trained SNF at fixed
n_step=64.  Eval data from eval_L{L}_v3.json."""
import json, os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from prd_style import apply, TWO_COL, ONE_COL, COLORS, remove_title

apply()
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'figures_prd')
os.makedirs(OUT, exist_ok=True)


def load_evals(suffix=''):
    Ls = []; ne_ess = []; snf_ess = []; ne_var = []; snf_var = []; gains = []
    for L in [16, 32, 64, 96, 128, 256]:
        path = f'eval_L{L}{suffix}_v3.json'
        if not os.path.exists(path): continue
        with open(path) as f: d = json.load(f)
        Ls.append(L)
        ne_ess.append(d['NE']['ESS_frac'])
        snf_ess.append(d['SNF']['ESS_frac'])
        ne_var.append(d['NE']['W_var'])
        snf_var.append(d['SNF']['W_var'])
        gains.append(d['ESS_gain'])
    return (np.array(Ls), np.array(ne_ess), np.array(snf_ess),
            np.array(ne_var), np.array(snf_var), np.array(gains))


def main():
    Ls, ne_ess, snf_ess, ne_var, snf_var, gains = load_evals('')
    # also load doubled n_step where available
    Ls2, ne_ess2, snf_ess2, ne_var2, snf_var2, gains2 = load_evals('_ns128')
    # also load quadrupled n_step where available (only L=128 has ns=256)
    Ls4, ne_ess4, snf_ess4, ne_var4, snf_var4, gains4 = load_evals('_ns256')

    fig, axes = plt.subplots(1, 3, figsize=TWO_COL)

    # (a) ESS_frac vs L (log-y)
    ax = axes[0]
    ax.plot(Ls, ne_ess, 'o-', color=COLORS['blue'], ms=3.5, mfc='white',
             mew=0.7, lw=1.0, label=r'NE-MCMC, $n_s=64$')
    ax.plot(Ls, snf_ess, 's-', color=COLORS['red'], ms=3.5, mfc='white',
             mew=0.7, lw=1.0, label=r'SNF, $n_s=64$')
    if len(Ls2) > 0:
        ax.plot(Ls2, ne_ess2, 'o--', color=COLORS['blue'], ms=3.5,
                 mfc=COLORS['blue'], mew=0.7, lw=1.0,
                 label=r'NE-MCMC, $n_s=128$')
        ax.plot(Ls2, snf_ess2, 's--', color=COLORS['red'], ms=3.5,
                 mfc=COLORS['red'], mew=0.7, lw=1.0,
                 label=r'SNF, $n_s=128$')
    if len(Ls4) > 0:
        ax.plot(Ls4, ne_ess4, 'o:', color=COLORS['blue'], ms=4.5,
                 mfc=COLORS['blue'], mew=0.7, lw=1.0,
                 label=r'NE-MCMC, $n_s=256$')
        ax.plot(Ls4, snf_ess4, 's:', color=COLORS['red'], ms=4.5,
                 mfc=COLORS['red'], mew=0.7, lw=1.0,
                 label=r'SNF, $n_s=256$')
    ax.set_xlabel(r'$L$'); ax.set_ylabel(r'$\mathrm{ESS}_{\rm frac}$')
    ax.set_xscale('log'); ax.set_yscale('log')
    ax.legend(fontsize=5.6, ncol=2, handletextpad=0.3, columnspacing=0.6)

    # (b) var(W) vs V (with linear-in-V reference)
    ax = axes[1]
    V = Ls ** 2
    ax.plot(V, ne_var, 'o-', color=COLORS['blue'], ms=3.5, mfc='white',
             mew=0.7, lw=1.0, label=r'NE-MCMC, $n_s=64$')
    ax.plot(V, snf_var, 's-', color=COLORS['red'], ms=3.5, mfc='white',
             mew=0.7, lw=1.0, label=r'SNF, $n_s=64$')
    if len(Ls2) > 0:
        V2 = Ls2 ** 2
        ax.plot(V2, ne_var2, 'o--', color=COLORS['blue'], ms=3.5,
                 mfc=COLORS['blue'], mew=0.7, lw=1.0,
                 label=r'NE-MCMC, $n_s=128$')
        ax.plot(V2, snf_var2, 's--', color=COLORS['red'], ms=3.5,
                 mfc=COLORS['red'], mew=0.7, lw=1.0,
                 label=r'SNF, $n_s=128$')
    if len(Ls4) > 0:
        V4 = Ls4 ** 2
        ax.plot(V4, ne_var4, 'o:', color=COLORS['blue'], ms=4.5,
                 mfc=COLORS['blue'], mew=0.7, lw=1.0,
                 label=r'NE-MCMC, $n_s=256$')
        ax.plot(V4, snf_var4, 's:', color=COLORS['red'], ms=4.5,
                 mfc=COLORS['red'], mew=0.7, lw=1.0,
                 label=r'SNF, $n_s=256$')
    Vf = np.geomspace(V.min() * 0.8, V.max() * 1.25, 50)
    c_ne = ne_var[0] / V[0]
    ax.plot(Vf, c_ne * Vf, ':', color=COLORS['gray'], lw=0.7,
             label=r'$\propto V$')
    ax.set_xlabel(r'$V = L^2$'); ax.set_ylabel(r'var$(W)$')
    ax.set_xscale('log'); ax.set_yscale('log')
    ax.legend(fontsize=5.6, ncol=2, handletextpad=0.3, columnspacing=0.6)

    # (c) ESS gain (SNF/NE) vs L
    ax = axes[2]
    ax.plot(Ls, gains, 'D-', color=COLORS['orange'], ms=4, mfc='white',
             mew=0.7, lw=1.0, label=r'$n_s=64$')
    if len(Ls2) > 0:
        ax.plot(Ls2, gains2, 'D--', color=COLORS['orange'], ms=4,
                 mfc=COLORS['orange'], mew=0.7, lw=1.0,
                 label=r'$n_s=128$')
    ax.axhline(1.0, color=COLORS['gray'], ls='--', lw=0.6)
    for L, g in zip(Ls, gains):
        ax.annotate(fr'${g:.1f}\times$', xy=(L, g),
                     xytext=(0, 5), textcoords='offset points',
                     ha='center', fontsize=6.0)
    ax.set_xlabel(r'$L$')
    ax.set_ylabel(r'ESS gain (SNF / NE-MCMC)')
    ax.set_xscale('log')
    ax.set_yscale('log')
    ax.legend()

    remove_title(*axes)
    fig.tight_layout(pad=0.3)
    fig.savefig(os.path.join(OUT, 'fig_scaling_L.pdf'))
    fig.savefig(os.path.join(OUT, 'fig_scaling_L.png'), dpi=300)
    print(f'saved fig_scaling_L (sizes {Ls.tolist()})')


if __name__ == '__main__':
    main()
