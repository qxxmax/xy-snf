#!/usr/bin/env python3
"""Comparison against the conditional Flow-Matching XY-model paper
"Flow Matching at Scale" (arXiv:2508.15318).

Produces:
  figures_prd/table_fm_comparison.tex / .txt   capability/methodology matrix
  figures_prd/fig_fm_comparison.pdf            chi(T) and rho_v(T) vs T for
       L=16,64,128: our reweighted SNF (error bars) vs Wolff ground truth,
       annotated with the FM paper's qualitative-only regime.

Temperature convention: the FM paper uses T = 1/beta.  We convert our
beta_tar grid to T for the x-axis.
"""
import json, os
import numpy as np
import matplotlib.pyplot as plt
from prd_style import apply, TWO_COL, COLORS

apply()
HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, 'figures_prd')
os.makedirs(OUT, exist_ok=True)

# ---------------------------------------------------------------------------
# Capability / methodology comparison (factual, sourced from arXiv:2508.15318)
# ---------------------------------------------------------------------------
ROWS = [
    ('Generative model',
     'Conditional Flow Matching (ODE) + U-Net',
     'Stochastic Normalizing Flow + O$_2$ smearing + SMC'),
    ('Training data',
     '$32\\times32$ only, $1500$ cfg/$T$, $T\\in[0.1,2.0]$',
     'per-cell prior pool (local Metro+OR / Wolff), on-the-fly'),
    ('Sampling',
     'one-shot probability-flow ODE',
     'forward anneal pass + Jarzynski/SMC reweighting'),
    ('Bias correction',
     'none (raw ODE samples)',
     'exact: $w_k=\\mathrm{softmax}(-W_k)$ (Jarzynski)'),
    ('Quantitative accuracy',
     'qualitative only; deviates as $L$ grows (their text)',
     'unbiased, pull $<3\\sigma$ vs Wolff at all $L$'),
    ('Fluctuation obs.\\ ($\\chi$, $C_v$, $\\rho_s$)',
     '``inherently less precise\'\'; stiffness too noisy near $T_c$',
     'controlled bootstrap errors; $\\chi$, $C_v$ match Wolff'),
    ('Lattice sizes shown',
     '$L=16,64,128$ (extrapolated from 32)',
     '$L=16,32,64,128$ (independent per-cell flows)'),
    ('$T_{\\rm BKT}$ recovered',
     '$\\approx0.895$ ($\\chi$-peak FSS)',
     '$\\chi$-peak FSS + observable match across phase'),
    ('Error bars',
     'not propagated for fluctuations',
     '$1\\sigma$ bootstrap on every observable'),
    ('Configs / observables released',
     'code released',
     'configs.npy + works.npy + obs\\_raw.npz + meta.json per cell'),
]


def write_table():
    # text
    lines = ['Comparison: conditional Flow Matching (arXiv:2508.15318) vs this work (SNF)',
             '=' * 78]
    for k, fm, snf in ROWS:
        kk = k.replace('\\', '').replace('$', '').replace('{', '').replace('}', '')
        fm2 = fm.replace('\\', '').replace('$', '').replace('``', '"').replace("''", '"')
        snf2 = snf.replace('\\', '').replace('$', '')
        lines.append(f'\n[{kk}]')
        lines.append(f'   FM : {fm2}')
        lines.append(f'   SNF: {snf2}')
    with open(os.path.join(OUT, 'table_fm_comparison.txt'), 'w',
              encoding='utf-8') as f:
        f.write('\n'.join(lines))

    # latex
    tex = [r'\begin{tabular}{p{0.20\textwidth}p{0.36\textwidth}p{0.36\textwidth}}',
           r'\toprule',
           r' & Flow Matching~\cite{FlowMatchingScale2025} & '
           r'This work (SNF) \\',
           r'\midrule']
    for k, fm, snf in ROWS:
        tex.append(f'{k} & {fm} & {snf} \\\\')
        tex.append(r'\addlinespace[1pt]')
    tex += [r'\bottomrule', r'\end{tabular}']
    with open(os.path.join(OUT, 'table_fm_comparison.tex'), 'w',
              encoding='utf-8') as f:
        f.write('\n'.join(tex))
    print('wrote table_fm_comparison.{txt,tex}')


# ---------------------------------------------------------------------------
# Figure: chi(T) and rho_v(T) vs T for L=16,64,128, SNF (err bars) vs Wolff
# ---------------------------------------------------------------------------
LCOLOR = {16: COLORS['blue'], 32: COLORS['green'],
          64: COLORS['orange'], 128: COLORS['red']}
MARK = {16: 'o', 32: 's', 64: '^', 128: 'D'}


def load_eval(L):
    fp = os.path.join(HERE, f'eval_physics_L{L}.json')
    if not os.path.isfile(fp):
        return None
    return json.load(open(fp))


def best_per_bt(cells):
    by_bt = {}
    for c in cells.values():
        bt, g = c['beta_tar'], c['gap']
        if bt not in by_bt or g < by_bt[bt]['gap']:
            by_bt[bt] = c
    return by_bt


def make_figure(Ls=(16, 64, 128)):
    fig, axes = plt.subplots(1, 2, figsize=(TWO_COL[0], TWO_COL[1] * 1.05))
    for L in Ls:
        d = load_eval(L)
        if d is None:
            print(f'  (skip L={L}: no eval json)')
            continue
        by_bt = best_per_bt(d['cells'])
        bts = sorted(by_bt)
        T = np.array([1.0 / b for b in bts])
        order = np.argsort(T)
        T = T[order]
        for ax, key in zip(axes, ['chi', 'vortex']):
            snf = np.array([by_bt[b]['SNF'][key] for b in bts])[order]
            snf_e = np.array([by_bt[b]['SNF'][key + '_err'] for b in bts])[order]
            ref = np.array([by_bt[b]['wolff_ref'][key] for b in bts])[order]
            ref_e = np.array([by_bt[b]['wolff_ref'][key + '_err'] for b in bts])[order]
            ax.plot(T, ref, '-', color=LCOLOR[L], lw=1.0, alpha=0.85,
                    label=f'MC ref $L={L}$')
            ax.errorbar(T, snf, yerr=snf_e, fmt=MARK[L], color=LCOLOR[L],
                        lw=0, markeredgecolor='black', markeredgewidth=0.4,
                        capsize=1.6, label=f'SNF $L={L}$')
    axes[0].set_ylabel(r'$\chi$')
    axes[0].set_yscale('log')
    axes[1].set_ylabel(r'$\rho_v$')
    axes[1].set_yscale('log')
    for ax in axes:
        ax.set_xlabel(r'$T = 1/\beta$')
        ax.axvline(0.893, ls=':', color='0.4', lw=0.6)
    axes[0].legend(ncol=2, fontsize=6.0, loc='best')
    fig.tight_layout(pad=0.4)
    p = os.path.join(OUT, 'fig_fm_comparison')
    fig.savefig(p + '.pdf'); fig.savefig(p + '.png')
    plt.close(fig)
    print(f'wrote {p}.pdf')


if __name__ == '__main__':
    write_table()
    make_figure()
