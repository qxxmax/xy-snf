#!/usr/bin/env python3
"""Three-way cross-check figure + table:
   their MC (FM-paper GPU code, arXiv:2508.15318) vs our MC vs our O2-SNF.

For the highest-ESS SNF cell at each L, plot the ratio X/X_theirMC for our SNF
and our MC; all observables should sit on 1.  Also write a LaTeX table.
"""
import json, os
import numpy as np
import matplotlib.pyplot as plt
from prd_style import apply, ONE_COL, COLORS

apply()
HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, 'figures_prd')

OBS = ['energy', 'mag', 'chi', 'cv', 'vortex']
OBSLAB = {'energy': r'$E/V$', 'mag': r'$\langle|m|\rangle$', 'chi': r'$\chi$',
          'cv': r'$C_v$', 'vortex': r'$\rho_v$'}
LS = [16, 32, 64, 128]
LCOLOR = {16: COLORS['blue'], 32: COLORS['green'], 64: COLORS['orange'],
          128: COLORS['red']}


def load_their():
    their = {}
    for fn in ['their_mc_L16_64.json', 'their_mc_L128.json',
               'their_mc_L64_fair.json', 'their_mc_L128_fair.json']:
        p = os.path.join(HERE, fn)
        if os.path.exists(p):
            their.update(json.load(open(p)))
    return their


def best_cell(L):
    d = json.load(open(os.path.join(HERE, f'eval_physics_L{L}.json')))
    return max(d['cells'].values(), key=lambda c: c['SNF']['ESS_frac'])


def make_fig():
    their = load_their()
    fig, ax = plt.subplots(figsize=(ONE_COL[0], ONE_COL[1] * 1.02))
    x = np.arange(len(OBS))
    ax.axhspan(0.95, 1.05, color='0.88', alpha=0.7, lw=0)
    ax.axhline(1.0, color='0.4', lw=0.6)
    for L in LS:
        c = best_cell(L)
        tm = their[str(L)][f"{c['beta_tar']:.2f}"]
        dx = (LS.index(L) - 1.5) * 0.16
        ratio = [c['SNF'][ob] / tm[ob] if abs(tm[ob]) > 1e-9 else np.nan
                 for ob in OBS]
        ax.plot(x + dx, ratio, 'o', color=LCOLOR[L], ms=4,
                markeredgecolor='black', markeredgewidth=0.4,
                label=fr'$L={L}$')
    ax.set_xticks(x); ax.set_xticklabels([OBSLAB[o] for o in OBS])
    ax.set_ylabel(r'$X_{\rm SNF}\,/\,X_{\rm their\ MC}$')
    ax.set_ylim(0.85, 1.28)
    ax.legend(fontsize=6.4, ncol=2, loc='upper left')
    fig.tight_layout(pad=0.3)
    p = os.path.join(OUT, 'fig_threeway')
    fig.savefig(p + '.pdf'); fig.savefig(p + '.png')
    plt.close(fig)
    print(f'wrote {p}.pdf')


def fmt(x):
    if abs(x) >= 1: return f'{x:.4f}'
    return f'{x:.5f}'


def make_table():
    their = load_their()
    tex = [r'\begin{tabular}{cclccccc}', r'\toprule',
           r'$L$ & $\beta_{\rm tar}$ & method & ' +
           ' & '.join(OBSLAB[o] for o in OBS) + r' \\', r'\midrule']
    txt = ['# three-way: their MC | our MC | our SNF (highest-ESS cell per L)']
    for L in LS:
        c = best_cell(L)
        tm = their[str(L)][f"{c['beta_tar']:.2f}"]
        rows = [('their MC', {o: tm[o] for o in OBS}),
                ('our MC', {o: c['wolff_ref'][o] for o in OBS}),
                ('our SNF', {o: c['SNF'][o] for o in OBS})]
        for k, (name, vals) in enumerate(rows):
            cells = ' & '.join(fmt(vals[o]) for o in OBS)
            pre = (fr'\multirow{{3}}{{*}}{{{L}}} & '
                   fr'\multirow{{3}}{{*}}{{{c["beta_tar"]:.2f}}}'
                   if k == 0 else ' & ')
            tex.append(fr'{pre} & {name} & {cells} \\')
            txt.append(f'  L={L} bt={c["beta_tar"]:.2f} {name:9s} ' +
                       ' '.join(f'{vals[o]:.4f}' for o in OBS))
        tex.append(r'\midrule')
    tex += [r'\bottomrule', r'\end{tabular}']
    with open(os.path.join(OUT, 'table_threeway.tex'), 'w', encoding='utf-8') as f:
        f.write('\n'.join(tex))
    with open(os.path.join(OUT, 'table_threeway.txt'), 'w', encoding='utf-8') as f:
        f.write('\n'.join(txt))
    print('wrote table_threeway.{tex,txt}')


if __name__ == '__main__':
    make_fig()
    make_table()
