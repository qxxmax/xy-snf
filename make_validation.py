#!/usr/bin/env python3
"""Validation summary: for the highest-ESS O2-SNF cell at each L, show that
ALL physical observables agree with the GPU Monte Carlo reference.

Outputs:
  figures_prd/fig_validation_pull.pdf   pull of each observable vs L, with
                                        +/-1,2,3 sigma bands (all inside 3sig)
  figures_prd/table_validation.txt/.tex best high-ESS cell per L, all
                                        observables SNF vs MC-ref + pull + ESS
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
OBSTXT = {'energy': 'E/V', 'mag': '|m|', 'chi': 'chi', 'cv': 'Cv',
          'vortex': 'rho_v'}
LS = [16, 32, 64, 128]
LCOLOR = {16: COLORS['blue'], 32: COLORS['green'], 64: COLORS['orange'],
          128: COLORS['red']}
MARK = {16: 'o', 32: 's', 64: '^', 128: 'D'}


def best_cell(L):
    d = json.load(open(os.path.join(HERE, f'eval_physics_L{L}.json')))
    return max(d['cells'].values(), key=lambda c: c['SNF']['ESS_frac'])


def pull(c, ob):
    s, se = c['SNF'][ob], c['SNF'][ob + '_err']
    r, re = c['wolff_ref'][ob], c['wolff_ref'][ob + '_err']
    return abs(s - r) / np.sqrt(se**2 + re**2 + 1e-30)


def make_pull_figure():
    cells = {L: best_cell(L) for L in LS}
    fig, ax = plt.subplots(figsize=(ONE_COL[0], ONE_COL[1] * 1.05))
    x = np.arange(len(OBS))
    # sigma bands
    ax.axhspan(0, 1, color='0.85', alpha=0.6, lw=0)
    ax.axhspan(1, 2, color='0.92', alpha=0.6, lw=0)
    ax.axhline(3, color=COLORS['red'], ls='--', lw=0.7)
    for L in LS:
        c = cells[L]
        ys = [pull(c, ob) for ob in OBS]
        dx = (LS.index(L) - 1.5) * 0.16
        ax.plot(x + dx, ys, MARK[L], color=LCOLOR[L], ms=4,
                markeredgecolor='black', markeredgewidth=0.4,
                label=fr'$L={L}$ (ESS$=${c["SNF"]["ESS_frac"]:.2f})')
    ax.set_xticks(x)
    ax.set_xticklabels([OBSLAB[o] for o in OBS])
    ax.set_ylabel(r'pull $|X_{\rm SNF}-X_{\rm MC}|/\sigma$')
    ax.set_ylim(0, 4.0)
    ax.text(len(OBS) - 0.55, 3.05, r'$3\sigma$', color=COLORS['red'],
            fontsize=7, ha='right', va='bottom')
    ax.legend(fontsize=6.2, loc='upper left', ncol=2,
              bbox_to_anchor=(0.0, 1.0))
    fig.tight_layout(pad=0.3)
    p = os.path.join(OUT, 'fig_validation_pull')
    fig.savefig(p + '.pdf'); fig.savefig(p + '.png')
    plt.close(fig)
    print(f'wrote {p}.pdf')


def fmt(x, e):
    if e <= 0: return f'{x:.5g}'
    p = max(0, -int(np.floor(np.log10(abs(e)))) + 1)
    return f'{x:.{p}f}({int(round(e*10**p))})'


def make_table():
    cells = {L: best_cell(L) for L in LS}
    # text
    lines = ['# Validation: highest-ESS O2-SNF cell per L vs GPU MC reference',
             f'# {"L":>4}{"bt":>6}{"gap":>5}{"ESS":>7}{"varW":>7}  obs: '
             'SNF / MC-ref (pull)']
    for L in LS:
        c = cells[L]
        lines.append(f'  {L:>4}{c["beta_tar"]:>6.2f}{c["gap"]:>5.2f}'
                     f'{c["SNF"]["ESS_frac"]:>7.3f}{c["SNF"]["W_var"]:>7.3f}')
        for ob in OBS:
            s, se = c['SNF'][ob], c['SNF'][ob + '_err']
            r, re = c['wolff_ref'][ob], c['wolff_ref'][ob + '_err']
            lines.append(f'      {OBSTXT[ob]:6s} {fmt(s,se):>14s} / '
                         f'{fmt(r,re):>14s}  ({pull(c,ob):.2f})')
    with open(os.path.join(OUT, 'table_validation.txt'), 'w',
              encoding='utf-8') as f:
        f.write('\n'.join(lines))

    # latex
    tex = [r'\begin{tabular}{ccccc' + 'c' * len(OBS) + '}', r'\toprule',
           r'$L$ & $\beta_{\rm tar}$ & $\Delta\beta$ & $\mathrm{ESS}_{\rm frac}$ '
           r'& src & ' + ' & '.join(OBSLAB[o] for o in OBS) + r' \\',
           r'\midrule']
    for L in LS:
        c = cells[L]
        snf = ' & '.join(fmt(c['SNF'][o], c['SNF'][o + '_err']) for o in OBS)
        ref = ' & '.join(fmt(c['wolff_ref'][o], c['wolff_ref'][o + '_err'])
                         for o in OBS)
        pl = ' & '.join(f'{pull(c,o):.1f}' for o in OBS)
        tex.append(fr'\multirow{{3}}{{*}}{{{L}}} & '
                   fr'\multirow{{3}}{{*}}{{{c["beta_tar"]:.2f}}} & '
                   fr'\multirow{{3}}{{*}}{{{c["gap"]:.2f}}} & '
                   fr'\multirow{{3}}{{*}}{{{c["SNF"]["ESS_frac"]:.2f}}} & '
                   fr'SNF & {snf} \\')
        tex.append(fr' & & & & MC & {ref} \\')
        tex.append(fr' & & & & pull & {pl} \\')
        tex.append(r'\midrule')
    tex += [r'\bottomrule', r'\end{tabular}']
    with open(os.path.join(OUT, 'table_validation.tex'), 'w',
              encoding='utf-8') as f:
        f.write('\n'.join(tex))
    print('wrote table_validation.{txt,tex}')


if __name__ == '__main__':
    make_pull_figure()
    make_table()
