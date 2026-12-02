#!/usr/bin/env python3
"""Generate (a) plain-text and (b) LaTeX tabular for the physical-observable
benchmark from eval_physics_L{L}.json.

Output files (in figures_prd/):
  table_physics.txt       human readable
  table_physics.tex       LaTeX \begin{tabular} block, ready to \input
  table_perf.txt          ESS, var(W)+/-err, train time, gain
  table_perf.tex          LaTeX version
"""
import json, os, glob
from collections import defaultdict
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, 'figures_prd')
os.makedirs(OUT, exist_ok=True)

OBS_KEYS = ['energy', 'mag', 'chi', 'cv', 'vortex']
OBS_LABEL = {
    'energy': r'$E/V$',
    'mag':    r'$\langle|m|\rangle$',
    'chi':    r'$\chi$',
    'cv':     r'$C_v$',
    'vortex': r'$\rho_v$',
}
OBS_TXT = {
    'energy': 'E/V', 'mag': '|m|', 'chi': 'chi', 'cv': 'Cv', 'vortex': 'rho_v',
}


def fmt_val(x, e, sig=2):
    """Pretty mean +/- err.  Special-case zero error."""
    if abs(e) < 1e-12:
        return f'{x:.5g}'
    # round to (sig) significant digits in the error
    if e == 0:
        return f'{x:.5g}'
    p = -int(np.floor(np.log10(abs(e)))) + (sig - 1)
    p = max(0, p)
    return f'{x:.{p}f}({int(round(e * 10**p)):d})'


def fmt_pull(p):
    if p < 1.0:  return f'{p:.2f}'
    if p < 10:   return f'{p:.1f}'
    return f'{p:.0f}'


def collect():
    rows = []
    for L in [16, 32, 64, 128]:
        fp = os.path.join(HERE, f'eval_physics_L{L}.json')
        if not os.path.isfile(fp): continue
        with open(fp) as f:
            d = json.load(f)
        for ck, c in sorted(d['cells'].items(),
                              key=lambda kv: (kv[1]['beta_tar'], kv[1]['gap'])):
            rows.append({
                'L': L, 'beta0': c['beta0'], 'beta_tar': c['beta_tar'],
                'gap': c['gap'],
                'NE': c['NE'], 'SNF': c['SNF'], 'ref': c['wolff_ref'],
                'pulls': {k: (c[f'pull_ne_{k}'], c[f'pull_snf_{k}'])
                            for k in OBS_KEYS},
            })
    return rows


def txt_physics(rows):
    lines = []
    lines.append('# Physical observables (intensive); bootstrap error in parens')
    lines.append(f'# {"L":>4s} {"b0":>5s} {"bt":>5s} {"gap":>4s} '
                 f'{"method":<8s} ' +
                 ' '.join(f'{OBS_TXT[k]:>16s}' for k in OBS_KEYS))
    for r in rows:
        for src, name in [('ref', 'MC-ref'), ('NE', 'NE-MCMC'), ('SNF', 'SNF')]:
            obs_str = []
            for k in OBS_KEYS:
                v = r[src][k]; e = r[src][k + '_err']
                obs_str.append(f'{fmt_val(v, e):>16s}')
            lines.append(f'  {r["L"]:>4d} {r["beta0"]:>5.2f} {r["beta_tar"]:>5.2f} '
                         f'{r["gap"]:>4.2f} {name:<8s} ' + ' '.join(obs_str))
        # pulls
        pull_str = []
        for k in OBS_KEYS:
            ne_p, snf_p = r['pulls'][k]
            pull_str.append(f'   NE={ne_p:.1f}/SNF={snf_p:.1f}'.ljust(16))
        lines.append(f'  {"":>4s} {"":>5s} {"":>5s} {"":>4s} '
                     f'{"pull-sig":<8s} ' + ' '.join(pull_str))
        lines.append('')
    return '\n'.join(lines)


def tex_physics(rows):
    """Generate a long-ish LaTeX tabular: one block per cell."""
    parts = []
    parts.append(r'\begin{tabular}{cccclccccc}')
    parts.append(r'\toprule')
    parts.append(r'$L$ & $\beta_0$ & $\beta_{\rm tar}$ & $\Delta\beta$ '
                 r'& method & ' +
                 ' & '.join(OBS_LABEL[k] for k in OBS_KEYS) + r' \\')
    parts.append(r'\midrule')
    for r in rows:
        first = True
        for src, name in [('ref', 'MC-ref'), ('NE', 'NE-MCMC'), ('SNF', 'SNF')]:
            vals = ' & '.join(fmt_val(r[src][k], r[src][k + '_err'])
                              for k in OBS_KEYS)
            if first:
                row = (f'{r["L"]} & {r["beta0"]:.2f} & {r["beta_tar"]:.2f}'
                       f' & {r["gap"]:.2f} & {name} & {vals} \\\\')
                first = False
            else:
                row = f' & & & & {name} & {vals} \\\\'
            parts.append(row)
        # pulls row (in sigma)
        pulls = ' & '.join(
            f'{fmt_pull(r["pulls"][k][0])}/{fmt_pull(r["pulls"][k][1])}'
            for k in OBS_KEYS
        )
        parts.append(f' & & & & pull(NE/SNF) & {pulls} \\\\')
        parts.append(r'\midrule')
    parts.append(r'\bottomrule')
    parts.append(r'\end{tabular}')
    return '\n'.join(parts)


def txt_perf(rows):
    lines = []
    lines.append('# Performance: ESS_frac, var(W)+/-err, ESS gain (SNF/NE)')
    lines.append(f'# {"L":>4s} {"b0":>5s} {"bt":>5s} {"gap":>4s} '
                 f'{"method":<8s} {"ESS_frac":>10s} {"var(W)":>16s} '
                 f'{"<W>":>14s} {"gain":>6s}')
    for r in rows:
        gain = r['SNF']['ESS_frac'] / max(r['NE']['ESS_frac'], 1e-12)
        for src, name in [('NE', 'NE-MCMC'), ('SNF', 'SNF')]:
            varw = fmt_val(r[src]['W_var'], r[src].get('W_var_err', 0.0))
            wmean = fmt_val(r[src]['W_mean'], r[src].get('W_mean_err', 0.0))
            g_str = (f'{gain:>6.1f}' if name == 'SNF' else f'{1.0:>6.1f}')
            lines.append(f'  {r["L"]:>4d} {r["beta0"]:>5.2f} '
                         f'{r["beta_tar"]:>5.2f} {r["gap"]:>4.2f} '
                         f'{name:<8s} {r[src]["ESS_frac"]:>10.4f} '
                         f'{varw:>16s} {wmean:>14s} {g_str}')
        lines.append('')
    return '\n'.join(lines)


def tex_perf(rows):
    parts = []
    parts.append(r'\begin{tabular}{cccclcccc}')
    parts.append(r'\toprule')
    parts.append(r'$L$ & $\beta_0$ & $\beta_{\rm tar}$ & $\Delta\beta$ '
                 r'& method & $\mathrm{ESS}_{\rm frac}$ & '
                 r'$\mathrm{var}(W)$ & $\langle W\rangle$ & gain \\')
    parts.append(r'\midrule')
    for r in rows:
        gain = r['SNF']['ESS_frac'] / max(r['NE']['ESS_frac'], 1e-12)
        first = True
        for src, name in [('NE', 'NE-MCMC'), ('SNF', 'SNF')]:
            varw = fmt_val(r[src]['W_var'], r[src].get('W_var_err', 0.0))
            wmean = fmt_val(r[src]['W_mean'], r[src].get('W_mean_err', 0.0))
            ess = f'{r[src]["ESS_frac"]:.4f}'
            g_cell = (f'{gain:.1f}' if name == 'SNF' else '1.0')
            if first:
                row = (f'{r["L"]} & {r["beta0"]:.2f} & '
                       f'{r["beta_tar"]:.2f} & {r["gap"]:.2f} '
                       f'& {name} & {ess} & {varw} & {wmean} '
                       f'& {g_cell} \\\\')
                first = False
            else:
                row = (f' & & & & {name} & {ess} & {varw} & {wmean} '
                       f'& {g_cell} \\\\')
            parts.append(row)
        parts.append(r'\midrule')
    parts.append(r'\bottomrule')
    parts.append(r'\end{tabular}')
    return '\n'.join(parts)


def main():
    rows = collect()
    if not rows:
        print('no eval_physics_L*.json yet')
        return
    print(f'collected {len(rows)} cells')

    with open(os.path.join(OUT, 'table_physics.txt'), 'w', encoding='utf-8') as f:
        f.write(txt_physics(rows))
    with open(os.path.join(OUT, 'table_physics.tex'), 'w', encoding='utf-8') as f:
        f.write(tex_physics(rows))
    with open(os.path.join(OUT, 'table_perf.txt'), 'w', encoding='utf-8') as f:
        f.write(txt_perf(rows))
    with open(os.path.join(OUT, 'table_perf.tex'), 'w', encoding='utf-8') as f:
        f.write(tex_perf(rows))
    print('wrote table_physics.{txt,tex}, table_perf.{txt,tex}')


if __name__ == '__main__':
    main()
