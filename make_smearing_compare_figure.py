#!/usr/bin/env python3
"""PRD-style figure: NN1-only vs multi-shell O(2) smearing across windows.

Combines compare_smearing_L32_b{060,085,120}.json into a 3-panel figure:
  (a) per-era ESS history for the BKT window (hardest)
  (b) final ESS bar chart per window
  (c) varW reduction bar chart per window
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
    files = [('compare_smearing_L32_b060.json', r'$0.60{\to}0.80$ (high-$T$)'),
              ('compare_smearing_L32_b085.json', r'$0.85{\to}1.25$ (BKT)'),
              ('compare_smearing_L32_b120.json', r'$1.20{\to}1.60$ (low-$T$)')]
    items = []
    for path, label in files:
        if not os.path.exists(path): continue
        with open(path) as f: d = json.load(f)
        items.append((d, label))

    fig, axes = plt.subplots(1, 3, figsize=TWO_COL)

    # (a) ESS_frac history during training, low-T window (most striking)
    ax = axes[0]
    for d, label in items:
        if 'low-' not in label: continue
        for name, m, color, ls in [('NN1_only', 'NN1 only', COLORS['blue'], '-'),
                                     ('multi_shell_O2', 'multi-shell O(2)',
                                      COLORS['red'], '--')]:
            h = d['methods'][name]['history']
            era = h['era']; ess = h['ESS']
            ax.plot(era, ess, ls, color=color, lw=1.0, label=m)
    ax.set_xlabel('training era')
    ax.set_ylabel(r'$\mathrm{ESS}_{\rm frac}$')
    ax.set_title('')
    ax.legend(title=r'$\beta:1.20{\to}1.60$', fontsize=6.5,
                title_fontsize=6.5)
    ax.set_yscale('log')

    # (b) final ESS bar chart, all windows
    ax = axes[1]
    labels = []
    nn1_ess = []; o2_ess = []
    for d, label in items:
        labels.append(label)
        nn1_ess.append(d['methods']['NN1_only']['eval_ESS_frac'])
        o2_ess.append(d['methods']['multi_shell_O2']['eval_ESS_frac'])
    x = np.arange(len(labels))
    w = 0.36
    ax.bar(x - w/2, nn1_ess, w, color=COLORS['blue'], label='NN1 only',
            edgecolor='black', linewidth=0.4)
    ax.bar(x + w/2, o2_ess, w, color=COLORS['red'], label='multi-shell O(2)',
            edgecolor='black', linewidth=0.4)
    for xi, (v1, v2) in enumerate(zip(nn1_ess, o2_ess)):
        gain = v2 / v1 if v1 > 0 else 0
        ax.text(xi + w/2, v2 * 1.08, fr'${gain:.1f}\times$',
                 ha='center', fontsize=6.0)
    ax.set_xticks(x); ax.set_xticklabels(labels, rotation=15, ha='right',
                                              fontsize=6.0)
    ax.set_ylabel(r'$\mathrm{ESS}_{\rm frac}$')
    ax.set_yscale('log')
    ax.legend(fontsize=6.5)

    # (c) varW reduction bar chart
    ax = axes[2]
    nn1_var = [d['methods']['NN1_only']['eval_W_var'] for d, _ in items]
    o2_var = [d['methods']['multi_shell_O2']['eval_W_var'] for d, _ in items]
    ratio = [n / o for n, o in zip(nn1_var, o2_var)]
    ax.bar(x, ratio, color=COLORS['orange'], edgecolor='black', linewidth=0.4)
    ax.axhline(1.0, color=COLORS['gray'], ls='--', lw=0.6)
    for xi, r in enumerate(ratio):
        ax.text(xi, r + 0.1, fr'${r:.2f}\times$', ha='center', fontsize=6.5)
    ax.set_xticks(x); ax.set_xticklabels(labels, rotation=15, ha='right',
                                              fontsize=6.0)
    ax.set_ylabel(r'var$(W)_{\rm NN1}$ / var$(W)_{\rm O(2)}$')

    remove_title(*axes)
    fig.tight_layout(pad=0.3)
    fig.savefig(os.path.join(OUT, 'fig_smearing_compare.pdf'))
    fig.savefig(os.path.join(OUT, 'fig_smearing_compare.png'), dpi=300)
    print('saved fig_smearing_compare')


if __name__ == '__main__':
    main()
