#!/usr/bin/env python3
"""Plot the 2x2x2 component ablation as a grouped bar chart."""
import argparse, json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--inp', type=str, default='ablation_components_L16.json')
    ap.add_argument('--out', type=str, default='ablation_components.png')
    args = ap.parse_args()
    with open(args.inp) as f:
        d = json.load(f)
    cells = d['cells']
    L = d['L']

    # 8 cells in canonical order:
    names = []
    ess = []; ess_err = []
    eta = []; pull = []
    for prior in ['local', 'wolff']:
        for snf in [False, True]:
            for res in [False, True]:
                for c in cells:
                    if c['prior'] == prior and c['snf'] == snf and c['resample'] == res:
                        names.append(c['name'])
                        ess.append(c['ess_frac'])
                        ess_err.append(c['ess_frac_err'])
                        eta.append(c['eta_eff'])
                        pull.append(c['maxpull'])
                        break

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    x = np.arange(len(names))
    # color by snf x prior
    colors = []
    for c in cells:
        # find matching
        pass
    colors = ['C0' if 'local' in n else 'C3' for n in names]
    hatches = ['' if 'NE' in n else '///' for n in names]

    ax = axes[0]
    bars = ax.bar(x, ess, yerr=ess_err, capsize=4, color=colors)
    for b, h in zip(bars, hatches):
        b.set_hatch(h)
    ax.set_xticks(x); ax.set_xticklabels(names, rotation=30, ha='right', fontsize=8)
    ax.set_ylabel('ESS_frac')
    ax.set_yscale('log')
    ax.set_title('(a) ESS_frac across 2x2x2 components')
    ax.grid(alpha=0.3, axis='y', which='both')

    ax = axes[1]
    bars = ax.bar(x, eta, color=colors)
    for b, h in zip(bars, hatches):
        b.set_hatch(h)
    ax.set_xticks(x); ax.set_xticklabels(names, rotation=30, ha='right', fontsize=8)
    ax.set_ylabel(r'$\eta_{\rm eff} = $ ESS_frac / time_per_pass [s$^{-1}$]')
    ax.set_yscale('log')
    ax.set_title('(b) Cost-normalized rate')
    ax.grid(alpha=0.3, axis='y', which='both')

    ax = axes[2]
    bars = ax.bar(x, pull, color=colors)
    for b, h in zip(bars, hatches):
        b.set_hatch(h)
    ax.set_xticks(x); ax.set_xticklabels(names, rotation=30, ha='right', fontsize=8)
    ax.set_ylabel(r'max pull vs Wolff ref [$\sigma$]')
    ax.axhline(2.0, color='gray', ls='--', lw=1, label=r'$2\sigma$')
    ax.legend()
    ax.set_title('(c) Bias check (lower = more unbiased)')
    ax.grid(alpha=0.3, axis='y')

    fig.suptitle(f'XY component ablation L={L}, beta {d["beta0"]}->{d["beta_tar"]}, '
                 f'n_step={d["n_step"]} '
                 r'(blue=local prior, red=Wolff prior, hatched=SNF)', fontsize=11)
    fig.tight_layout()
    fig.savefig(args.out, dpi=130, bbox_inches='tight')
    print(f"saved -> {args.out}")


if __name__ == '__main__':
    main()
