#!/usr/bin/env python3
"""Plot the 2x2x2 phi^4 component ablation as a grouped bar chart (mirrors
xy_snf/plot_ablation.py)."""
import argparse, json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--inp', type=str, default='ablation_phi4_L16.json')
    ap.add_argument('--out', type=str, default='ablation_phi4.png')
    args = ap.parse_args()
    with open(args.inp) as f:
        d = json.load(f)
    cells = d['cells']

    names, ess, ess_err, eta, pull = [], [], [], [], []
    # canonical order
    for kernel in ['hmc', 'cluster']:
        for snf in [False, True]:
            for res in [False, True]:
                for c in cells:
                    if c['kernel'] == kernel and c['snf'] == snf and c['resample'] == res:
                        names.append(c['name'])
                        ess.append(c['ess_frac']); ess_err.append(c['ess_frac_err'])
                        eta.append(c['eta_eff']); pull.append(c['maxpull'])
                        break

    colors = ['C0' if 'hmc' in n else 'C3' for n in names]
    hatches = ['' if 'NE' in n else '///' for n in names]

    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.7))
    x = np.arange(len(names))

    ax = axes[0]
    bars = ax.bar(x, ess, yerr=ess_err, capsize=4, color=colors)
    for b, h in zip(bars, hatches): b.set_hatch(h)
    ax.set_xticks(x); ax.set_xticklabels(names, rotation=30, ha='right', fontsize=8)
    ax.set_ylabel('ESS_frac'); ax.set_yscale('log')
    ax.set_title('(a) ESS_frac')
    ax.grid(alpha=0.3, axis='y', which='both')

    ax = axes[1]
    bars = ax.bar(x, eta, color=colors)
    for b, h in zip(bars, hatches): b.set_hatch(h)
    ax.set_xticks(x); ax.set_xticklabels(names, rotation=30, ha='right', fontsize=8)
    ax.set_ylabel(r'$\eta_{\rm eff} = $ ESS_frac / time [s$^{-1}$]')
    ax.set_yscale('log')
    ax.set_title('(b) Cost-normalized rate')
    ax.grid(alpha=0.3, axis='y', which='both')

    ax = axes[2]
    bars = ax.bar(x, pull, color=colors)
    for b, h in zip(bars, hatches): b.set_hatch(h)
    ax.set_xticks(x); ax.set_xticklabels(names, rotation=30, ha='right', fontsize=8)
    ax.set_ylabel(r'max pull vs HMC ref [$\sigma$]')
    ax.axhline(2.0, color='gray', ls='--', lw=1, label=r'$2\sigma$')
    ax.legend()
    ax.set_title('(c) Bias check (lower = more unbiased)')
    ax.grid(alpha=0.3, axis='y')

    fig.suptitle(f"phi^4 component ablation L={d['L']}, kappa {d['kappa0']}->{d['kappa_tar']}, "
                 f"n_step={d['n_step']}.  Blue=HMC kernel, red=Cluster+HMC, hatched=SNF",
                 fontsize=11)
    fig.tight_layout()
    fig.savefig(args.out, dpi=130, bbox_inches='tight')
    print(f"saved -> {args.out}")


if __name__ == '__main__':
    main()
