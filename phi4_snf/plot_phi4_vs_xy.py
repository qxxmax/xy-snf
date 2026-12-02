#!/usr/bin/env python3
"""Compare phi^4 vs XY: ESS gain from SNF (smearing) on top of NE-MCMC.

Reads:
  phi4_snf_L16_ns{16,32}.json    -- phi4 results
  ../xy_snf/ablation_components_L16.json  -- xy ablation (extract NE+AIS vs SNF+AIS)
"""
import argparse, json, os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--phi4_files', nargs='+',
                    default=['phi4_snf_L16_ns16.json', 'phi4_snf_L16_ns32.json'])
    ap.add_argument('--xy_ablation',
                    default=r'..\xy_snf\ablation_components_L16.json')
    ap.add_argument('--out', type=str, default='phi4_vs_xy.png')
    args = ap.parse_args()

    # phi4 rows
    phi4_rows = []
    for fn in args.phi4_files:
        if not os.path.exists(fn):
            continue
        with open(fn) as f:
            d = json.load(f)
        phi4_rows.append({
            'ns': d['n_step'],
            'ESS_NE': d['ne_mcmc']['ESS_frac'],
            'ESS_SNF': d['snf']['ESS_frac'],
            'gain': d['ess_gain'],
            'varW_NE': d['ne_mcmc']['work_var'],
            'varW_SNF': d['snf']['work_var'],
            'pull_chi_SNF': abs(d['snf']['chi_abs'] - d['ref']['chi_abs']) /
                            np.sqrt(d['snf']['chi_abs_err']**2 + d['ref']['chi_abs_err']**2 + 1e-30),
            'pull_chi_NE': abs(d['ne_mcmc']['chi_abs'] - d['ref']['chi_abs']) /
                           np.sqrt(d['ne_mcmc']['chi_abs_err']**2 + d['ref']['chi_abs_err']**2 + 1e-30),
        })

    # xy from ablation: AIS rows only (one-shot reweight, comparable to phi4 evaluate)
    xy_NE = xy_SNF = None
    if os.path.exists(args.xy_ablation):
        with open(args.xy_ablation) as f:
            d = json.load(f)
        for c in d['cells']:
            if c['prior'] == 'local' and not c['resample']:
                if c['snf']:
                    xy_SNF = c
                else:
                    xy_NE = c
    xy_gain = xy_SNF['ess_frac'] / xy_NE['ess_frac'] if (xy_NE and xy_SNF) else None

    # Plot
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    ax = axes[0]
    labels = []
    ess_ne = []; ess_snf = []
    for r in phi4_rows:
        labels.append(rf'$\phi^4$ ns={r["ns"]}')
        ess_ne.append(r['ESS_NE'])
        ess_snf.append(r['ESS_SNF'])
    if xy_NE and xy_SNF:
        labels.append(f'XY ns={d["n_step"]}')
        ess_ne.append(xy_NE['ess_frac'])
        ess_snf.append(xy_SNF['ess_frac'])
    x = np.arange(len(labels))
    w = 0.35
    ax.bar(x - w/2, ess_ne, w, label='NE-MCMC', color='C0')
    ax.bar(x + w/2, ess_snf, w, label='SNF (trained)', color='C3')
    ax.set_xticks(x); ax.set_xticklabels(labels)
    ax.set_yscale('log')
    ax.set_ylabel('ESS_frac')
    ax.legend(fontsize=10)
    ax.set_title(r'(a) SNF ESS effectiveness: $\phi^4$ vs XY (one-shot reweight)')
    ax.grid(alpha=0.3, axis='y', which='both')

    ax = axes[1]
    gains = [r['gain'] for r in phi4_rows]
    if xy_gain is not None:
        gains.append(xy_gain)
    bars = ax.bar(x, gains, color=['C0', 'C0', 'C3'][:len(gains)])
    ax.axhline(1.0, color='gray', ls='--', lw=1, label='no gain')
    for i, g in enumerate(gains):
        ax.text(i, g * 1.05, f'{g:.2f}x', ha='center', fontsize=10,
                fontweight='bold')
    ax.set_xticks(x); ax.set_xticklabels(labels)
    ax.set_ylabel('ESS gain (SNF / NE-MCMC)')
    ax.legend(fontsize=10)
    ax.set_title('(b) ESS gain from smearing')
    ax.grid(alpha=0.3, axis='y')

    fig.suptitle(r'SNF (masked stout-like smearing) effectiveness for $\phi^4$ vs XY '
                 r'at L=16, broken-symmetry side. NE-MCMC baseline uses HMC (phi4) or '
                 r'local Metro+OR (XY).', fontsize=10)
    fig.tight_layout()
    fig.savefig(args.out, dpi=130)
    print(f"saved -> {args.out}")

    # Numeric summary
    print(f"\nphi4:")
    for r in phi4_rows:
        print(f"  ns={r['ns']:>2}: ESS NE={r['ESS_NE']:.4f} SNF={r['ESS_SNF']:.4f}  "
              f"gain x{r['gain']:.2f}  pull(chi) SNF={r['pull_chi_SNF']:.1f}sigma  "
              f"NE={r['pull_chi_NE']:.1f}sigma")
    if xy_gain is not None:
        print(f"XY (n_step={32}): ESS NE={xy_NE['ess_frac']:.4f} SNF={xy_SNF['ess_frac']:.4f}  "
              f"gain x{xy_gain:.2f}")


if __name__ == '__main__':
    main()
