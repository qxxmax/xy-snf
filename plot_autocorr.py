#!/usr/bin/env python3
"""Plot autocorrelation comparison from autocorr.json.

Shows tau_int(|m|) and tau_int(E) per sweep for Local MC vs Wolff at several
beta crossing the BKT region.  Annotates the per-sweep cost ratio.
"""
import argparse, json, os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--inp', type=str, default='autocorr_L32.json')
    ap.add_argument('--out', type=str, default='autocorr_figure.png')
    args = ap.parse_args()

    with open(args.inp) as f:
        d = json.load(f)
    L = d['L']
    rows = d['rows']
    betas = sorted(float(b) for b in rows)

    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.4))
    obs_list = [('mag', r'$\tau_{\rm int}(|m|)$ [sweeps]'),
                ('energy', r'$\tau_{\rm int}(E)$ [sweeps]')]

    for ax, (obs, lbl) in zip(axes[:2], obs_list):
        loc_t = np.array([rows[str(b)]['local']['tau'][obs]['tau'] for b in betas])
        loc_e = np.array([rows[str(b)]['local']['tau'][obs]['tau_err'] for b in betas])
        wol_t = np.array([rows[str(b)]['wolff']['tau'][obs]['tau'] for b in betas])
        wol_e = np.array([rows[str(b)]['wolff']['tau'][obs]['tau_err'] for b in betas])
        ax.errorbar(betas, loc_t, yerr=loc_e, fmt='o-', label='Local (Metro+OR)',
                    color='C0', lw=1.7, ms=8, capsize=4)
        ax.errorbar(betas, wol_t, yerr=wol_e, fmt='s-', label='Wolff cluster',
                    color='C3', lw=1.7, ms=8, capsize=4)
        ax.axvline(1.12, color='gray', ls=':', lw=1.5, alpha=0.8,
                   label=r'$\beta_{BKT}$')
        ax.set_xlabel(r'$\beta$', fontsize=11)
        ax.set_ylabel(lbl, fontsize=11)
        ax.set_yscale('log')
        ax.grid(alpha=0.3, which='both')
        if obs == 'mag':
            ax.legend(fontsize=9, loc='upper left')

    # Third panel: per-sweep cost (s/sweep) and effective rate
    ax = axes[2]
    loc_cost = np.array([rows[str(b)]['local']['elapsed_s']
                         / rows[str(b)]['local']['n_sweep'] for b in betas])
    wol_cost = np.array([rows[str(b)]['wolff']['elapsed_s']
                         / rows[str(b)]['wolff']['n_sweep'] for b in betas])
    # cost per independent sample = 2 * tau * cost-per-sweep
    loc_t = np.array([rows[str(b)]['local']['tau']['mag']['tau'] for b in betas])
    wol_t = np.array([rows[str(b)]['wolff']['tau']['mag']['tau'] for b in betas])
    loc_cps = 2 * loc_t * loc_cost
    wol_cps = 2 * wol_t * wol_cost
    ax.plot(betas, loc_cps, 'o-', label='Local', color='C0', lw=1.7, ms=8)
    ax.plot(betas, wol_cps, 's-', label='Wolff', color='C3', lw=1.7, ms=8)
    ax.axvline(1.12, color='gray', ls=':', lw=1.5, alpha=0.8)
    ax.set_xlabel(r'$\beta$', fontsize=11)
    ax.set_ylabel(r'cost per indep. $|m|$ sample [s]', fontsize=11)
    ax.set_yscale('log')
    ax.grid(alpha=0.3, which='both')
    ax.legend(fontsize=9)

    fig.suptitle(f'XY model L={L}: per-sweep autocorrelation (Sokal window estimator) '
                 r'and effective sampling cost', fontsize=12)
    fig.tight_layout()
    fig.savefig(args.out, dpi=130, bbox_inches='tight')
    print(f"saved -> {args.out}")

    # Print numerical summary
    print("\nbeta   |  tau|m| local / wolff   |   speedup |m|   |   per-sweep cost (s)")
    for b in betas:
        r = rows[str(b)]
        tloc = r['local']['tau']['mag']['tau']
        twol = r['wolff']['tau']['mag']['tau']
        cloc = r['local']['elapsed_s'] / r['local']['n_sweep']
        cwol = r['wolff']['elapsed_s'] / r['wolff']['n_sweep']
        sp = tloc / max(twol, 1e-12)
        print(f"{b:.3f}  |  {tloc:6.2f}  /  {twol:6.2f}      |  {sp:6.2f}x        |  "
              f"local={cloc:.4f}s  wolff={cwol:.4f}s")


if __name__ == '__main__':
    main()
