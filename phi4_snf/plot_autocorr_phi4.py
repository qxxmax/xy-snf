#!/usr/bin/env python3
"""Plot phi^4 autocorrelation comparison (HMC vs SW+HMC)."""
import argparse, json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--inp', type=str, default='autocorr_phi4_L16.json')
    ap.add_argument('--out', type=str, default='autocorr_phi4.png')
    args = ap.parse_args()
    with open(args.inp) as f:
        d = json.load(f)
    L = d['L']
    rows = d['rows']
    kappas = sorted(float(k) for k in rows)
    KAPPA_C = 0.27  # ~kappa_c at lam=0.022 in 2D

    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.4))
    obs_list = [('|m|', r'$\tau_{\rm int}(|m|)$ [sweeps]'),
                ('<phi^2>', r'$\tau_{\rm int}(\langle\phi^2\rangle)$ [sweeps]')]

    for ax, (obs, lbl) in zip(axes[:2], obs_list):
        h_t = np.array([rows[str(k)]['hmc'][obs]['tau'] for k in kappas])
        h_e = np.array([rows[str(k)]['hmc'][obs]['tau_err'] for k in kappas])
        s_t = np.array([rows[str(k)]['cluster'][obs]['tau'] for k in kappas])
        s_e = np.array([rows[str(k)]['cluster'][obs]['tau_err'] for k in kappas])
        ax.errorbar(kappas, h_t, yerr=h_e, fmt='o-', label='HMC',
                     color='C0', lw=1.7, ms=8, capsize=4)
        ax.errorbar(kappas, s_t, yerr=s_e, fmt='s-', label='SW-cluster + HMC',
                     color='C3', lw=1.7, ms=8, capsize=4)
        ax.axvline(KAPPA_C, color='gray', ls=':', lw=1.5, alpha=0.8,
                     label=r'$\kappa_c\approx0.27$')
        ax.set_xlabel(r'$\kappa$', fontsize=11)
        ax.set_ylabel(lbl, fontsize=11)
        ax.set_yscale('log')
        ax.grid(alpha=0.3, which='both')
        if obs == '|m|':
            ax.legend(fontsize=9, loc='upper left')

    # Third panel: per-sweep cost
    ax = axes[2]
    n_sweep = d['n_sweep']
    h_c = np.array([rows[str(k)]['t_hmc_s'] / n_sweep for k in kappas])
    s_c = np.array([rows[str(k)]['t_cluster_s'] / n_sweep for k in kappas])
    h_t = np.array([rows[str(k)]['hmc']['|m|']['tau'] for k in kappas])
    s_t = np.array([rows[str(k)]['cluster']['|m|']['tau'] for k in kappas])
    ax.plot(kappas, 2 * h_t * h_c, 'o-', label='HMC', color='C0', lw=1.7, ms=8)
    ax.plot(kappas, 2 * s_t * s_c, 's-', label='SW+HMC', color='C3', lw=1.7, ms=8)
    ax.axvline(KAPPA_C, color='gray', ls=':', lw=1.5, alpha=0.8)
    ax.set_xlabel(r'$\kappa$', fontsize=11)
    ax.set_ylabel(r'cost per indep. $|m|$ sample [s]', fontsize=11)
    ax.set_yscale('log')
    ax.grid(alpha=0.3, which='both')
    ax.legend(fontsize=10)

    fig.suptitle(r'$\phi^4$ autocorrelation L={}, $\lambda=0.022$: HMC vs Brower-Tamayo embedded cluster + HMC'.format(L),
                  fontsize=11)
    fig.tight_layout()
    fig.savefig(args.out, dpi=130, bbox_inches='tight')
    print(f"saved -> {args.out}")


if __name__ == '__main__':
    main()
