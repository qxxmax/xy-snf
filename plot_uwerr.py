#!/usr/bin/env python3
"""Plot UWerr results: per-observable tau_int and effective sample size
across beta."""
import argparse, json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


OBSERVABLES = ['mag_abs', 'energy_density', 'vortex', 'chi', 'cv', 'binder']
OBS_LABEL = {'mag_abs': r'$\langle|m|\rangle$', 'energy_density': r'$E/V$',
              'vortex': r'$\rho_v$', 'chi': r'$\chi$',
              'cv': r'$C_v$', 'binder': r'$U_4$'}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--inp', type=str, default='uwerr_demo_local_L32.json')
    ap.add_argument('--out', type=str, default='uwerr_figure.png')
    args = ap.parse_args()
    with open(args.inp) as f:
        d = json.load(f)
    L = d['L']; kind = d['kind']
    rows = d['rows']
    betas = sorted(float(b) for b in rows)
    KAPPA_BKT = 1.12

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))

    # (a) tau_int per observable vs beta
    ax = axes[0]
    cmap = plt.colormaps.get_cmap('tab10')
    for j, obs in enumerate(OBSERVABLES):
        taus = [rows[str(b)][obs]['tau_int'] for b in betas]
        dtaus = [rows[str(b)][obs]['dtau_int'] for b in betas]
        ax.errorbar(betas, taus, yerr=dtaus, fmt='o-', color=cmap(j),
                     lw=1.6, ms=7, capsize=3, label=OBS_LABEL[obs])
    ax.axvline(KAPPA_BKT, color='gray', ls=':', lw=1.2, alpha=0.8)
    ax.set_xlabel(r'$\beta$', fontsize=12); ax.set_ylabel(r'$\tau_{\rm int}$ [sweeps]', fontsize=12)
    ax.set_yscale('log'); ax.set_title('(a) Per-observable autocorrelation')
    ax.legend(fontsize=8, ncol=2, loc='best')
    ax.grid(alpha=0.3, which='both')

    # (b) effective sample size per observable
    ax = axes[1]
    for j, obs in enumerate(OBSERVABLES):
        neff = [rows[str(b)][obs]['N_eff'] for b in betas]
        N = [rows[str(b)][obs]['N'] for b in betas]
        ax.plot(betas, neff, 'o-', color=cmap(j), lw=1.6, ms=7,
                 label=OBS_LABEL[obs])
    # also raw N for ref
    ax.axhline(rows[str(betas[0])]['mag_abs']['N'], color='gray', ls='--',
                lw=1.2, label='raw N')
    ax.axvline(KAPPA_BKT, color='gray', ls=':', lw=1.2, alpha=0.8)
    ax.set_xlabel(r'$\beta$', fontsize=12); ax.set_ylabel(r'$N_{\rm eff} = N/(2\tau_{\rm int})$', fontsize=12)
    ax.set_yscale('log')
    ax.set_title('(b) Effective sample size')
    ax.legend(fontsize=8, ncol=2)
    ax.grid(alpha=0.3, which='both')

    # (c) autocorrelation function rho(t) for |m| at all betas
    ax = axes[2]
    for b in betas:
        rho = rows[str(b)].get('rho_|m|', [])
        if rho:
            ts = np.arange(len(rho))
            ax.plot(ts, rho, lw=1.5, label=fr'$\beta={b:.2f}$')
    ax.axhline(0, color='gray', lw=0.8)
    ax.set_xlabel('lag t [sweeps]'); ax.set_ylabel(r'$\rho_{|m|}(t)$')
    ax.set_xscale('log')
    ax.set_xlim(1, None)
    ax.set_title(r'(c) Autocorrelation $\rho_{|m|}(t)$')
    ax.legend(fontsize=9)
    ax.grid(alpha=0.3, which='both')

    fig.suptitle(f'UWerr (Wolff 2004 $\\Gamma$-method) analysis: '
                  f'L={L}, kernel={kind}', fontsize=12)
    fig.tight_layout()
    fig.savefig(args.out, dpi=130, bbox_inches='tight')
    print(f"saved -> {args.out}")


if __name__ == '__main__':
    main()
