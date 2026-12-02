#!/usr/bin/env python3
"""PRD-style figure: prior thermalization audit at beta=0.85 across L.

Shows that the n_therm = max(400, 15*L) recipe gives <E/V> consistent with
a long thermalization (4000 sweeps) to within <0.5 sigma, across all L
tested.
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
    path = 'check_prior_thermalization.json'
    with open(path) as f: d = json.load(f)
    rows = d['rows']
    Ls = sorted(int(k) for k in rows)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(TWO_COL[0] * 0.78,
                                                     ONE_COL[1] * 1.1))

    # (a) <E/V> traces (standard vs long thermalised) for L=64
    L_show = 64
    if str(L_show) in rows:
        std_E = np.array(rows[str(L_show)]['track_E_series'])
        long_E = np.array(rows[str(L_show)]['long_E_series'])
        ts = np.arange(len(std_E))
        ax1.plot(ts, std_E, '-', color=COLORS['blue'], lw=0.8, alpha=0.85,
                  label=fr'$n_{{\rm therm}}=15L={15*L_show}$')
        ax1.plot(ts, long_E, '-', color=COLORS['red'], lw=0.8, alpha=0.85,
                  label=fr'$n_{{\rm therm}}=4000$ (ref.)')
        ax1.axhline(long_E.mean(), color=COLORS['gray'], ls=':', lw=0.5)
        ax1.set_xlabel('sweeps after thermalisation')
        ax1.set_ylabel(r'$\langle E/V\rangle$')
        ax1.legend(title=fr'$L={L_show},\ \beta=0.85$')

    # (b) bias (std mean - long mean) / sigma vs L
    bias_sig = [rows[str(L)]['bias_in_sigma'] for L in Ls]
    ax2.plot(Ls, bias_sig, 'o-', color=COLORS['orange'], ms=5, mfc='white',
              mew=0.8, lw=1.0)
    ax2.axhline(1.0, color=COLORS['gray'], ls='--', lw=0.6,
                 label=r'$1\sigma$ statistical')
    ax2.axhline(2.0, color=COLORS['gray'], ls=':', lw=0.5,
                 label=r'$2\sigma$')
    ax2.set_xlabel(r'$L$')
    ax2.set_ylabel(r'$|\bar{E}_{\rm std}-\bar{E}_{\rm ref}|/\sigma_E$')
    ax2.set_xscale('log')
    ax2.set_ylim(0, max(2.5, 1.2 * max(bias_sig)))
    ax2.legend()

    remove_title(ax1, ax2)
    fig.tight_layout(pad=0.3)
    fig.savefig(os.path.join(OUT, 'fig_prior_thermalization.pdf'))
    fig.savefig(os.path.join(OUT, 'fig_prior_thermalization.png'), dpi=300)
    print(f'saved fig_prior_thermalization (Ls {Ls})')


if __name__ == '__main__':
    main()
