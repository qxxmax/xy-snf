#!/usr/bin/env python3
"""PRD-style figure: physical observables vs beta_tar at each L, comparing
SNF (with bootstrap err), NE-MCMC (with bootstrap err), and Wolff reference.

Loads eval_physics_L{L}.json (produced by run_eval_all.py) and produces:
  fig_physics_observables.pdf      5 panels (E/V, |m|, chi, Cv, rho_v),
                                   one curve per L per method.

Each panel uses logy where appropriate (chi, Cv).
"""
import json, os
import numpy as np
import matplotlib.pyplot as plt
from prd_style import apply, TWO_COL_2X2, COLORS

apply()

HERE = r'D:\thermohmcsnf2d\xy_snf'
OUT = r'D:\thermohmcsnf2d\xy_snf\reproduce\out_paper_runall\stage'
os.makedirs(OUT, exist_ok=True)

LS = [16, 32, 64, 128]
LSTYLE = {16: 'o-', 32: 's-', 64: '^-', 128: 'd-'}
LCOLOR = {16: COLORS['blue'], 32: COLORS['green'],
          64: COLORS['orange'], 128: COLORS['red']}
NESTYLE = {16: 'o:', 32: 's:', 64: '^:', 128: 'd:'}

PANELS = [
    ('energy', r'$E/V$',           False),
    ('mag',    r'$\langle|m|\rangle$', False),
    ('chi',    r'$\chi$',          True),
    ('cv',     r'$C_v$',           False),
    ('vortex', r'$\rho_v$',        True),
]


def load_all():
    data = {}
    for L in LS:
        fp = os.path.join(HERE, f'eval_physics_L{L}.json')
        if not os.path.isfile(fp):
            print(f'!! missing {fp}, skipping L={L}')
            continue
        with open(fp) as f:
            data[L] = json.load(f)
    return data


def gather(data, key):
    """Return dict L -> {bts:[], snf:[], snf_err:[], ne:[], ne_err:[],
                             ref:[], ref_err:[]} for given obs key."""
    out = {}
    for L, d in data.items():
        cells = d['cells']
        # use the smallest-gap cells per beta_tar for best statistics
        by_bt = {}
        for c in cells.values():
            bt = c['beta_tar']; g = c['gap']
            if bt not in by_bt or g < by_bt[bt]['gap']:
                by_bt[bt] = c
        bts = sorted(by_bt.keys())
        rec = {'bts': bts}
        for src, snk in [('SNF','snf'), ('NE','ne'), ('wolff_ref','ref')]:
            rec[snk] = [by_bt[bt][src][key] for bt in bts]
            rec[snk+'_err'] = [by_bt[bt][src][key+'_err'] for bt in bts]
        rec['snf_pull'] = [
            abs(by_bt[bt]['SNF'][key] - by_bt[bt]['wolff_ref'][key])
            / np.hypot(by_bt[bt]['SNF'][key + '_err'],
                       by_bt[bt]['wolff_ref'][key + '_err'])
            for bt in bts
        ]
        out[L] = rec
    return out


def main():
    data = load_all()
    if not data:
        print('no eval_physics_L*.json files yet')
        return

    fig, axes = plt.subplots(2, 3, figsize=TWO_COL_2X2)
    axes = axes.flatten()
    for ax, (key, label, logy) in zip(axes, PANELS):
        rec = gather(data, key)
        for L, r in rec.items():
            bts = np.asarray(r['bts'])
            # MCMC reference (solid line): Wolff for L<=32, local+OR for L>=64
            ax.errorbar(bts, r['ref'], yerr=r['ref_err'],
                        fmt='-', color=LCOLOR[L], lw=1.0, alpha=0.9,
                        capsize=1.5,
                        label=f'MC ref $L={L}$' if key == PANELS[0][0] else None)
            # SNF (markers + error bars)
            ax.errorbar(bts, r['snf'], yerr=r['snf_err'],
                        fmt=LSTYLE[L], color=LCOLOR[L], lw=0,
                        markeredgecolor='black', markeredgewidth=0.4,
                        capsize=1.5,
                        label=f'SNF $L={L}$' if key == PANELS[0][0] else None)
            flagged = np.asarray(r['snf_pull']) > 3.0
            if np.any(flagged):
                ax.scatter(bts[flagged], np.asarray(r['snf'])[flagged],
                           marker=LSTYLE[L][0], s=42, facecolors='none',
                           edgecolors='black', linewidths=0.9, zorder=5)
            # NE-MCMC (open markers only, no connecting line: low-ESS points
            # scatter and a line through them is misleading)
            ax.errorbar(bts, r['ne'], yerr=r['ne_err'],
                        fmt=NESTYLE[L][0], color=LCOLOR[L], lw=0,
                        mfc='none', capsize=1.5, alpha=0.55,
                        label=f'NE $L={L}$' if key == PANELS[0][0] else None)
        ax.set_xlabel(r'$\beta_{\rm tar}$')
        ax.set_ylabel(label)
        if logy:
            ax.set_yscale('log')
        ax.axvline(1.12, ls=':', color='0.4', lw=0.6)
    # Legend in the unused 6th panel
    leg_ax = axes[-1]
    leg_ax.axis('off')
    # Build a global legend using proxy artists
    from matplotlib.lines import Line2D
    handles = []
    for L in LS:
        handles += [
            Line2D([], [], color=LCOLOR[L], lw=1.0,
                     label=f'MC ref  $L={L}$'),
            Line2D([], [], marker=LSTYLE[L][0], color=LCOLOR[L], lw=0,
                     markersize=4, markeredgecolor='black',
                     markeredgewidth=0.4, label=f'SNF $L={L}$'),
            Line2D([], [], marker=NESTYLE[L][0], color=LCOLOR[L],
                     mfc='none', lw=0,
                     markersize=4, label=f'NE-MCMC $L={L}$'),
        ]
    handles.append(
        Line2D([], [], marker='o', color='black', mfc='none', lw=0,
               markersize=5, markeredgewidth=0.9,
               label=r'SNF pull $>3\sigma$')
    )
    leg_ax.legend(handles=handles, loc='center', ncol=2,
                    fontsize=6.8, columnspacing=1.2)

    fig.tight_layout(pad=0.4)
    out = os.path.join(OUT, 'fig_physics_observables')
    fig.savefig(out + '.pdf')
    fig.savefig(out + '.png')
    plt.close(fig)
    print(f'wrote {out}.pdf')


if __name__ == '__main__':
    main()
