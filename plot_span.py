#!/usr/bin/env python3
"""
Plot SNF/SMC span curves (E, |m|, chi, Cv, vortex vs beta) with error bands,
overlaid with the GPU-HMC reference points, for one or more L.

Usage:
  python plot_span.py --curves span_smc_curve.json:16 span_smc_L32.json:32 \
                      span_smc_L64.json:64
"""
import argparse, json, os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

HMC_PATHS = {
    8:  r'd:\thermocode\thermosampling\xy_nhmc\xy_mc_reference_L8.json',
    16: r'd:\thermocode\thermosampling\xy_nhmc\xy_mc_reference_L16.json',
    64: r'd:\thermocode\thermosampling\xy_nhmc\xy_mc_reference_L64.json',
}
OBS = [('energy', 'energy_density', 'E/V'),
       ('mag', 'magnetization', '|m|'),
       ('chi', 'susceptibility', r'$\chi$'),
       ('cv', 'specific_heat', r'$C_v$'),
       ('vortex', 'vortex_density', r'$\rho_v$')]


def load_curve(path):
    with open(path) as f:
        d = json.load(f)
    c = d['curve']
    betas = np.array(sorted(float(k) for k in c))
    out = {'beta': betas}
    for ours, _, _ in OBS:
        out[ours] = np.array([c[f'{b:.6f}'][ours] if f'{b:.6f}' in c
                              else c[str(b)][ours] for b in betas])
        ek = ours + '_err'
        out[ours + '_err'] = np.array([(c.get(f'{b:.6f}', c.get(str(b), {})).get(ek, 0.0))
                                       for b in betas])
    return out


def load_hmc(L):
    p = HMC_PATHS.get(L)
    if not p or not os.path.exists(p):
        return None
    with open(p) as f:
        d = json.load(f)
    d = d.get('mc_reference', d)
    rows = sorted(d.values(), key=lambda v: float(v['beta']))
    out = {'beta': np.array([float(v['beta']) for v in rows])}
    for _, hk, _ in OBS:
        vals = []
        for v in rows:
            x = v.get(hk)
            if x is None:
                vals.append(np.nan)
            elif isinstance(x, dict):
                vals.append(x.get('mean', np.nan))
            else:
                vals.append(float(x))
        out[hk] = np.array(vals)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--curves', nargs='+', required=True,
                    help="list of file.json:L")
    ap.add_argument('--out', type=str, default='span_figure.png')
    args = ap.parse_args()

    items = []
    for s in args.curves:
        path, L = s.rsplit(':', 1)
        items.append((path, int(L)))

    fig, axes = plt.subplots(2, 3, figsize=(15, 8))
    axes = axes.flatten()
    colors = ['C0', 'C1', 'C2', 'C3']
    for ax_i, (ours, hk, label) in enumerate(OBS):
        ax = axes[ax_i]
        for j, (path, L) in enumerate(items):
            c = load_curve(path)
            col = colors[j % len(colors)]
            ax.plot(c['beta'], c[ours], '-', color=col, lw=1.5, label=f'SNF L={L}')
            if np.any(c[ours + '_err'] > 0):
                ax.fill_between(c['beta'], c[ours] - c[ours + '_err'],
                                c[ours] + c[ours + '_err'], color=col, alpha=0.25)
            h = load_hmc(L)
            if h is not None and hk in h:
                ax.plot(h['beta'], h[hk], 'o', color=col, ms=5, mfc='none',
                        label=f'HMC L={L}')
        ax.set_xlabel(r'$\beta$'); ax.set_ylabel(label)
        ax.axvline(1.12, color='gray', ls=':', lw=1, alpha=0.7)  # ~beta_BKT
        ax.grid(alpha=0.3)
        if ax_i == 0:
            ax.legend(fontsize=8, ncol=2)
    axes[-1].axis('off')
    fig.suptitle('XY model: SNF/SMC (lines+band) vs GPU-HMC (circles), '
                 r'dotted = $\beta_{BKT}\approx1.12$', fontsize=12)
    fig.tight_layout()
    fig.savefig(args.out, dpi=130)
    print(f"saved figure -> {args.out}")


if __name__ == '__main__':
    main()
