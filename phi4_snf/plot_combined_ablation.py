#!/usr/bin/env python3
"""Side-by-side comparison of XY vs phi^4 component ablation, highlighting
the role of cluster moves (which matter for phi^4 Z2 tunneling, less so for XY).
"""
import argparse, json, os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def load_xy(path):
    with open(path) as f:
        d = json.load(f)
    out = {}
    for c in d['cells']:
        prior = c['prior']; snf = c['snf']; res = c['resample']
        out[(prior, snf, res)] = c
    return d, out


def load_phi4(path):
    with open(path) as f:
        d = json.load(f)
    out = {}
    for c in d['cells']:
        kernel = c['kernel']; snf = c['snf']; res = c['resample']
        out[(kernel, snf, res)] = c
    return d, out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--xy', default=r'..\xy_snf\ablation_components_L16.json')
    ap.add_argument('--phi4', default='ablation_phi4_L16.json')
    ap.add_argument('--out', default='ablation_xy_vs_phi4.png')
    args = ap.parse_args()

    xy_top, xy = load_xy(args.xy)
    p4_top, p4 = load_phi4(args.phi4)

    # We compare the 8 cells.  XY uses (local, wolff) prior; phi^4 uses
    # (hmc, cluster) kernel.  The structural roles are dual: wolff/cluster
    # are the "no-CSD/Z2-tunneling" cluster move; local/hmc are the local
    # baseline kernel.  So we map:
    xy_keys = [('local', False, False), ('local', False, True),
               ('local', True, False),  ('local', True, True),
               ('wolff', False, False), ('wolff', False, True),
               ('wolff', True, False),  ('wolff', True, True)]
    p4_keys = [('hmc', False, False),     ('hmc', False, True),
               ('hmc', True, False),      ('hmc', True, True),
               ('cluster', False, False), ('cluster', False, True),
               ('cluster', True, False),  ('cluster', True, True)]
    labels = ['LOC+NE+AIS', 'LOC+NE+SMC', 'LOC+SNF+AIS', 'LOC+SNF+SMC',
              'CLU+NE+AIS', 'CLU+NE+SMC', 'CLU+SNF+AIS', 'CLU+SNF+SMC']

    xy_ess = [xy[k]['ess_frac'] for k in xy_keys]
    xy_pul = [xy[k]['maxpull'] for k in xy_keys]
    p4_ess = [p4[k]['ess_frac'] for k in p4_keys]
    p4_pul = [p4[k]['maxpull'] for k in p4_keys]

    colors = ['C0', 'C0', 'C0', 'C0', 'C3', 'C3', 'C3', 'C3']
    hatches = ['', '', '///', '///', '', '', '///', '///']

    fig, axes = plt.subplots(2, 2, figsize=(13.5, 8))

    for row, (data, ylabel, title, yscale, axhline) in enumerate([
        ((xy_ess, p4_ess), 'ESS_frac',
         '(a/c) Sampling efficiency  (higher is better)', 'log', None),
        ((xy_pul, p4_pul), r'max pull vs reference [$\sigma$]',
         '(b/d) Statistical bias   (lower is better)', 'linear', 2.0),
    ]):
        for col, (vals, top, name) in enumerate([
            (data[0], xy_top, 'XY (cluster=Wolff)'),
            (data[1], p4_top, r'$\phi^4$ (cluster=embedded Wolff)')]):
            ax = axes[row, col]
            x = np.arange(len(vals))
            bars = ax.bar(x, vals, color=colors)
            for b, h in zip(bars, hatches):
                b.set_hatch(h)
            ax.set_xticks(x); ax.set_xticklabels(labels, rotation=30, ha='right',
                                                  fontsize=8)
            ax.set_ylabel(ylabel)
            ax.set_yscale(yscale)
            if axhline is not None:
                ax.axhline(axhline, color='gray', ls='--', lw=1.0,
                            label=fr'${axhline:g}\sigma$')
                ax.legend(fontsize=8)
            ax.grid(alpha=0.3, axis='y', which='both' if yscale == 'log' else 'major')
            if row == 0:
                ax.set_title(f"{name}: {title.split(' (')[0]}", fontsize=11)

    fig.suptitle(r'Component ablation: XY vs $\phi^4$.  '
                 r'Blue = local/HMC kernel, red = cluster (Wolff / Brower-Tamayo embedded).  '
                 r'Hatched = SNF (smearing trained); plain = NE-MCMC.  '
                 r'XY: $\beta\, 0.85\to1.25$,  $\phi^4$: $\kappa\, 0.24\to0.30$.',
                 fontsize=10)
    fig.tight_layout()
    fig.savefig(args.out, dpi=130, bbox_inches='tight')
    print(f"saved -> {args.out}")

    # Numeric summary
    print(f"\nXY (L={xy_top['L']}): cluster move = Wolff")
    print(f"{'cell':<14s}  {'ESS_frac':>10s}  {'maxpull (s)':>12s}")
    for k, l in zip(xy_keys, labels):
        c = xy[k]
        print(f"{l:<14s}  {c['ess_frac']:>10.4f}  {c['maxpull']:>12.1f}")
    print(f"\nphi^4 (L={p4_top['L']}): cluster move = embedded Wolff (Brower-Tamayo)")
    print(f"{'cell':<14s}  {'ESS_frac':>10s}  {'maxpull (s)':>12s}")
    for k, l in zip(p4_keys, labels):
        c = p4[k]
        print(f"{l:<14s}  {c['ess_frac']:>10.4f}  {c['maxpull']:>12.1f}")


if __name__ == '__main__':
    main()
