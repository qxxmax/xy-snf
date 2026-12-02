#!/usr/bin/env python3
"""Plot phi^4 work distributions for all four AIS cells in the 2x2x2 ablation.
SMC cells don't have a single W (incremental + resampled), so they are skipped.
"""
import argparse
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--inp', type=str, default='ablation_phi4_W_L16.npz')
    ap.add_argument('--out', type=str, default='phi4_work_distributions.png')
    args = ap.parse_args()

    d = np.load(args.inp, allow_pickle=False)
    cells = sorted([k for k in d.files if k.endswith('+AIS')])
    if not cells:
        cells = sorted(d.files)
    print(f"cells in {args.inp}: {cells}")

    fig, ax = plt.subplots(1, 1, figsize=(8.5, 5))
    cmap = {'hmc+NE+AIS': ('C0', '-'), 'hmc+SNF+AIS': ('C3', '-'),
            'cluster+NE+AIS': ('C0', '--'), 'cluster+SNF+AIS': ('C3', '--')}
    all_W = np.concatenate([d[c] for c in cells if d[c].size > 0])
    bins = np.linspace(all_W.min(), all_W.max(), 70)
    for name in cells:
        W = d[name]
        if W.size == 0:
            continue
        c, ls = cmap.get(name, ('gray', '-'))
        ax.hist(W, bins=bins, density=True, alpha=0.5,
                histtype='step', lw=2.0, color=c, linestyle=ls,
                label=f"{name}:  <W>={W.mean():.2f}  var={W.var():.2f}")
        # Also free energy estimate
        wn = -W; wn = wn - wn.max()
        dF = -np.log(np.exp(wn).mean()) + W.mean() - (W.mean() - W.mean())
        # The above is just dF = -ln <e^{-W}>; replace by stable version:
        dF = -(np.log(np.mean(np.exp(-(W - W.mean()))))) + W.mean()
        ax.axvline(dF, color=c, ls=':', lw=1.2, alpha=0.7)
    ax.set_xlabel('W (per-pass work)')
    ax.set_ylabel(r'$P_F(W)$')
    ax.set_title('phi^4 AIS work distributions (4 cells); dotted = $\Delta F$ estimate')
    ax.legend(fontsize=8, loc='best')
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(args.out, dpi=130, bbox_inches='tight')
    print(f"saved -> {args.out}")


if __name__ == '__main__':
    main()
