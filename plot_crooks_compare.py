#!/usr/bin/env python3
"""Plot 3 Crooks overlaps side by side: ns=32 (overtrained old),
ns=64 local-trained, ns=64 wolff-trained."""
import argparse
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def jarz(W):
    Wm = W.mean()
    return -(np.log(np.mean(np.exp(-(W - Wm))))) + Wm


def panel(ax, WF, WR, title):
    dF_F = jarz(WF); dF_R = -jarz(WR)
    lo = min(WF.min(), -WR.max())
    hi = max(WF.max(), -WR.min())
    pad = 0.1 * (hi - lo)
    bins = np.linspace(lo - pad, hi + pad, 70)
    ax.hist(WF, bins=bins, density=True, alpha=0.5, color='C0',
            label=fr'$P_F(W)$, var={WF.var():.2f}')
    ax.hist(-WR, bins=bins, density=True, alpha=0.5, color='C3',
            label=fr'$P_R(-W)$, var={WR.var():.2f}')
    ax.axvline(dF_F, color='C0', ls='--', lw=1.0, alpha=0.7)
    ax.axvline(dF_R, color='C3', ls='--', lw=1.0, alpha=0.7)
    ax.set_xlabel('W (forward) / -W (reverse)')
    ax.set_ylabel('density')
    ax.set_title(title + fr'  $|F-R|={abs(dF_F-dF_R):.2f}$')
    ax.legend(fontsize=9)
    ax.grid(alpha=0.3)
    return dF_F, dF_R, abs(dF_F - dF_R)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--inps', nargs='+', required=True,
                    help='list of npz files paired with a title, e.g. file.npz=Title')
    ap.add_argument('--which', type=str, default='snf',
                    choices=['snf', 'both'],
                    help='snf -> only SNF columns; both -> NE + SNF')
    ap.add_argument('--out', type=str, default='crooks_compare.png')
    args = ap.parse_args()

    items = []
    for s in args.inps:
        if '=' in s:
            path, title = s.split('=', 1)
        else:
            path, title = s, s
        items.append((path, title))

    if args.which == 'snf':
        n = len(items); ncols = n
        fig, axes = plt.subplots(1, ncols, figsize=(5.2 * ncols, 4.4))
        if ncols == 1: axes = [axes]
    else:
        ncols = len(items)
        fig, axes = plt.subplots(2, ncols, figsize=(5.2 * ncols, 8.5))
        if ncols == 1: axes = axes.reshape(-1, 1)

    summary = []
    for j, (path, title) in enumerate(items):
        d = np.load(path, allow_pickle=True)
        WF_ne, WR_ne = d['WF_ne'], d['WR_ne']
        WF_snf, WR_snf = d['WF_snf'], d['WR_snf']
        if args.which == 'snf':
            dF_F, dF_R, gap = panel(axes[j], WF_snf, WR_snf, f'SNF: {title}')
            summary.append((title, 'SNF', WF_snf.mean(), WF_snf.var(),
                             (-WR_snf).mean(), WR_snf.var(), gap))
        else:
            dF_F_n, dF_R_n, gap_n = panel(axes[0, j], WF_ne, WR_ne,
                                             f'NE-MCMC: {title}')
            dF_F_s, dF_R_s, gap_s = panel(axes[1, j], WF_snf, WR_snf,
                                             f'SNF: {title}')
            summary.append((title, 'NE', WF_ne.mean(), WF_ne.var(),
                             (-WR_ne).mean(), WR_ne.var(), gap_n))
            summary.append((title, 'SNF', WF_snf.mean(), WF_snf.var(),
                             (-WR_snf).mean(), WR_snf.var(), gap_s))

    fig.suptitle('Crooks reverse-overlap diagnostic comparison', fontsize=12)
    fig.tight_layout()
    fig.savefig(args.out, dpi=130, bbox_inches='tight')
    print(f"saved -> {args.out}")
    print(f"\n{'config':<30s}{'method':>7s}{'<W_F>':>10s}{'var(W_F)':>10s}"
          f"{'<-W_R>':>10s}{'var(W_R)':>10s}{'|F-R|':>9s}")
    for row in summary:
        print(f"{row[0]:<30s}{row[1]:>7s}{row[2]:>10.3f}{row[3]:>10.3f}"
              f"{row[4]:>10.3f}{row[5]:>10.3f}{row[6]:>9.2f}")


if __name__ == '__main__':
    main()
