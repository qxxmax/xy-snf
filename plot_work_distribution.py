#!/usr/bin/env python3
"""Plot forward work distribution P_F(W) for NE-MCMC vs SNF.

For SNF/Jarzynski:
  <W>   = <S(x_tar) - S(x_0)> - <Q> - <logJ>
  varW  drives reweighting variance (ESS ~ 1/varW for nearly Gaussian P(W))
  dF    = -log <e^{-W}>                              [thermodynamic free energy difference]
  P(W)  histogram tells you whether reweighting is dominated by a small
        fraction of samples (large tail in negative-W direction).
"""
import argparse, json, os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--inp', type=str, default='work_distribution_xy.npz')
    ap.add_argument('--out', type=str, default='work_distribution_xy.png')
    ap.add_argument('--title', type=str, default='XY work distribution')
    args = ap.parse_args()
    d = np.load(args.inp, allow_pickle=True)
    W_ne = d['W_ne']; W_snf = d['W_snf']
    diag_ne = d['diag_ne'][0]; diag_snf = d['diag_snf'][0]
    cfg = d['config'][0]

    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.2))

    # Panel 1: histogram of W
    ax = axes[0]
    lo = min(W_ne.min(), W_snf.min())
    hi = max(W_ne.max(), W_snf.max())
    bins = np.linspace(lo, hi, 80)
    ax.hist(W_ne, bins=bins, density=True, alpha=0.45, color='C0',
            label=f"NE-MCMC: <W>={diag_ne['W_mean']:.2f}, varW={diag_ne['W_var']:.2f}")
    ax.hist(W_snf, bins=bins, density=True, alpha=0.45, color='C3',
            label=f"SNF: <W>={diag_snf['W_mean']:.2f}, varW={diag_snf['W_var']:.2f}")
    # Mark the free energy estimates
    ax.axvline(diag_ne['dF'], color='C0', ls='--', lw=1.5,
               label=fr"$\Delta F$ (NE) = {diag_ne['dF']:.2f}")
    ax.axvline(diag_snf['dF'], color='C3', ls='--', lw=1.5,
               label=fr"$\Delta F$ (SNF) = {diag_snf['dF']:.2f}")
    ax.set_xlabel(r'$W$')
    ax.set_ylabel(r'$P_F(W)$')
    ax.set_title(r'(a) Forward work distribution $P_F(W)$')
    ax.legend(fontsize=8, loc='best')
    ax.grid(alpha=0.3)

    # Panel 2: same but log scale + cumulative
    ax = axes[1]
    ax.hist(W_ne, bins=bins, density=True, alpha=0.45, color='C0',
            label='NE-MCMC')
    ax.hist(W_snf, bins=bins, density=True, alpha=0.45, color='C3',
            label='SNF')
    ax.set_yscale('log')
    ax.set_xlabel(r'$W$')
    ax.set_ylabel(r'$P_F(W)$ (log scale)')
    ax.set_title('(b) Same, log scale')
    ax.legend(fontsize=10)
    ax.grid(alpha=0.3, which='both')

    # Panel 3: weights e^{-W} (sorted descending) = "which fraction of samples
    # carries which fraction of the reweighting mass"
    ax = axes[2]
    for W, color, lbl in [(W_ne, 'C0', 'NE-MCMC'), (W_snf, 'C3', 'SNF')]:
        lw = -W
        lw = lw - lw.max()
        w = np.exp(lw); w = w / w.sum()
        ws = np.sort(w)[::-1]
        cs = np.cumsum(ws)
        N = len(W)
        x = np.arange(1, N + 1) / N
        ax.plot(x, cs, color=color, lw=1.6, label=lbl)
    ax.set_xscale('log')
    ax.set_xlabel('fraction of samples (sorted desc by weight)')
    ax.set_ylabel('cumulative weight')
    ax.set_title('(c) Reweighting concentration')
    ax.axhline(0.99, color='gray', ls=':', lw=1, label='99% weight')
    ax.legend(fontsize=10, loc='lower right')
    ax.grid(alpha=0.3, which='both')

    fig.suptitle(f"{args.title}: L={cfg['L']}, beta {cfg['beta0']}->{cfg['beta_tar']}, "
                 f"n_step={cfg['n_step']}, N(samples)={len(W_ne)}\n"
                 f"ESS_frac: NE={diag_ne['ESS_frac']:.4f}  SNF={diag_snf['ESS_frac']:.4f}",
                 fontsize=10)
    fig.tight_layout()
    fig.savefig(args.out, dpi=130, bbox_inches='tight')
    print(f"saved -> {args.out}")
    print(f"  NE:  <W>={diag_ne['W_mean']:.3f}  varW={diag_ne['W_var']:.3f}  dF={diag_ne['dF']:.3f}  ESS_frac={diag_ne['ESS_frac']:.4f}")
    print(f"  SNF: <W>={diag_snf['W_mean']:.3f}  varW={diag_snf['W_var']:.3f}  dF={diag_snf['dF']:.3f}  ESS_frac={diag_snf['ESS_frac']:.4f}")


if __name__ == '__main__':
    main()
