#!/usr/bin/env python3
"""Plot Crooks reverse-overlap diagnostic from crooks_overlap.npz."""
import argparse, os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--inp', type=str, default='crooks_overlap.npz')
    ap.add_argument('--out', type=str, default='crooks_overlap.png')
    args = ap.parse_args()
    d = np.load(args.inp, allow_pickle=True)
    WF_ne = d['WF_ne']; WR_ne = d['WR_ne']
    WF_snf = d['WF_snf']; WR_snf = d['WR_snf']
    cfg = d['config'][0]

    # Re-compute dF estimates (fix any stale sign conventions in old npz).
    def jarz(W):
        Wm = W.mean()
        return -(np.log(np.mean(np.exp(-(W - Wm))))) + Wm
    from crooks_overlap import bar_dF
    dF_F_ne = jarz(WF_ne); dF_R_ne = -jarz(WR_ne)
    dF_BAR_ne = bar_dF(WF_ne, WR_ne)
    dF_F_snf = jarz(WF_snf); dF_R_snf = -jarz(WR_snf)
    dF_BAR_snf = bar_dF(WF_snf, WR_snf)

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6))

    for ax, (WF, WR, dF_F, dF_R, dF_BAR, title) in zip(
            axes,
            [(WF_ne, WR_ne, dF_F_ne, dF_R_ne, dF_BAR_ne, '(a) NE-MCMC'),
             (WF_snf, WR_snf, dF_F_snf, dF_R_snf, dF_BAR_snf, '(b) Trained SNF')]):
        lo = min(WF.min(), -WR.max())
        hi = max(WF.max(), -WR.min())
        # add padding
        pad = 0.1 * (hi - lo)
        bins = np.linspace(lo - pad, hi + pad, 70)
        ax.hist(WF, bins=bins, density=True, alpha=0.5,
                color='C0', label=r'$P_F(W)$ forward, ' + f'<W>={WF.mean():.2f}, var={WF.var():.2f}')
        ax.hist(-WR, bins=bins, density=True, alpha=0.5,
                color='C3',
                label=r'$P_R(-W)$ reverse (negated), ' + f'<-W>={(-WR).mean():.2f}, var={WR.var():.2f}')
        # crossing = dF (from BAR)
        ax.axvline(dF_F, color='C0', ls='--', lw=1.2,
                   label=fr'$\Delta F_{{\rm Jarz,F}}={dF_F:.2f}$')
        ax.axvline(dF_R, color='C3', ls='--', lw=1.2,
                   label=fr'$\Delta F_{{\rm Jarz,R}}={dF_R:.2f}$')
        ax.axvline(dF_BAR, color='black', ls='-', lw=1.5,
                   label=fr'$\Delta F_{{\rm BAR}}={dF_BAR:.2f}$')
        ax.set_xlabel('W (forward) / -W (reverse)')
        ax.set_ylabel('density')
        ax.set_title(title + f"  |F-R| = {abs(dF_F - dF_R):.2f}")
        ax.legend(fontsize=8, loc='best')
        ax.grid(alpha=0.3)

    fig.suptitle(r"Crooks reverse-overlap diagnostic: $P_F(W) / P_R(-W) = e^{W - \Delta F}$"
                  + f"\nXY L={cfg['L']}, beta {cfg['beta0']}->{cfg['beta_tar']}, "
                    f"n_step={cfg['n_step']} (curves should cross at $\\Delta F$;"
                    " more overlap => more reversible flow)",
                  fontsize=11)
    fig.tight_layout()
    fig.savefig(args.out, dpi=130, bbox_inches='tight')
    print(f"saved -> {args.out}")

    # ratio test: log [P_F(W) / P_R(-W)] should equal W - dF (Crooks)
    fig2, ax = plt.subplots(figsize=(7.5, 4.6))
    for WF, WR, dF, color, lbl in [
            (WF_ne, WR_ne, dF_BAR_ne, 'C0', 'NE-MCMC'),
            (WF_snf, WR_snf, dF_BAR_snf, 'C3', 'SNF')]:
        lo = min(WF.min(), -WR.max())
        hi = max(WF.max(), -WR.min())
        bins = np.linspace(lo, hi, 30)
        hF, _ = np.histogram(WF, bins=bins, density=True)
        hR, _ = np.histogram(-WR, bins=bins, density=True)
        ctr = 0.5 * (bins[1:] + bins[:-1])
        keep = (hF > 0) & (hR > 0)
        ratio = np.log(hF[keep] / hR[keep])
        ax.plot(ctr[keep], ratio, 'o-', color=color, label=lbl)
        ax.plot(ctr, ctr - dF, '--', color=color, alpha=0.5,
                label=fr'{lbl} Crooks: $W - \Delta F_{{\rm BAR}}$')
    ax.set_xlabel('W')
    ax.set_ylabel(r'$\log [P_F(W)/P_R(-W)]$')
    ax.set_title('Crooks identity test: log-ratio vs $W - \\Delta F$ (should be linear with slope 1)')
    ax.legend(fontsize=9)
    ax.grid(alpha=0.3)
    fig2.tight_layout()
    fig2.savefig(args.out.replace('.png', '_ratio.png'), dpi=130, bbox_inches='tight')
    print(f"saved -> {args.out.replace('.png', '_ratio.png')}")


if __name__ == '__main__':
    main()
