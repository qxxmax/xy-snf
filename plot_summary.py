#!/usr/bin/env python3
"""Combined 4-panel summary figure of the new diagnostics:
  (a) Crooks overlap NE-MCMC (broken)
  (b) Crooks overlap SNF (trained)
  (c) UWerr tau_int per observable vs beta
  (d) Kernel-training ESS curves (local vs wolff)
"""
import argparse, json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--crooks', type=str, default='crooks_overlap_v3_L16.npz')
    ap.add_argument('--uwerr', type=str, default='uwerr_demo_local_L32.json')
    ap.add_argument('--training', type=str, default='train_cluster_vs_local_L16_ns64_v3.json')
    ap.add_argument('--out', type=str, default='summary_v3.png')
    args = ap.parse_args()

    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9))

    # ----- (a)(b) Crooks -----
    d = np.load(args.crooks, allow_pickle=True)
    WF_ne, WR_ne = d['WF_ne'], d['WR_ne']
    WF_snf, WR_snf = d['WF_snf'], d['WR_snf']
    def jarz(W):
        Wm = W.mean()
        return -(np.log(np.mean(np.exp(-(W - Wm))))) + Wm
    for ax, WF, WR, title in [
            (axes[0, 0], WF_ne, WR_ne, '(a) Crooks overlap: NE-MCMC'),
            (axes[0, 1], WF_snf, WR_snf, '(b) Crooks overlap: trained SNF')]:
        dF_F = jarz(WF); dF_R = -jarz(WR)
        lo = min(WF.min(), -WR.max())
        hi = max(WF.max(), -WR.min())
        pad = 0.1 * (hi - lo)
        bins = np.linspace(lo - pad, hi + pad, 70)
        ax.hist(WF, bins=bins, density=True, alpha=0.5, color='C0',
                label=fr'$P_F(W)$, $\langle W\rangle$={WF.mean():.2f}, var={WF.var():.2f}')
        ax.hist(-WR, bins=bins, density=True, alpha=0.5, color='C3',
                label=fr'$P_R(-W)$, $\langle-W\rangle$={-WR.mean():.2f}, var={WR.var():.2f}')
        ax.axvline(dF_F, color='C0', ls='--', lw=1.2, alpha=0.7,
                   label=fr'$\Delta F_F={dF_F:.2f}$')
        ax.axvline(dF_R, color='C3', ls='--', lw=1.2, alpha=0.7,
                   label=fr'$\Delta F_R={dF_R:.2f}$')
        ax.set_xlabel('W (forward) / -W (reverse)')
        ax.set_ylabel('density')
        ax.set_title(title + fr'  $|F-R|={abs(dF_F-dF_R):.2f}$')
        ax.legend(fontsize=8)
        ax.grid(alpha=0.3)

    # ----- (c) UWerr -----
    ax = axes[1, 0]
    with open(args.uwerr) as f:
        u = json.load(f)
    rows = u['rows']
    betas = sorted(float(b) for b in rows)
    OBS = [('mag_abs', r'$|m|$', 'C0'),
            ('energy_density', r'$E/V$', 'C1'),
            ('chi', r'$\chi$', 'C3'),
            ('cv', r'$C_v$', 'C4'),
            ('vortex', r'$\rho_v$', 'C2'),
            ('binder', r'$U_4$', 'C5')]
    for obs, lbl, col in OBS:
        taus = [rows[str(b)][obs]['tau_int'] for b in betas]
        dtaus = [rows[str(b)][obs]['dtau_int'] for b in betas]
        ax.errorbar(betas, taus, yerr=dtaus, fmt='o-', color=col,
                     lw=1.5, ms=7, capsize=3, label=lbl)
    ax.axvline(1.12, color='gray', ls=':', lw=1, alpha=0.7,
                label=r'$\beta_{BKT}$')
    ax.set_xlabel(r'$\beta$'); ax.set_ylabel(r'$\tau_{\rm int}$ [sweeps]')
    ax.set_yscale('log')
    ax.set_title(r'(c) UWerr $\Gamma$-method: per-observable $\tau_{\rm int}$ (L=32, local MC)')
    ax.legend(fontsize=8, ncol=2)
    ax.grid(alpha=0.3, which='both')

    # ----- (d) Kernel training -----
    ax = axes[1, 1]
    try:
        with open(args.training) as f:
            t = json.load(f)
        runs = t['runs']
        cmap = {'local': 'C0', 'wolff': 'C3', 'weak': 'C2'}
        for name, r in runs.items():
            h = r['history']
            if not h.get('era'): continue
            ess = np.array(h['ESS'])
            era = np.array(h['era'])
            mask = np.isfinite(ess)
            # running best
            best = np.maximum.accumulate(np.where(mask, ess, -1))
            ax.plot(era, best, '-', color=cmap.get(name, 'gray'), lw=2.2,
                    label=f"{name}: best ESS={r.get('best_ESS', float('nan')):.3f}")
            ax.plot(era[mask], ess[mask], 'o', color=cmap.get(name, 'gray'),
                    ms=2.5, alpha=0.3)
    except Exception as e:
        ax.text(0.5, 0.5, f"training file not ready:\n{e}",
                transform=ax.transAxes, ha='center', va='center')
    ax.set_xlabel('training era'); ax.set_ylabel('ESS_frac')
    ax.set_title('(d) SNF training: local vs Wolff kernel (cluster does NOT break training)')
    ax.legend(fontsize=9)
    ax.grid(alpha=0.3)

    fig.suptitle("SNF diagnostics: Crooks overlap, Wolff $\\Gamma$-method UWerr, "
                  "cluster vs local SNF training -- after rho_init=0.001 + gradient detach fix",
                  fontsize=12)
    fig.tight_layout()
    fig.savefig(args.out, dpi=130, bbox_inches='tight')
    print(f"saved -> {args.out}")


if __name__ == '__main__':
    main()
