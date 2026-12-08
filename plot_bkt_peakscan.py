"""Redraw fig_app_bkt_scaling.pdf from the HIGH-STATISTICS peakscan spans.
(a) chi_peak(L) ~ L^{2-eta} -> eta=0.232 (consistent with fixed-beta |m|).
(b) T*(L)=1/beta*(L) vs 1/(ln L)^2; the chi-peak estimator undershoots, so we
    mark the reliable helicity value T_BKT=0.885 for reference."""
import os, json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

OUT = 'figs_appendix'
Ls = [16, 32, 64, 128]
bstar, chip, chie = [], [], []
for L in Ls:
    c = json.load(open(f'span_smc_peakscan_L{L}.json')).get('curve')
    b = np.array(sorted(float(k) for k in c))
    chi = np.array([c[str(x)]['chi'] for x in b])
    ce = np.array([c[str(x)].get('chi_err', 0.0) for x in b])
    chis = np.convolve(chi, np.ones(5) / 5, mode='same')
    i = int(np.argmax(chis))
    bstar.append(float(b[i])); chip.append(float(chi[i])); chie.append(float(max(ce[i], 1e-6)))

Ls = np.array(Ls, float); bstar = np.array(bstar); chip = np.array(chip); chie = np.array(chie)
lnL = np.log(Ls); w = (chip / chie) ** 2
A = np.vstack([lnL, np.ones_like(lnL)]).T
slope, inter = np.linalg.solve(A.T @ np.diag(w) @ A, A.T @ np.diag(w) @ np.log(chip))
eta = 2 - slope
resid = (np.log(chip) - A @ np.array([slope, inter])) / (chie / chip)
chi2 = float(resid @ resid)

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.5))
ax1.errorbar(Ls, chip, yerr=chie, fmt='o', color='C3', capsize=3, label='SMC (high-stat)')
Lf = np.linspace(Ls.min(), Ls.max(), 50)
ax1.plot(Lf, np.exp(inter) * Lf ** slope, '-', color='C0',
         label=fr'fit $L^{{{slope:.2f}}}$ ($\eta={eta:.3f}$, $\chi^2/$dof$={chi2/2:.2f}$)')
ax1.plot(Lf, np.exp(inter) * Lf ** 1.75, '--', color='gray', label=r'BKT $L^{7/4}$')
ax1.set_xscale('log'); ax1.set_yscale('log'); ax1.set_xlabel('L')
ax1.set_ylabel(r'$\chi_{\rm peak}$'); ax1.set_title('(a) susceptibility-peak scaling (high statistics)')
ax1.legend(fontsize=8); ax1.grid(alpha=0.3, which='both')

Tstar = 1.0 / bstar; x = 1.0 / lnL ** 2
# fit T* excluding L=128 (chi-peak position outlier at large beta, low ESS)
m = Ls <= 64
p = np.polyfit(x[m], Tstar[m], 1); T_bkt_peak = p[1]
ax2.plot(x[m], Tstar[m], 'o', color='C3', label=r'$T^*(L)=1/\beta^*$ ($L\leq64$)')
xf = np.linspace(0, x.max() * 1.1, 50)
ax2.plot(xf, p[0] * xf + p[1], '-', color='C0',
         label=fr'$\chi$-peak extrap. $T_{{\rm BKT}}\approx{T_bkt_peak:.3f}$ ($L\leq64$)')
ax2.axhline(0.885, color='C2', ls='-.', label=r'helicity $T_{\rm BKT}=0.885$')
ax2.axhline(0.8935, color='gray', ls='--', label=r'lit. $T_{\rm BKT}=0.8935$')
ax2.set_xlabel(r'$1/(\ln L)^2$'); ax2.set_ylabel(r'$T^*(L)$')
ax2.set_title(r'(b) pseudocritical temperature vs $T_{\rm BKT}$'); ax2.legend(fontsize=8)
ax2.grid(alpha=0.3)
fig.tight_layout()
p_out = os.path.join(OUT, 'fig_app_bkt_scaling.pdf')
fig.savefig(p_out, bbox_inches='tight'); fig.savefig(p_out.replace('.pdf', '.png'), dpi=130, bbox_inches='tight')
print(f"eta={eta:.3f} chi2/dof={chi2/2:.2f}; chi-peak T_BKT(L<=64)={T_bkt_peak:.3f}")
print('saved ->', p_out)
for L, b, c in zip(Ls, bstar, chip):
    print(f"  L={int(L):>3}: beta*={b:.3f} chi_peak={c:.2f}")
