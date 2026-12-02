"""Weber-Minnhagen fit of the helicity modulus and figure.
At T_BKT:  Upsilon(L) = (2 T_BKT/pi) * (1 + 1/(2(ln L + C))).
Fit (a, C) with a = 2 T_BKT/pi  ->  T_BKT_est = pi*a/2; compare with 0.8929.
"""
import os, json
import numpy as np
from scipy.optimize import curve_fit
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

OUT = 'figs_appendix'
os.makedirs(OUT, exist_ok=True)
T = 1.0 / 1.12
UNIV = 2 * T / np.pi

# helicity values from helicity_from_configs.py (SNF, clean)
L = np.array([16, 32, 64, 128], float)
ups_snf = np.array([0.6481, 0.6331, 0.6241, 0.6180])
err_snf = np.array([0.0005, 0.0006, 0.0011, 0.0079])
ups_ne = np.array([0.6488, 0.6328, 0.6215, 0.5415])
err_ne = np.array([0.0006, 0.0008, 0.0036, 0.0761])


def wm(L, a, C):
    return a * (1 + 1.0 / (2 * (np.log(L) + C)))


# fit SNF (drop nothing; weight by errors)
popt, pcov = curve_fit(wm, L, ups_snf, p0=[0.57, 1.0], sigma=err_snf, absolute_sigma=True)
a, C = popt; ae = np.sqrt(pcov[0, 0])
Tbkt = np.pi * a / 2; Tbkt_e = np.pi * ae / 2
resid = (ups_snf - wm(L, *popt)) / err_snf
chi2 = float(resid @ resid); dof = len(L) - 2
print(f"SNF Weber-Minnhagen fit:")
print(f"  a = 2T_BKT/pi = {a:.4f} +/- {ae:.4f}  ->  T_BKT = {Tbkt:.4f} +/- {Tbkt_e:.4f}")
print(f"  C = {C:.3f}   chi2/dof = {chi2:.2f}/{dof}")
print(f"  literature T_BKT = 0.8935 (Hasenbusch); universal 2T/pi at our T = {UNIV:.4f}")

fig, ax = plt.subplots(figsize=(6.2, 4.6))
ax.errorbar(L, ups_snf, yerr=err_snf, fmt='o', color='C0', mfc='none', capsize=3, label='SNF')
ax.errorbar(L, ups_ne, yerr=err_ne, fmt='s', color='C1', capsize=3, label='NE')
Lf = np.linspace(14, 140, 100)
ax.plot(Lf, wm(Lf, *popt), '-', color='C0',
        label=fr'Weber-Minnhagen fit: $T_{{\rm BKT}}={Tbkt:.3f}$')
ax.axhline(UNIV, color='C3', ls='--', label=fr'universal $2T/\pi={UNIV:.3f}$')
ax.set_xscale('log', base=2); ax.set_xticks(L); ax.set_xticklabels([int(x) for x in L])
ax.set_xlabel('L'); ax.set_ylabel(r'helicity modulus $\Upsilon(L)$')
ax.set_title(r'Helicity modulus at $\beta=1.12$: BKT universal-jump check')
ax.legend(fontsize=9); ax.grid(alpha=0.3, which='both')
fig.tight_layout()
p = os.path.join(OUT, 'fig_app_helicity.pdf')
fig.savefig(p, bbox_inches='tight'); fig.savefig(p.replace('.pdf', '.png'), dpi=130, bbox_inches='tight')
print('saved ->', p, '(+ .png)')
