import os, json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

OUT = 'figs_appendix'
os.makedirs(OUT, exist_ok=True)
res = json.load(open('eta_fixed_bkt.json'))
Ls = sorted(int(k) for k in res if str(k).isdigit())
L = np.array(Ls, float); lnL = np.log(L); lnlnL = np.log(np.log(L))


def col(name, key):
    return np.array([res[str(int(x))][name][key] for x in L])


def wlin(X, lny, s):
    W = np.diag(1.0 / s ** 2)
    cov = np.linalg.inv(X.T @ W @ X)
    beta = cov @ (X.T @ W @ lny)
    resid = lny - X @ beta
    return beta, cov, float(resid @ W @ resid)


fig, axes = plt.subplots(1, 3, figsize=(15, 4.6))

# (a) chi(L): pure power law, flag unreliable
ax = axes[0]
for name, c, mk, mf in [('ne', 'C1', 's', 'C1'), ('snf', 'C0', 'o', 'none')]:
    y = col(name, 'chi'); ye = col(name, 'chi_err')
    ax.errorbar(L, y, yerr=ye, fmt=mk, color=c, mfc=mf, capsize=3, label=name.upper())
Lf = np.linspace(L.min(), L.max(), 50)
y = col('snf', 'chi'); ye = col('snf', 'chi_err')
sl, ic = np.polyfit(lnL, np.log(y), 1, w=(y / ye))
ax.plot(Lf, np.exp(ic) * Lf ** sl, '-', color='C0', lw=1)
ax.plot(Lf, (y[0] / Lf[0] ** 1.75) * Lf ** 1.75, '--', color='gray', label=r'BKT $L^{7/4}$')
ax.set_xscale('log', base=2); ax.set_yscale('log')
ax.set_xticks(L); ax.set_xticklabels([int(x) for x in L])
ax.set_xlabel('L'); ax.set_ylabel(r'$\chi$')
ax.set_title(r'(a) $\chi(L)$ at $\beta=1.12$')
ax.legend(fontsize=8, loc='lower right'); ax.grid(alpha=0.3, which='both')

# (b) |m|(L): log-corrected fit, compatible with eta=1/4
ax = axes[1]
for name, c, mk, mf in [('ne', 'C1', 's', 'C1'), ('snf', 'C0', 'o', 'none')]:
    y = col(name, 'mag'); ye = col(name, 'mag_err')
    ax.errorbar(L, y, yerr=ye, fmt=mk, color=c, mfc=mf, capsize=3, label=name.upper())
# SNF log-corrected free fit: ln|m| = A - (eta/2) lnL + c ln(lnL)
y = col('snf', 'mag'); ye = col('snf', 'mag'); s = col('snf', 'mag_err') / y
X = np.vstack([np.ones_like(lnL), lnL, lnlnL]).T
beta, cov, chi2 = wlin(X, np.log(col('snf', 'mag')), s)
eta = -2 * beta[1]; eta_e = 2 * np.sqrt(cov[1, 1])
Lf = np.linspace(L.min(), L.max(), 80)
ax.plot(Lf, np.exp(beta[0] + beta[1] * np.log(Lf) + beta[2] * np.log(np.log(Lf))),
        '-', color='C0', lw=1.3, label=fr'SNF log-corr fit $\eta={eta:.3f}\pm{eta_e:.3f}$')
# fixed eta=1/4 + log fit (2-param) reference
b0 = -0.25 / 2
X2 = np.vstack([np.ones_like(lnL), lnlnL]).T
beta2, cov2, chi2b = wlin(X2, np.log(col('snf', 'mag')) - b0 * lnL, s)
ax.plot(Lf, np.exp(beta2[0] + b0 * np.log(Lf) + beta2[1] * np.log(np.log(Lf))),
        '--', color='C3', lw=1.2, label=r'fixed $\eta=1/4$ + log')
ax.set_xscale('log', base=2); ax.set_yscale('log')
ax.set_xticks(L); ax.set_xticklabels([int(x) for x in L])
ax.set_xlabel('L'); ax.set_ylabel(r'$\langle|m|\rangle$')
ax.set_title(r'(b) $\langle|m|\rangle(L)$: compatible with $\eta=1/4$')
ax.text(0.05, 0.05, fr'fix $\eta=1/4$: $\chi^2/$dof$={chi2b/ (len(L)-2):.2f}$''\n(compatible)',
        transform=ax.transAxes, fontsize=7.5, va='bottom',
        bbox=dict(boxstyle='round', fc='palegreen', alpha=0.6))
ax.legend(fontsize=7.5, loc='upper right'); ax.grid(alpha=0.3, which='both')

# (c) ESS(L): SNF stays usable, NE collapses
ax = axes[2]
ess_snf = col('snf', 'ess_frac'); ess_ne = np.maximum(col('ne', 'ess_frac'), 1e-5)
ax.plot(L, ess_snf, 'o-', color='C0', mfc='none', label='SNF')
ax.plot(L, ess_ne, 's--', color='C1', label='NE')
for x, e in zip(L, ess_snf):
    ax.annotate(f"{e:.3f}", (x, e), textcoords='offset points', xytext=(0, 6),
                fontsize=7, color='C0', ha='center')
ax.set_xscale('log', base=2); ax.set_yscale('log')
ax.set_xticks(L); ax.set_xticklabels([int(x) for x in L])
ax.set_xlabel('L'); ax.set_ylabel('reweighting ESS fraction')
ax.set_title('(c) ESS vs $L$: SNF usable, NE collapses')
ax.legend(fontsize=8); ax.grid(alpha=0.3, which='both')

fig.tight_layout()
p = os.path.join(OUT, 'fig_app_eta_precise.pdf')
fig.savefig(p, bbox_inches='tight'); fig.savefig(p.replace('.pdf', '.png'), dpi=130, bbox_inches='tight')
print('saved ->', p, '(+ .png)')
print(f"SNF |m| log-corr: eta={eta:.3f}+/-{eta_e:.3f} ; fix-1/4 chi2/dof={chi2b/(len(L)-2):.2f}")
