"""Normalized autocorrelation function rho(t) vs MC step (lag), from the genuine
continuous chains (tau_int_series_L*.npz). Shows critical slowing down of local
MC (rho decays slower as L grows) vs SNF-IMH (rho decays to ~0 immediately)."""
import os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

OUT = 'figs_appendix'
os.makedirs(OUT, exist_ok=True)


def rho_of_t(series, maxlag):
    """series: (n_chains, n_save). Per-chain centered autocovariance, averaged
    over chains; normalized to rho(0)=1."""
    s = np.asarray(series, np.float64)
    nch, T = s.shape
    x = s - s.mean(axis=1, keepdims=True)
    var = np.mean(x * x)
    rho = np.ones(maxlag)
    for t in range(1, maxlag):
        rho[t] = np.mean(x[:, :T - t] * x[:, t:]) / max(var, 1e-30)
    return rho


Ls = [16, 32, 64, 128]
data = {L: np.load(f'tau_int_series_L{L}.npz') for L in Ls}
maxlag = 80
colors = {16: 'C0', 32: 'C1', 64: 'C2', 128: 'C3'}

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.5))

# (a) local-MC rho(t) for all L : critical slowing down
for L in Ls:
    r = rho_of_t(data[L]['M_loc'], maxlag)
    ax1.plot(range(maxlag), r, '-', color=colors[L], label=f'L={L}')
ax1.axhline(0, color='gray', lw=0.6)
ax1.set_xlabel('MC step (lag $t$)'); ax1.set_ylabel(r'$\rho_{|m|}(t)$')
ax1.set_title('(a) local-MC: autocorrelation grows with $L$ (CSD)')
ax1.legend(fontsize=9); ax1.grid(alpha=0.3)

# (b) SNF-IMH rho(t) for L=16,32,64 (IMH valid): much weaker L-dependence
for L in [16, 32, 64]:
    r = rho_of_t(data[L]['M_snf'], maxlag)
    ax2.plot(range(maxlag), r, '-', color=colors[L], label=f'L={L}')
ax2.axhline(0, color='gray', lw=0.6)
ax2.set_xlabel('MC step (lag $t$)'); ax2.set_ylabel(r'$\rho_{|m|}(t)$')
ax2.set_title(r'(b) SNF-IMH: faster decay, much weaker $L$-growth')
ax2.legend(fontsize=9); ax2.grid(alpha=0.3)
ax2.set_xlim(ax1.get_xlim()); ax2.set_ylim(ax1.get_ylim())

fig.tight_layout()
p = os.path.join(OUT, 'fig_app_autocorr_rho.pdf')
fig.savefig(p, bbox_inches='tight'); fig.savefig(p.replace('.pdf', '.png'), dpi=130, bbox_inches='tight')
print('saved ->', p, '(+ .png)')
# quick numbers
for L in Ls:
    r = rho_of_t(data[L]['M_loc'], maxlag)
    # lag where rho drops below 0.1
    below = np.where(r < 0.1)[0]
    t10 = int(below[0]) if len(below) else maxlag
    print(f'  local L={L:>3}: rho<0.1 at lag {t10}')
