"""Redraw MAIN figures with a clean narrative and NO titles.
  fig_main_ess.pdf     - ESS-gain & SNF-ESS heatmaps over (L, beta_tar)
  fig_main_span3.pdf   - local-SMC span: |m|, chi, SMC-ESS vs beta
Panel labels are small top-left tags; all explanation goes in the caption.

NOTE: the physics-pull heatmap (fig_main_pull) was dropped per user request
(2026-07-02) -- the per-observable pull is already conveyed by the outlined
markers in fig_physics_observables.pdf / fig:physics, so a separate heatmap
was judged redundant.
"""
import json, os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm

OUT = 'figures_prd'
os.makedirs(OUT, exist_ok=True)
Ls = [16, 32, 64, 128]
BTS = [0.80, 1.00, 1.12, 1.25, 1.40]


def tag(ax, s, loc='tl'):
    x, y, ha, va = (0.03, 0.95, 'left', 'top') if loc == 'tl' else (0.97, 0.95, 'right', 'top')
    ax.text(x, y, s, transform=ax.transAxes, ha=ha, va=va, fontsize=11,
            fontweight='bold', bbox=dict(boxstyle='round', fc='white', alpha=0.7, lw=0))


# ============ FIG 1: ESS-gain & SNF-ESS heatmaps ============
gain = np.full((4, 5), np.nan); essS = np.full((4, 5), np.nan)
for i, L in enumerate(Ls):
    cells = json.load(open(f'matrix_o2_L{L}.json'))['cells']
    for j, bt in enumerate(BTS):
        cand = [c for c in cells.values() if round(c['beta_tar'], 2) == bt]
        if not cand:
            continue
        c = min(cand, key=lambda c: c['gap'])  # smallest window = best cell
        gain[i, j] = c['O2']['ESS_frac'] / max(c['NE']['ESS_frac'], 1e-9)
        essS[i, j] = c['O2']['ESS_frac']

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 3.9))
cmap = plt.cm.viridis.copy(); cmap.set_bad('0.85')
im1 = ax1.imshow(np.ma.masked_invalid(gain), aspect='auto', cmap=cmap,
                 norm=LogNorm(vmin=1, vmax=np.nanmax(gain)))
for i in range(4):
    for j in range(5):
        if not np.isnan(gain[i, j]):
            ax1.text(j, i, f'{gain[i,j]:.0f}', ha='center', va='center',
                     color='w' if gain[i, j] > 8 else 'k', fontsize=8)
ax1.set_xticks(range(5)); ax1.set_xticklabels(BTS); ax1.set_yticks(range(4)); ax1.set_yticklabels(Ls)
ax1.set_xlabel(r'$\beta_{\rm tar}$'); ax1.set_ylabel('L'); tag(ax1, '(a)')
fig.colorbar(im1, ax=ax1, label=r'ESS$_{\rm SNF}$/ESS$_{\rm NE}$')

im2 = ax2.imshow(np.ma.masked_invalid(essS), aspect='auto', cmap=cmap, vmin=0, vmax=1)
for i in range(4):
    for j in range(5):
        if not np.isnan(essS[i, j]):
            ax2.text(j, i, f'{essS[i,j]:.2f}', ha='center', va='center',
                     color='w' if essS[i, j] < 0.5 else 'k', fontsize=8)
ax2.set_xticks(range(5)); ax2.set_xticklabels(BTS); ax2.set_yticks(range(4)); ax2.set_yticklabels(Ls)
ax2.set_xlabel(r'$\beta_{\rm tar}$'); ax2.set_ylabel('L'); tag(ax2, '(b)')
fig.colorbar(im2, ax=ax2, label=r'ESS$_{\rm frac}$ (SNF)')
fig.tight_layout()
fig.savefig(f'{OUT}/fig_main_ess.pdf', bbox_inches='tight')
fig.savefig(f'{OUT}/fig_main_ess.png', dpi=130, bbox_inches='tight'); plt.close(fig)
print('saved fig_main_ess')

# ============ FIG 2: local-SMC span (|m|, chi, ESS) vs beta ============
fig, axes = plt.subplots(1, 3, figsize=(13, 4))
colors = {16: 'C0', 32: 'C1', 64: 'C2', 128: 'C3'}
for L in Ls:
    f = f'span_smc_L{L}.json'
    if not os.path.exists(f):
        continue
    c = json.load(open(f)).get('curve')
    b = np.array(sorted(float(x) for x in c))
    mag = np.array([c[str(x)]['mag'] for x in b])
    chi = np.array([c[str(x)]['chi'] for x in b])
    ess = np.array([c[str(x)]['ess_frac'] for x in b])
    from scipy.ndimage import uniform_filter1d
    ess_s = uniform_filter1d(ess, size=15, mode='nearest')  # SMC resampling makes raw ESS sawtooth
    axes[0].plot(b, mag, '-', color=colors[L], label=f'L={L}')
    axes[1].plot(b, chi, '-', color=colors[L], label=f'L={L}')
    axes[2].plot(b, ess_s, '-', color=colors[L], label=f'L={L}')
for ax in axes:
    ax.axvline(1.12, color='gray', ls=':', lw=1)
    ax.set_xlabel(r'$\beta$'); ax.grid(alpha=0.3)
axes[0].set_ylabel(r'$\langle|m|\rangle$'); tag(axes[0], '(a)')
axes[1].set_ylabel(r'$\chi$'); tag(axes[1], '(b)')
axes[2].set_ylabel('SMC ESS fraction (smoothed)'); tag(axes[2], '(c)')
axes[0].legend(fontsize=8)
fig.tight_layout()
fig.savefig(f'{OUT}/fig_main_span3.pdf', bbox_inches='tight')
fig.savefig(f'{OUT}/fig_main_span3.png', dpi=130, bbox_inches='tight'); plt.close(fig)
print('saved fig_main_span3')
