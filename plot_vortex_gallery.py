"""Real-configuration snapshot gallery across the BKT crossover.

Thermalizes genuine local-MC (Metropolis + overrelaxation, annealed from a
hot start) XY configurations at the SAME beta_tar grid nodes used
throughout the paper (0.80, 1.00, 1.12, 1.25, 1.40), then draws the actual
spin field as a quiver plot (arrow angle/colour = theta_x) with vortices
(+1, filled red circle) and antivortices (-1, filled blue circle) marked
at their plaquette from the real winding number -- no schematic, no
cartoon. One beta per panel, label only underneath, no titles.
"""
import math, os
import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

import sys
sys.path.insert(0, os.path.dirname(__file__))
from snf_xy.physics import wrap_angle
from snf_xy.mc_local import local_thermalize, local_sweep
from snf_xy.montecarlo import checkerboard_masks

OUT = 'figures_prd'
os.makedirs(OUT, exist_ok=True)

device = 'cpu'
dtype = torch.float32
torch.manual_seed(0)

L = 32
BETAS = [0.80, 1.00, 1.12, 1.25, 1.40]
POOL = 8            # thermalize a small pool per beta, pick the most "typical" one
N_THERM = 40 * L     # generous: anneal from beta_start=0.4 then equilibrate at beta
N_EXTRA_SWEEPS = 60  # extra decorrelation sweeps after local_thermalize


def vortex_map(theta):
    """theta: (L,L) -> integer winding array (L,L), q in {-1,0,+1} per plaquette."""
    t = theta.unsqueeze(0)
    dx = wrap_angle(torch.roll(t, -1, dims=2) - t)
    dy = wrap_angle(torch.roll(t, -1, dims=1) - t)
    dx_y = wrap_angle(torch.roll(t, (-1, -1), dims=(1, 2)) - torch.roll(t, -1, dims=1))
    dy_x = wrap_angle(torch.roll(t, (-1, -1), dims=(1, 2)) - torch.roll(t, -1, dims=2))
    plaq = dx + dy_x - dx_y - dy
    winding = torch.round(plaq / (2 * math.pi))
    return winding[0].cpu().numpy()


def pick_typical(pool_theta, masks, beta):
    """Among a small pool, return the configuration whose vortex COUNT is
    closest to the pool median -- avoids cherry-picking a lucky outlier."""
    counts = []
    for i in range(pool_theta.shape[0]):
        w = vortex_map(pool_theta[i])
        counts.append(int(np.abs(w).sum()))
    counts = np.array(counts)
    med = np.median(counts)
    j = int(np.argmin(np.abs(counts - med)))
    return pool_theta[j]


masks = checkerboard_masks(L, L, device, dtype)
configs = {}
for beta in BETAS:
    pool = local_thermalize(POOL, L, beta, 1.0, device, dtype, n_therm=N_THERM, n_or=2)
    delta = min(math.pi, 2.0 / max(beta, 0.2))
    for _ in range(N_EXTRA_SWEEPS):
        pool = local_sweep(pool, beta, 1.0, delta, masks, n_or=2)
    configs[beta] = pick_typical(pool, masks, beta)
    nv = int(np.abs(vortex_map(configs[beta])).sum())
    print(f'beta={beta:.2f}  T={1/beta:.3f}  vortices+antivortices = {nv}')

fig, axes = plt.subplots(1, len(BETAS), figsize=(2.6 * len(BETAS), 3.0))
X, Y = np.meshgrid(np.arange(L), np.arange(L))
for ax, beta in zip(axes, BETAS):
    theta = configs[beta].cpu().numpy()
    U, V = np.cos(theta), np.sin(theta)
    ax.quiver(X, Y, U, V, theta, cmap='hsv', clim=(-math.pi, math.pi),
              pivot='mid', scale=38, width=0.010, headwidth=3.2)
    w = vortex_map(configs[beta])
    ys, xs = np.where(w > 0.5)
    ax.plot(xs + 0.5, ys + 0.5, 'o', color='red', ms=5, mec='k', mew=0.4, label='vortex (+1)')
    ys, xs = np.where(w < -0.5)
    ax.plot(xs + 0.5, ys + 0.5, 'o', color='blue', ms=5, mec='k', mew=0.4, label='antivortex (-1)')
    ax.set_xlim(-0.5, L - 0.5); ax.set_ylim(-0.5, L - 0.5)
    ax.set_xticks([]); ax.set_yticks([]); ax.set_aspect('equal')
    for spine in ax.spines.values():
        spine.set_visible(True); spine.set_color('0.6')
    ax.set_xlabel(rf'$\beta={beta:.2f}$' + '\n' + rf'$T={1/beta:.2f}$', fontsize=10)

handles, labels = axes[0].get_legend_handles_labels()
if not handles:
    from matplotlib.lines import Line2D
    handles = [Line2D([0], [0], marker='o', color='w', mfc='red', mec='k', ms=6, label='vortex (+1)'),
               Line2D([0], [0], marker='o', color='w', mfc='blue', mec='k', ms=6, label='antivortex (-1)')]
    labels = ['vortex (+1)', 'antivortex (-1)']
fig.legend(handles, labels, loc='upper center', ncol=2, fontsize=9,
           bbox_to_anchor=(0.5, 1.06), frameon=False)
fig.tight_layout()
fig.savefig(f'{OUT}/fig_vortex_gallery.pdf', bbox_inches='tight')
fig.savefig(f'{OUT}/fig_vortex_gallery.png', dpi=160, bbox_inches='tight')
print('saved fig_vortex_gallery (L=%d, betas=%s)' % (L, BETAS))
