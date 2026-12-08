"""Real SNF-GENERATED configuration snapshot gallery across the BKT crossover.

Loads our own trained O(2)-SNF checkpoints at the beta_tar grid nodes used
throughout the paper (0.80, 1.00, 1.12, 1.25, 1.40), draws one configuration
from the actual reweighted flow output (importance-resampled, i.e. exactly
the target-distribution sample the flow produces -- not a schematic and not
a plain local-MC reference), and plots the real spin field (quiver, colour
= theta_x) with vortices (+1, red) / antivortices (-1, blue) marked at their
true plaquette position from the winding number. One beta per panel, label
only underneath (no titles). No single L has a trained checkpoint at every
node, so each panel uses the LARGEST-L checkpoint available at that
beta_tar (gap=0.10, i.e. the narrowest / best-ESS window per our
convention); the panel label states both beta and L for transparency.
"""
import math, os, glob
import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

import sys
sys.path.insert(0, os.path.dirname(__file__))
from snf_xy.physics import XYAction, wrap_angle
from snf_xy.mc_local import local_thermalize, init_update_local
from snf_xy.flow import make_SNF
from snf_xy.smearing_o2 import XYStoutSmearingO2

OUT = 'figures_prd'
os.makedirs(OUT, exist_ok=True)

device = 'cuda' if torch.cuda.is_available() else 'cpu'
dtype = torch.float32
torch.manual_seed(0)

BETAS = [0.80, 1.00, 1.12, 1.25, 1.40]
GAP = 0.10
N_STEP = 64
POOL = 64  # small importance-weighted pool per node; pick one via resampling


def find_ckpt(bt, prefer_L=None):
    """Checkpoint with this beta_tar and gap=0.10; prefer_L first if given,
    else the largest available L."""
    order = ([prefer_L] if prefer_L else []) + [128, 64, 32, 16]
    for L in order:
        for tag in ['ckpts_matrix_L%d' % L, 'ckpts_matrix_retrain_L%d' % L]:
            p = os.path.join(tag, f'snf_O2_L{L}_bt{bt:.3f}_g{GAP:.3f}.pt')
            p2 = os.path.join(tag, f'snf_O2_local_L{L}_bt{bt:.3f}_g{GAP:.3f}.pt')
            for cand in (p, p2):
                if os.path.exists(cand):
                    return L, cand
    return None, None


def load_flow(ckpt_path, L, b0, bt, device, dtype):
    sd = torch.load(ckpt_path, map_location=device, weights_only=False)
    ms = sd['smearing_steps']; rho_max = sd.get('rho_max', 0.24)
    shells = tuple(sd['shells'].split(','))
    action = XYAction(2)
    betas = torch.linspace(b0 + (bt - b0) / N_STEP, bt, N_STEP, device=device, dtype=dtype)
    update = init_update_local(L, L, device, dtype, n_or=2)

    def sf():
        return XYStoutSmearingO2(L, L, 2, device, dtype, smearing_steps=ms,
                                  shells=shells, rho_max_total=rho_max)
    flow = make_SNF(betas, action, update, sf, device)
    flow.load_state_dict(sd['flow_state'])
    flow.eval()
    return flow, action, betas


def vortex_map(theta):
    t = theta.unsqueeze(0)
    dx = wrap_angle(torch.roll(t, -1, dims=2) - t)
    dy = wrap_angle(torch.roll(t, -1, dims=1) - t)
    dx_y = wrap_angle(torch.roll(t, (-1, -1), dims=(1, 2)) - torch.roll(t, -1, dims=1))
    dy_x = wrap_angle(torch.roll(t, (-1, -1), dims=(1, 2)) - torch.roll(t, -1, dims=2))
    plaq = dx + dy_x - dx_y - dy
    winding = torch.round(plaq / (2 * math.pi))
    return winding[0].cpu().numpy()


PREFER_L = 16  # now that L=16 covers all 5 nodes, use it everywhere for a
               # visually consistent (same-lattice) gallery

panels = []
for bt in BETAS:
    L, ckpt = find_ckpt(bt, prefer_L=PREFER_L)
    if ckpt is None:
        print(f'!! no checkpoint for beta_tar={bt}, skipping'); continue
    b0 = bt - GAP
    flow, action, betas = load_flow(ckpt, L, b0, bt, device, dtype)
    with torch.no_grad():
        pool = local_thermalize(POOL, L, b0, 1.0, device, dtype, n_therm=max(800, 30 * L), n_or=2)
        s0 = action(pool, b0)
        xo, w, *_ = flow(pool, s0)
        # importance-reweighted draw: exactly the distribution the SNF+reweighting
        # procedure targets (not a raw/unweighted flow sample)
        logw = -(w - w.max())
        q = torch.softmax(logw, dim=0)
        j = int(torch.multinomial(q, 1).item())
        cfg = xo[j].detach()
    nv = int(np.abs(vortex_map(cfg)).sum())
    print(f'beta_tar={bt:.2f}  L={L}  ckpt={os.path.basename(ckpt)}  '
          f'ESS={float((q**2).sum().reciprocal())/POOL:.3f}  vortices+antivortices={nv}')
    panels.append((bt, L, cfg))

fig, axes = plt.subplots(1, len(panels), figsize=(2.8 * len(panels), 3.1))
if len(panels) == 1:
    axes = [axes]
for ax, (bt, L, cfg) in zip(axes, panels):
    theta = cfg.cpu().numpy()
    X, Y = np.meshgrid(np.arange(L), np.arange(L))
    U, V = np.cos(theta), np.sin(theta)
    ax.quiver(X, Y, U, V, theta, cmap='hsv', clim=(-math.pi, math.pi),
              pivot='mid', scale=1.35 * L, width=0.012 * 32 / L, headwidth=3.2)
    w = vortex_map(cfg)
    ys, xs = np.where(w > 0.5)
    ax.plot(xs + 0.5, ys + 0.5, 'o', color='red', ms=5, mec='k', mew=0.4, label='vortex (+1)')
    ys, xs = np.where(w < -0.5)
    ax.plot(xs + 0.5, ys + 0.5, 'o', color='blue', ms=5, mec='k', mew=0.4, label='antivortex (-1)')
    ax.set_xlim(-0.5, L - 0.5); ax.set_ylim(-0.5, L - 0.5)
    ax.set_xticks([]); ax.set_yticks([]); ax.set_aspect('equal')
    for spine in ax.spines.values():
        spine.set_visible(True); spine.set_color('0.6')
    ax.set_xlabel(rf'$\beta={bt:.2f}$' + '\n' + rf'$T={1/bt:.2f}$, $L={L}$', fontsize=10)

from matplotlib.lines import Line2D
handles = [Line2D([0], [0], marker='o', color='w', mfc='red', mec='k', ms=6, label='vortex (+1)'),
           Line2D([0], [0], marker='o', color='w', mfc='blue', mec='k', ms=6, label='antivortex (-1)')]
fig.legend(handles=handles, loc='upper center', ncol=2, fontsize=9,
           bbox_to_anchor=(0.5, 1.08), frameon=False)
fig.tight_layout()
fig.savefig(f'{OUT}/fig_vortex_gallery_snf.pdf', bbox_inches='tight')
fig.savefig(f'{OUT}/fig_vortex_gallery_snf.png', dpi=160, bbox_inches='tight')
print('saved fig_vortex_gallery_snf')
