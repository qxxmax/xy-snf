#!/usr/bin/env python3
"""Make the PRD-style ESS/var(W)/gain heatmaps over the (beta_tar, gap) grid
for several L sizes.

Reads matrix_o2_L*.json (one cell per (beta_tar, gap)) and produces:
  fig_matrix_heatmap_grid.pdf      ESS_frac (SNF) heatmap, 1 row x 4 cols
  fig_matrix_gain_grid.pdf         ESS_gain (SNF/NE) heatmap
  fig_matrix_varW_grid.pdf         var(W) (SNF) heatmap

Each heatmap shares a colorbar across L for direct comparison.
"""
import json, os
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from prd_style import apply, TWO_COL, TWO_COL_TALL, COLORS

apply()

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, 'figures_prd')
os.makedirs(OUT, exist_ok=True)

# Prefer the complete L=16 file from matrix_runs_20260607 if present
SOURCES = {
    16:  ['matrix_runs_20260607/matrix_o2_L16_full.json',
          'matrix_o2_L16.json'],
    32:  ['matrix_o2_L32.json'],
    64:  ['matrix_o2_L64.json'],
    128: ['matrix_o2_L128.json'],
}


def load(L):
    for fp in SOURCES[L]:
        full = os.path.join(HERE, fp)
        if os.path.isfile(full):
            with open(full) as f:
                return json.load(f), fp
    raise SystemExit(f'no matrix json for L={L}')


def extract(data, method='O2'):
    """returns (beta_tars (sorted), gaps (sorted), Z) with NaN where missing"""
    bts = sorted({c['beta_tar'] for c in data['cells'].values()})
    gs  = sorted({c['gap']      for c in data['cells'].values()},
                  reverse=True)  # large gap on top
    Z = np.full((len(gs), len(bts)), np.nan)
    for c in data['cells'].values():
        if method not in c: continue
        i = gs.index(c['gap']); j = bts.index(c['beta_tar'])
        Z[i, j] = c[method]['ESS_frac']
    return bts, gs, Z


def extract_gain(data):
    bts = sorted({c['beta_tar'] for c in data['cells'].values()})
    gs  = sorted({c['gap']      for c in data['cells'].values()}, reverse=True)
    Z = np.full((len(gs), len(bts)), np.nan)
    for c in data['cells'].values():
        if 'O2' not in c or 'NE' not in c: continue
        i = gs.index(c['gap']); j = bts.index(c['beta_tar'])
        ne = c['NE']['ESS_frac']; o2 = c['O2']['ESS_frac']
        if ne > 1e-6:
            Z[i, j] = o2 / ne
    return bts, gs, Z


def extract_varw(data, method='O2'):
    bts = sorted({c['beta_tar'] for c in data['cells'].values()})
    gs  = sorted({c['gap']      for c in data['cells'].values()}, reverse=True)
    Z = np.full((len(gs), len(bts)), np.nan)
    for c in data['cells'].values():
        if method not in c: continue
        i = gs.index(c['gap']); j = bts.index(c['beta_tar'])
        Z[i, j] = c[method]['W_var']
    return bts, gs, Z


def heatmap_grid(extractor, vmin, vmax, cmap, cbar_label, savepath,
                  log=False, fmt='.3f'):
    Ls = [16, 32, 64, 128]
    fig, axes = plt.subplots(1, 4, figsize=TWO_COL, sharey=False)
    norm = (mcolors.LogNorm(vmin=vmin, vmax=vmax) if log
              else mcolors.Normalize(vmin=vmin, vmax=vmax))
    im = None
    for ax, L in zip(axes, Ls):
        data, src = load(L)
        bts, gs, Z = extractor(data)
        im = ax.imshow(Z, aspect='auto', origin='upper', cmap=cmap, norm=norm,
                        extent=(0, len(bts), 0, len(gs)))
        # annotate
        for i in range(len(gs)):
            for j in range(len(bts)):
                v = Z[i, j]
                if not np.isnan(v):
                    txtcol = 'white' if (
                        (log and v > np.sqrt(vmin * vmax))
                        or (not log and v > 0.5 * (vmin + vmax))
                    ) else 'black'
                    ax.text(j + 0.5, len(gs) - i - 0.5, f'{v:{fmt}}',
                              ha='center', va='center', fontsize=6.5,
                              color=txtcol)
        ax.set_xticks(np.arange(len(bts)) + 0.5)
        ax.set_xticklabels([f'{b:.2f}' for b in bts], rotation=0)
        ax.set_yticks(np.arange(len(gs)) + 0.5)
        ax.set_yticklabels([f'{g:.2f}' for g in gs])
        ax.set_xlabel(r'$\beta_{\rm tar}$')
        if L == 16: ax.set_ylabel(r'$\Delta\beta$')
        ax.text(0.02, 0.98, f'$L={L}$', transform=ax.transAxes,
                  ha='left', va='top', fontsize=8.5,
                  bbox=dict(boxstyle='round,pad=0.18',
                            facecolor='white', edgecolor='0.5', linewidth=0.4))
    cbar = fig.colorbar(im, ax=axes.tolist(), shrink=0.85, pad=0.015,
                          aspect=25)
    cbar.set_label(cbar_label)
    fig.savefig(savepath + '.pdf')
    fig.savefig(savepath + '.png')
    plt.close(fig)
    print(f'wrote {savepath}.pdf')


def main():
    # 1. SNF ESS_frac (log)
    heatmap_grid(lambda d: extract(d, 'O2'),
                   vmin=2e-3, vmax=1.0, cmap='viridis',
                   cbar_label=r'$\mathrm{ESS}_{\rm frac}$ (SNF, O$_2$)',
                   savepath=os.path.join(OUT, 'fig_matrix_heatmap_grid'),
                   log=True, fmt='.3f')
    # 2. ESS gain (linear, 1..50x)
    heatmap_grid(extract_gain,
                   vmin=1.0, vmax=200.0, cmap='plasma',
                   cbar_label=r'ESS gain $\equiv$ ESS$_{\rm SNF}/$ESS$_{\rm NE}$',
                   savepath=os.path.join(OUT, 'fig_matrix_gain_grid'),
                   log=True, fmt='.1f')
    # 3. var(W)
    heatmap_grid(lambda d: extract_varw(d, 'O2'),
                   vmin=0.1, vmax=200.0, cmap='magma',
                   cbar_label=r'$\mathrm{var}(W)$ (SNF, O$_2$)',
                   savepath=os.path.join(OUT, 'fig_matrix_varW_grid'),
                   log=True, fmt='.2f')


if __name__ == '__main__':
    main()
