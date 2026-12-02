#!/usr/bin/env python3
"""PRD-style comparison figure: local vs Wolff inner kernel vs CRAFT
training, for the trained SNF at L=16,32,64,128.

This pulls together the major architectural variants and shows how each
performs vs the volume."""
import json, os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from prd_style import apply, TWO_COL, ONE_COL, COLORS, remove_title

apply()
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'figures_prd')
os.makedirs(OUT, exist_ok=True)


def safe_load(path):
    if not os.path.exists(path): return None
    with open(path) as f: return json.load(f)


def main():
    # local SNF (n_step=64)
    local = {L: safe_load(f'eval_L{L}_v3.json') for L in [16, 32, 64, 96, 128, 256]}
    # Wolff SNF (n_step=64)
    wolff_paths = {16: 'eval_L16_wolff_v3.json',
                    32: 'eval_L32_wolff_correct_v3.json',
                    64: 'eval_L64_wolff_correct_v3.json'}
    wolff = {L: safe_load(p) for L, p in wolff_paths.items()}
    # CRAFT SNF
    craft_paths = {64: 'eval_L64_craft_v3.json',
                    128: 'eval_L128_craft_v3.json'}
    craft = {L: safe_load(p) for L, p in craft_paths.items()}

    Ls_local = [L for L in local if local[L]]
    Ls_wolff = [L for L in wolff if wolff[L]]
    Ls_craft = [L for L in craft if craft[L]]

    fig, axes = plt.subplots(1, 3, figsize=TWO_COL)

    # (a) NE-MCMC ESS_frac vs L (compares baselines, local kernel vs Wolff)
    ax = axes[0]
    if Ls_local:
        ne_l = [local[L]['NE']['ESS_frac'] for L in Ls_local]
        ax.plot(Ls_local, ne_l, 'o-', color=COLORS['blue'], ms=4,
                 mfc='white', mew=0.7, lw=1.0, label='NE-MCMC, local')
    if Ls_wolff:
        ne_w = [wolff[L]['NE']['ESS_frac'] for L in Ls_wolff]
        ax.plot(Ls_wolff, ne_w, 's-', color=COLORS['red'], ms=4,
                 mfc='white', mew=0.7, lw=1.0, label='NE-MCMC, Wolff')
    ax.set_xscale('log'); ax.set_yscale('log')
    ax.set_xlabel(r'$L$'); ax.set_ylabel(r'$\mathrm{ESS}_{\rm frac}$ (NE-MCMC)')
    ax.legend()

    # (b) trained SNF ESS_frac vs L for all 3 methods
    ax = axes[1]
    if Ls_local:
        snf_l = [local[L]['SNF']['ESS_frac'] for L in Ls_local]
        ax.plot(Ls_local, snf_l, 'o-', color=COLORS['blue'], ms=4,
                 mfc='white', mew=0.7, lw=1.0, label='SNF, local kernel')
    if Ls_wolff:
        snf_w = [wolff[L]['SNF']['ESS_frac'] for L in Ls_wolff]
        ax.plot(Ls_wolff, snf_w, 's-', color=COLORS['red'], ms=4,
                 mfc='white', mew=0.7, lw=1.0, label='SNF, Wolff kernel')
    if Ls_craft:
        snf_c = [craft[L]['SNF']['ESS_frac'] for L in Ls_craft]
        ax.plot(Ls_craft, snf_c, '^-', color=COLORS['green'], ms=4.5,
                 mfc='white', mew=0.7, lw=1.0, label='SNF, CRAFT (local)')
    ax.set_xscale('log'); ax.set_yscale('log')
    ax.set_xlabel(r'$L$'); ax.set_ylabel(r'$\mathrm{ESS}_{\rm frac}$ (SNF)')
    ax.legend()

    # (c) varW reduction ratio (NE varW / SNF varW) -- isolates the
    #     pure smearing-layer contribution, regardless of inner kernel
    ax = axes[2]
    if Ls_local:
        ratio_l = [local[L]['NE']['W_var'] / local[L]['SNF']['W_var']
                    for L in Ls_local]
        ax.plot(Ls_local, ratio_l, 'o-', color=COLORS['blue'], ms=4,
                 mfc='white', mew=0.7, lw=1.0, label='local kernel')
    if Ls_wolff:
        ratio_w = [wolff[L]['NE']['W_var'] / wolff[L]['SNF']['W_var']
                    for L in Ls_wolff]
        ax.plot(Ls_wolff, ratio_w, 's-', color=COLORS['red'], ms=4,
                 mfc='white', mew=0.7, lw=1.0, label='Wolff kernel')
    if Ls_craft:
        ratio_c = [craft[L]['NE']['W_var'] / craft[L]['SNF']['W_var']
                    for L in Ls_craft]
        ax.plot(Ls_craft, ratio_c, '^-', color=COLORS['green'], ms=4.5,
                 mfc='white', mew=0.7, lw=1.0, label='CRAFT (local)')
    ax.axhline(1.0, color=COLORS['gray'], ls='--', lw=0.6)
    ax.axhline(2.0, color=COLORS['gray'], ls=':', lw=0.5)
    ax.set_xscale('log')
    ax.set_xlabel(r'$L$')
    ax.set_ylabel(r'var$(W)_{\rm NE}/$var$(W)_{\rm SNF}$')
    ax.legend()

    remove_title(*axes)
    fig.tight_layout(pad=0.3)
    fig.savefig(os.path.join(OUT, 'fig_kernel_craft_compare.pdf'))
    fig.savefig(os.path.join(OUT, 'fig_kernel_craft_compare.png'), dpi=300)
    print(f'saved fig_kernel_craft_compare')


if __name__ == '__main__':
    main()
