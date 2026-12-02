"""Physics validation as a few clean lines (replaces the pull heatmap):
trained-SNF reweighted observables (filled points + error bars) overlaid with the
independent third-party MC reference (open circles), vs beta_tar, per L.
No titles; panel tags top-left."""
import json, os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

OUT = 'figures_prd'
Ls = [16, 32, 64, 128]
BTS = [0.80, 1.00, 1.12, 1.25, 1.40]
colors = {16: 'C0', 32: 'C1', 64: 'C2', 128: 'C3'}


def tag(ax, s):
    ax.text(0.03, 0.95, s, transform=ax.transAxes, ha='left', va='top',
            fontsize=11, fontweight='bold',
            bbox=dict(boxstyle='round', fc='white', alpha=0.7, lw=0))


def snf_curve(L, key):
    cells = json.load(open(f'eval_physics_L{L}.json'))['cells']
    b, v, e = [], [], []
    for bt in BTS:
        cand = [c for c in cells.values() if round(c['beta_tar'], 2) == bt]
        if not cand:
            continue
        c = min(cand, key=lambda c: c['gap'])     # smallest window = best cell
        b.append(bt); v.append(c['SNF'][key]); e.append(c['SNF'][key + '_err'])
    return np.array(b), np.array(v), np.array(e)


def ref_lookup(L):
    for f in ['their_mc_L64_fair.json', 'their_mc_L128_fair.json', 'their_mc_L16_64.json']:
        if os.path.exists(f):
            d = json.load(open(f))
            if str(L) in d:
                return d[str(L)]
    return None


def ref_curve(L, key):
    r = ref_lookup(L)
    if r is None:
        return np.array([]), np.array([])
    b = sorted(float(k) for k in r)
    return np.array(b), np.array([r[f'{x:.2f}'][key] for x in b])


fig, axes = plt.subplots(1, 2, figsize=(11, 4.4))
for ax, key, lab in [(axes[0], 'mag', r'$\langle|m|\rangle$'), (axes[1], 'chi', r'$\chi$')]:
    for L in Ls:
        b, v, e = snf_curve(L, key)
        ax.errorbar(b, v, yerr=e, fmt='o-', color=colors[L], capsize=2, ms=5,
                    label=f'SNF L={L}')
        # MC reference only at the SAME beta_tar where the SNF has a cell
        r = ref_lookup(L)
        if r is not None and len(b):
            rv = [r[f'{bt:.2f}'][key] for bt in b if f'{bt:.2f}' in r]
            rb = [bt for bt in b if f'{bt:.2f}' in r]
            ax.plot(rb, rv, 's', color=colors[L], mfc='none', ms=8, mew=1.5)
    ax.axvline(1.12, color='gray', ls=':', lw=1)
    ax.set_xlabel(r'$\beta_{\rm tar}$'); ax.set_ylabel(lab); ax.grid(alpha=0.3)
tag(axes[0], '(a)'); tag(axes[1], '(b)')
# compact legend: lines = SNF (color=L); open squares = MC ref
from matplotlib.lines import Line2D
handles = [Line2D([0], [0], color=colors[L], marker='o', label=f'L={L}') for L in Ls]
handles.append(Line2D([0], [0], color='gray', marker='s', mfc='none', ls='none', label='MC ref'))
axes[0].legend(handles=handles, fontsize=8, ncol=2)
fig.tight_layout()
fig.savefig(f'{OUT}/fig_main_physics.pdf', bbox_inches='tight')
fig.savefig(f'{OUT}/fig_main_physics.png', dpi=130, bbox_inches='tight')
print('saved fig_main_physics (|m| & chi vs beta_tar, SNF + MC ref)')
