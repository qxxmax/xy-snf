"""Aggregate real numbers for the paper prose."""
import json, glob
import numpy as np

cells = []
for fp in sorted(glob.glob('eval_physics_L*.json')):
    d = json.load(open(fp))
    for k, c in d['cells'].items():
        cells.append(c)

gains, varw_ratio = [], []
pulls_snf, pulls_ne = [], []
for c in cells:
    ne, snf = c['NE'], c['SNF']
    gains.append(snf['ESS_frac'] / max(ne['ESS_frac'], 1e-12))
    varw_ratio.append(ne['W_var'] / max(snf['W_var'], 1e-12))
    for k in ['energy', 'mag', 'chi', 'cv', 'vortex']:
        pulls_snf.append(c[f'pull_snf_{k}'])
        pulls_ne.append(c[f'pull_ne_{k}'])

gains = np.array(gains); varw_ratio = np.array(varw_ratio)
pulls_snf = np.array(pulls_snf); pulls_ne = np.array(pulls_ne)

print(f'n_cells = {len(cells)}')
print(f'ESS gain: min={gains.min():.1f} median={np.median(gains):.1f} '
      f'max={gains.max():.1f}')
print(f'var(W) reduction: min={varw_ratio.min():.2f} '
      f'median={np.median(varw_ratio):.2f} max={varw_ratio.max():.2f}')
print(f'pull SNF: median={np.median(pulls_snf):.2f} '
      f'max={pulls_snf.max():.2f}  frac<3sig={np.mean(pulls_snf<3):.3f} '
      f'frac<1sig={np.mean(pulls_snf<1):.3f}')
print(f'pull NE : median={np.median(pulls_ne):.2f} '
      f'max={pulls_ne.max():.2f}  frac<3sig={np.mean(pulls_ne<3):.3f}')

# Best cell per L
print('\nBest (highest-gain) cell per L:')
for L in [16, 32, 64, 128]:
    fp = f'eval_physics_L{L}.json'
    d = json.load(open(fp))
    best = max(d['cells'].values(),
               key=lambda c: c['SNF']['ESS_frac'] / max(c['NE']['ESS_frac'], 1e-12))
    g = best['SNF']['ESS_frac'] / max(best['NE']['ESS_frac'], 1e-12)
    print(f'  L={L:3d}  bt={best["beta_tar"]:.2f} g={best["gap"]:.2f}  '
          f'gain={g:.1f}x  NE_ess={best["NE"]["ESS_frac"]:.4f} '
          f'SNF_ess={best["SNF"]["ESS_frac"]:.4f}')

# Highest SNF ESS per L
print('\nHighest SNF ESS per L:')
for L in [16, 32, 64, 128]:
    d = json.load(open(f'eval_physics_L{L}.json'))
    best = max(d['cells'].values(), key=lambda c: c['SNF']['ESS_frac'])
    print(f'  L={L:3d}  bt={best["beta_tar"]:.2f} g={best["gap"]:.2f}  '
          f'SNF_ess={best["SNF"]["ESS_frac"]:.4f}')
