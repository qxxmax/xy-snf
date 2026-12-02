import json, glob
import numpy as np

rows = []
for fp in sorted(glob.glob('eval_physics_L*.json')):
    d = json.load(open(fp)); L = d['L']
    for k, c in d['cells'].items():
        for ob in ['energy', 'mag', 'chi', 'cv', 'vortex']:
            rows.append((L, c['beta_tar'], c['gap'], ob,
                         c[f'pull_snf_{ob}'], c[f'pull_ne_{ob}'],
                         c['SNF']['ESS_frac'], c['NE']['ESS_frac']))

# worst SNF pulls
rows.sort(key=lambda r: -r[4])
print('Worst 12 SNF pulls:')
print(f'{"L":>4}{"bt":>6}{"gap":>5} {"obs":<7}{"pull_snf":>10}{"pull_ne":>10}'
      f'{"snf_ess":>10}{"ne_ess":>9}')
for r in rows[:12]:
    print(f'{r[0]:>4}{r[1]:>6.2f}{r[2]:>5.2f} {r[3]:<7}{r[4]:>10.1f}{r[5]:>10.1f}'
          f'{r[6]:>10.4f}{r[7]:>9.4f}')

# pull distribution by ESS bin
print('\nFraction of SNF obs within 3sigma, grouped by SNF ESS:')
for lo, hi in [(0.0, 0.02), (0.02, 0.1), (0.1, 0.3), (0.3, 1.01)]:
    sel = [r for r in rows if lo <= r[6] < hi]
    if sel:
        frac = np.mean([r[4] < 3 for r in sel])
        print(f'  ESS in [{lo:.2f},{hi:.2f}): n={len(sel):3d}  '
              f'frac<3sig={frac:.2f}')

# pull only for cells with decent ESS (>=0.05)
good = [r for r in rows if r[6] >= 0.05]
print(f'\nFor cells with SNF ESS>=0.05 ({len(good)} obs):')
ps = np.array([r[4] for r in good])
print(f'  median pull={np.median(ps):.2f} max={ps.max():.2f} '
      f'frac<3sig={np.mean(ps<3):.2f} frac<2sig={np.mean(ps<2):.2f}')
