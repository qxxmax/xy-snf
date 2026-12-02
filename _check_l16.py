import json
d = json.load(open('eval_physics_L16.json'))
print(f'L=16 cells so far: {len(d["cells"])}')
for k, c in d['cells'].items():
    g = c['SNF']['ESS_frac'] / max(c['NE']['ESS_frac'], 1e-12)
    pull_chi = c.get('pull_snf_chi', float('nan'))
    pull_m = c.get('pull_snf_mag', float('nan'))
    print(f'  {k:22s}  NE={c["NE"]["ESS_frac"]:.4f}  '
          f'SNF={c["SNF"]["ESS_frac"]:.4f}  '
          f'gain={g:5.1f}x  '
          f'pull(|m|)={pull_m:.1f}  pull(chi)={pull_chi:.1f}')
