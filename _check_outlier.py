"""Look at the outlier cell L=64 bt1.000_g0.100: W_mean shift, dF estimates, etc."""
import json

for L in [16, 32, 64, 128]:
    fp = f'eval_physics_L{L}.json'
    try:
        d = json.load(open(fp))
    except FileNotFoundError:
        continue
    for k, c in sorted(d['cells'].items(),
                          key=lambda kv:(kv[1]['beta_tar'], kv[1]['gap'])):
        ne = c['NE']; snf = c['SNF']
        print(f'L={L:3d}  {k:22s}  '
              f'NE: ess={ne["ESS_frac"]:.4f}, '
              f'<W>={ne["W_mean"]:.2f}+/-{ne.get("W_mean_err",0):.2f}, '
              f'var={ne["W_var"]:.2f}; '
              f'SNF: ess={snf["ESS_frac"]:.4f}, '
              f'<W>={snf["W_mean"]:.2f}+/-{snf.get("W_mean_err",0):.2f}, '
              f'var={snf["W_var"]:.2f}')
