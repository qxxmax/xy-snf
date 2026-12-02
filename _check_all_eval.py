"""Snapshot current state of eval_physics_L*.json with gain analysis."""
import json, glob, os
for fp in sorted(glob.glob('eval_physics_L*.json')):
    d = json.load(open(fp))
    L = d['L']
    print(f'\n=== L={L}  ({len(d["cells"])} cells in {os.path.basename(fp)}) ===')
    print(f'{"cell":<22s} {"NE_ess":>10s} {"SNF_ess":>10s} {"gain":>8s} '
          f'{"NE_var":>10s} {"SNF_var":>10s} {"varW_ratio":>12s}')
    for k, c in sorted(d['cells'].items(),
                          key=lambda kv:(kv[1]['beta_tar'], kv[1]['gap'])):
        ne_ess = c['NE']['ESS_frac']
        snf_ess = c['SNF']['ESS_frac']
        gain = snf_ess / max(ne_ess, 1e-12)
        ne_var = c['NE']['W_var']
        snf_var = c['SNF']['W_var']
        var_ratio = ne_var / max(snf_var, 1e-12)
        print(f'{k:<22s} {ne_ess:>10.4f} {snf_ess:>10.4f} {gain:>6.1f}x '
              f'{ne_var:>10.2f} {snf_var:>10.2f} {var_ratio:>10.2f}x')
