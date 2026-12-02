"""Export the final learned O(2)-smearing couplings from the saved local-XY-SNF
main-experiment checkpoints (ckpts_matrix_L*). CPU-only (no GPU). Writes a
compact per-cell summary to smearing_weights_summary.json and prints a table.

rho_k = rho_k_max * tanh(raw_k),  rho_k_max = rho_max_total / (n_shell * |shell|)
"""
import os, json, torch
import numpy as np

SHELL_SIZES = {'NN1': 4, 'NN4': 8, 'NN5': 4, 'NN6': 8}
DIRS = ['ckpts_matrix_L16', 'ckpts_matrix_L32', 'ckpts_matrix_L64', 'ckpts_matrix_L128']

rows = []
for d in DIRS:
    if not os.path.isdir(d):
        continue
    for f in sorted(x for x in os.listdir(d) if x.endswith('.pt')):
        ck = torch.load(os.path.join(d, f), map_location='cpu', weights_only=False)
        shells = ck.get('shells', 'NN1,NN4').split(',')
        n_sh = len(shells)
        rho_max_total = float(ck.get('rho_max', 0.24))
        rho_k_max = np.array([rho_max_total / (n_sh * SHELL_SIZES[s]) for s in shells])
        raws = [v for k, v in ck['flow_state'].items() if k.endswith('raw')]
        t = np.tanh(torch.stack(raws).numpy()).reshape(-1, n_sh)   # (layers*steps*2, n_sh)
        rho = t * rho_k_max
        row = {'L': ck.get('L'), 'beta_tar': round(float(ck.get('beta_tar')), 3),
               'beta0': round(float(ck.get('beta0')), 3), 'n_step': ck.get('n_step'),
               'shells': shells,
               'rho_mean_per_shell': [float(x) for x in rho.mean(0)],
               'rho_abs_mean': float(np.abs(rho).mean()),
               'n_smearing_layers': len(raws), 'ckpt': os.path.join(d, f)}
        rows.append(row)

rows.sort(key=lambda r: (r['L'], r['beta_tar'], r['beta0']))
print(f"{'L':>4} {'beta_tar':>9} {'beta0':>7}  {'rho_per_shell':>26}  {'|rho|mean':>10}")
for r in rows:
    sh = '[' + ', '.join(f'{x:.5f}' for x in r['rho_mean_per_shell']) + ']'
    print(f"{r['L']:>4} {r['beta_tar']:>9.3f} {r['beta0']:>7.3f}  {sh:>26}  {r['rho_abs_mean']:>10.5f}")

json.dump(rows, open('smearing_weights_summary.json', 'w'), indent=2)
print(f"\nsaved {len(rows)} cells -> smearing_weights_summary.json")
