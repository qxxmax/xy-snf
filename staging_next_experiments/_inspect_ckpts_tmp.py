"""Temp helper: dump metadata of the production bt=1.12 g=0.10 O2 ckpts."""
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(ROOT)
sys.path.insert(0, ROOT)

import torch
from snf_xy.loading import find_checkpoint

for L in (32, 48, 64, 96, 128):
    p = find_checkpoint(L, 1.12, 0.10, method='O2')
    if p is None:
        print(f'L={L}: NOT FOUND')
        continue
    sd = torch.load(p, map_location='cpu', weights_only=False)
    keys = ('method', 'kernel', 'L', 'beta0', 'beta_tar', 'n_step',
            'smearing_steps', 'shells', 'rho_max')
    meta = {k: sd.get(k) for k in keys}
    nh = len(sd.get('train_history', []))
    print(f'L={L}: {p}\n   {meta}  train_history_len={nh}')

# also the matrix jsons for var(W) at bt=1.12 g=0.10
for f in ('matrix_o2_L32.json', 'matrix_o2_L64.json'):
    if os.path.exists(f):
        d = json.load(open(f))
        c = d['cells'].get('bt1.120_g0.100')
        if c:
            for m in ('NE', 'O2'):
                if m in c:
                    r = c[m]
                    print(f'{f} {m}: varW={r["W_var"]:.2f} ESS={r["ESS_frac"]:.4f} '
                          f'n={r.get("n_samples")} train_s={r.get("train_time_s", 0):.0f}')
        cfg = d.get('config', {})
        print('   cfg:', {k: cfg.get(k) for k in ('n_step', 'smearing_steps', 'batch',
              'pool', 'n_meas', 'N_era', 'N_epoch', 'base_lr', 'rho_max', 'shells', 'kernel')})
