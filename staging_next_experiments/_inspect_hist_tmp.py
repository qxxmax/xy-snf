"""Temp helper: per-era W_var trajectories stored in the July production
ckpts (L=48, 96) -- was training converged at era 25?"""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(ROOT)
sys.path.insert(0, ROOT)

import torch
from snf_xy.loading import find_checkpoint

for L in (48, 96):
    p = find_checkpoint(L, 1.12, 0.10, method='O2')
    sd = torch.load(p, map_location='cpu', weights_only=False)
    h = sd.get('train_history', [])
    if not h:
        print(f'L={L}: no history')
        continue
    vals = [(e['era'], e['W_var'], e['lr']) for e in h]
    print(f'L={L} ({os.path.basename(p)}):')
    for era, wv, lr in vals:
        print(f'   era {era:2d}  W_var {wv:9.3f}  lr {lr:.5f}')
