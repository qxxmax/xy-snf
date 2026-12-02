"""Temp helper: how close do trained rho_k sit to their invertibility caps?"""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(ROOT)
sys.path.insert(0, ROOT)

import numpy as np
import torch
from snf_xy.loading import find_checkpoint

for L in (32, 48, 64, 96):
    p = find_checkpoint(L, 1.12, 0.10, method='O2')
    sd = torch.load(p, map_location='cpu', weights_only=False)
    raws = [v for k, v in sd['flow_state'].items() if k.endswith('.raw')]
    # rho_k = rho_k_max * tanh(raw); caps for shells NN1(4), NN4(8), n_sh=2
    caps = np.array([0.24 / (2 * 4), 0.24 / (2 * 8)])
    fr = []
    for r in raws:
        t = torch.tanh(r).numpy()          # (sm, 2, n_sh) in [-1,1]
        fr.append(np.abs(t))
    fr = np.stack(fr)                       # (n_layer, sm, 2, n_sh)
    print(f'L={L}: n_layers={fr.shape[0]} | mean |tanh(raw)| per shell '
          f'{fr.mean(axis=(0, 1, 2)).round(3)} | max {fr.max(axis=(0, 1, 2)).round(3)} '
          f'| frac layers with |tanh|>0.9: {(fr > 0.9).mean(axis=(0, 1, 2)).round(3)}')
    # actual rho values
    rho = fr * caps
    print(f'      mean |rho_k| = {rho.mean(axis=(0, 1, 2)).round(4)}  '
          f'caps = {caps.round(4)}   worst-case |Z| = sum rho_max*|N_k| = '
          f'{(caps * np.array([4, 8])).sum():.3f}')

# multiseed studies
import json, glob
for d in ('crit112_multiseed_20260731', 'crit112_multiseed_20260802'):
    print(f'\n--- {d} ---')
    mf = os.path.join(d, 'queue_manifest.json')
    if os.path.exists(mf):
        print(open(mf).read()[:600])
    for f in sorted(glob.glob(os.path.join(d, '*.json'))):
        if 'manifest' not in f:
            print(f)
    qf = os.path.join(d, 'QUEUE_FAILED.txt')
    if os.path.exists(qf):
        print('FAILED:', open(qf).read()[:300])
