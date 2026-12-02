#!/usr/bin/env python3
"""Certified and realized transport bounds from the production checkpoints.

For each trained O(2) SNF checkpoint at beta_tar=1.12, gap=0.10:
  rho_{k,l,s,e} = rho_k_max * tanh(raw_{l,s,e,k}),
  rho_k_max     = rho_max_total / (n_sh * |N_k|)   (smearing_o2.py),
  R_max(l,s,e)  = sum_k |rho_k| * |N_k|            (worst-case |Z_x|),
  delta_max     = arcsin(R_max)                    (max |theta' - theta|).

The arcsin follows from |arg(1 + w)| <= arcsin(|w|) for |w| < 1 (the image
of the unit vector under w-shift stays in a disk of radius |w| around 1).

Outputs ckpt_bounds.json: per-L global max R, per-substep delta table,
per-layer margins (sum of the four substep deltas), and the certified
parameterization bound arcsin(0.24).
"""
import json
import math
import os
import sys

import numpy as np
import torch

XY_ROOT = r'D:\thermohmcsnf2d\xy_snf'
sys.path.insert(0, XY_ROOT)
from snf_xy.loading import find_checkpoint  # noqa: E402

SHELL_SIZES = {'NN1': 4, 'NN4': 8, 'NN5': 4, 'NN6': 8}


def bounds_for_ckpt(path):
    sd = torch.load(path, map_location='cpu', weights_only=False)
    shells = sd['shells'].split(',')
    n_sh = len(shells)
    rho_max_total = sd.get('rho_max', 0.24)
    sizes = np.array([SHELL_SIZES[s] for s in shells], dtype=np.float64)
    rho_k_max = rho_max_total / (n_sh * sizes)

    raws = []
    state = sd['flow_state']
    for key in sorted(state.keys(), key=lambda s: int(s.split('.')[1])):
        if key.endswith('.raw'):
            raws.append((int(key.split('.')[1]), state[key].numpy()))
    layers = []
    R_global = 0.0
    for lidx, raw in raws:                      # raw: (sm, eo, n_sh)
        rho = rho_k_max[None, None, :] * np.tanh(raw)
        R_sub = (np.abs(rho) * sizes[None, None, :]).sum(axis=2)  # (sm, eo)
        delta_sub = np.arcsin(np.clip(R_sub, 0.0, 1.0))
        layers.append({
            'layer_index': lidx,
            'rho': rho.tolist(),
            'R_substep': R_sub.tolist(),
            'delta_substep': delta_sub.tolist(),
            'layer_margin_2dmax': float(2.0 * delta_sub.max()),
            'layer_margin_sum4': float(delta_sub.sum()),
        })
        R_global = max(R_global, float(R_sub.max()))
    delta_global = math.asin(R_global)
    return {
        'ckpt': path,
        'shells': sd['shells'],
        'rho_max_total': float(rho_max_total),
        'rho_k_max': rho_k_max.tolist(),
        'n_transport_layers': len(raws),
        'smearing_steps': int(sd.get('smearing_steps', 2)),
        'R_max_realized': R_global,
        'delta_max_realized': delta_global,
        'max_layer_margin_sum4': max(l['layer_margin_sum4'] for l in layers),
        'layers': layers,
    }


def main():
    out = {
        'certified': {
            'R_max': 0.24,
            'delta_max': math.asin(0.24),
            'margin_pair_2delta': 2 * math.asin(0.24),
            'margin_layer_4delta': 4 * math.asin(0.24),
        },
        'volumes': {},
    }
    for L in (16, 32, 48, 64, 96, 128):
        p = find_checkpoint(L, 1.12, 0.10, root=XY_ROOT)
        if p is None:
            print(f'L={L}: no checkpoint found', flush=True)
            continue
        b = bounds_for_ckpt(p)
        out['volumes'][str(L)] = b
        print(f'L={L}: R_max={b["R_max_realized"]:.6e}  '
              f'delta_max={b["delta_max_realized"]:.6e}  '
              f'max layer margin (sum of 4 substeps)='
              f'{b["max_layer_margin_sum4"]:.6e}', flush=True)

    here = os.path.dirname(os.path.abspath(__file__))
    with open(os.path.join(here, 'out', 'ckpt_bounds.json'), 'w',
              encoding='utf-8') as f:
        json.dump(out, f, indent=1)
    print('saved ckpt_bounds.json', flush=True)


if __name__ == '__main__':
    os.makedirs(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                             'out'), exist_ok=True)
    main()
