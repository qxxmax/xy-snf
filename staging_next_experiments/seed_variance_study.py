#!/usr/bin/env python3
r"""Training-seed variance of one production cell: L=48, bt=1.12, g=0.10.

PURPOSE
    All eta-ladder cells were trained with a single seed; error bars on
    ESS_frac / var(W) therefore mix sampling noise with training-seed noise.
    This study retrains the SAME cell with 4 different seeds (production
    hyperparameters, matrix_o2.py's train_eval, linear schedule) and reports
    the spread, quantifying how much of the L-dependence of ESS could be
    seed luck.  L=48 is picked as the cheapest cell with a healthy ESS
    (~0.46 on the unified 100k sample), so relative spreads are meaningful.

    Note: complementary to crit112_multiseed_20260731 (L=32/64, seeds
    2026073101-03, run from the Desktop wrapper); seeds here are disjoint
    and checkpoints go to new per-seed dirs, so nothing collides.

INPUTS
    None on disk (thermalizes its own prior pools; one fresh pool per seed).

OUTPUTS
    seed_variance_L48.json    (per-seed ESS_frac / var(W) / W_mean +
                               summary: mean, std, min, max, rel. spread)
    ckpts_seedvar_L48_s{seed}\snf_O2_local_L48_bt1.120_g0.100.pt  (4 dirs)

    Resumable: a seed whose entry is already in the json is skipped, so a
    killed run resumes at the first missing seed.

EXPECTED RUNTIME (GPU)
    L=48 NE+O2 production training took ~45 min; O2-only is ~40 min/seed,
    so 4 seeds = ~2.5-3 h total.

GPU-or-CPU: GPU (VRAM-gated; ~4 GB free suffices at L=48).

LAUNCH (from anywhere; the script chdirs to the repo root):
    C:\Users\mxq\miniconda3\envs\torch_env\python.exe ^
        staging_next_experiments\seed_variance_study.py
    Optional: --seeds 101,102 for a subset.
"""
import argparse
import json
import math
import os
import sys
import time
from types import SimpleNamespace

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
os.chdir(ROOT)

import numpy as np
import torch

from snf_xy.physics import XYAction
from snf_xy.mc_local import local_thermalize, local_sweep
from snf_xy.montecarlo import checkerboard_masks
from snf_xy.vram_gate import wait_for_vram
from matrix_o2 import train_eval

dtype = torch.float32

L = 48
BT, GAP = 1.12, 0.10
CELL_KEY = f'bt{BT:.3f}_g{GAP:.3f}'
OUT_JSON = 'seed_variance_L48.json'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--seeds', type=str, default='101,102,103,104')
    ap.add_argument('--n_meas', type=int, default=120,
                    help='measurement batches (x96 samples) per seed')
    ap.add_argument('--min_free_mib', type=int, default=4000)
    ap.add_argument('--device', default='cuda')
    args_cli = ap.parse_args()

    device = args_cli.device if torch.cuda.is_available() else 'cpu'
    if device.startswith('cuda'):
        wait_for_vram(min_free_mib=args_cli.min_free_mib, poll_s=60)

    # production hyperparameters (matrix_o2.py defaults), O2 method only
    args = SimpleNamespace(
        n_step=64, smearing_steps=2, n_or=2, batch=96, pool=384,
        n_meas=args_cli.n_meas, N_era=25, N_epoch=6, base_lr=3e-3,
        rho_max=0.24, shells='NN1,NN4', kernel='local', full_metrics=False)

    per_seed = {}
    if os.path.exists(OUT_JSON):
        with open(OUT_JSON) as f:
            per_seed = json.load(f).get('per_seed', {})

    action = XYAction(2)
    b0 = BT - GAP
    delta0 = min(math.pi, 2.0 / max(b0, 0.2))
    masks = checkerboard_masks(L, L, device, dtype)

    def refresh(pl, b):
        return local_sweep(pl, b, 1.0, delta0, masks, n_or=1)

    def save():
        ess = np.array([per_seed[k]['ESS_frac'] for k in per_seed])
        vw = np.array([per_seed[k]['W_var'] for k in per_seed])
        summary = {}
        if len(ess) > 0:
            summary = {
                'n_seeds': int(len(ess)),
                'ESS_frac': {'mean': float(ess.mean()),
                             'std': float(ess.std(ddof=1)) if len(ess) > 1 else 0.0,
                             'min': float(ess.min()), 'max': float(ess.max()),
                             'rel_spread': float((ess.max() - ess.min())
                                                 / ess.mean())},
                'W_var': {'mean': float(vw.mean()),
                          'std': float(vw.std(ddof=1)) if len(vw) > 1 else 0.0,
                          'min': float(vw.min()), 'max': float(vw.max()),
                          'rel_spread': float((vw.max() - vw.min())
                                              / vw.mean())},
            }
        with open(OUT_JSON, 'w') as f:
            json.dump({'L': L, 'beta_tar': BT, 'gap': GAP,
                       'config': vars(args), 'per_seed': per_seed,
                       'summary': summary}, f, indent=2)

    for seed in [int(s) for s in args_cli.seeds.split(',')]:
        key = str(seed)
        if key in per_seed:
            print(f'[skip] seed {seed} already in {OUT_JSON}', flush=True)
            continue
        print(f'=== seed {seed} ===', flush=True)
        torch.manual_seed(seed)
        np.random.seed(seed)
        pool = local_thermalize(args.pool, L, b0, 1.0, device, dtype,
                                n_therm=max(800, 30 * L), n_or=2)
        betas = torch.linspace(b0 + GAP / args.n_step, BT, args.n_step,
                               device=device, dtype=dtype)
        t0 = time.time()
        res, _ = train_eval('O2', action, pool, betas, b0, refresh, args,
                            device, dtype, L,
                            ckpt_dir=f'ckpts_seedvar_L{L}_s{seed}',
                            cell_key=CELL_KEY)
        res.pop('train_history', None)
        res['seed'] = seed
        res['wall_time_s'] = time.time() - t0
        per_seed[key] = res
        print(f'[seed {seed}] ESS={res["ESS_frac"]:.5f} '
              f'varW={res["W_var"]:.3f} ({res["wall_time_s"]:.0f}s)',
              flush=True)
        save()

    save()
    print(f'\n=== seed variance @ L={L}, bt={BT}, gap={GAP} ===')
    print(f'{"seed":>6s} {"ESS_frac":>10s} {"var(W)":>9s}')
    for k in sorted(per_seed, key=int):
        r = per_seed[k]
        print(f'{k:>6s} {r["ESS_frac"]:>10.5f} {r["W_var"]:>9.3f}')
    with open(OUT_JSON) as f:
        s = json.load(f)['summary']
    if s:
        print(f'ESS_frac: mean={s["ESS_frac"]["mean"]:.5f} '
              f'std={s["ESS_frac"]["std"]:.5f} '
              f'rel_spread={s["ESS_frac"]["rel_spread"]:.3f}')
        print(f'var(W):   mean={s["W_var"]["mean"]:.3f} '
              f'std={s["W_var"]["std"]:.3f} '
              f'rel_spread={s["W_var"]["rel_spread"]:.3f}')
    print(f'saved -> {OUT_JSON}')


if __name__ == '__main__':
    main()
