#!/usr/bin/env python3
r"""n_step scaling of the work variance at L=128 (bt=1.12, g=0.10).

PURPOSE
    For the NED anneal the per-step work increment gives var(W) ~ V / n_step
    at equilibrium (each step contributes dbeta^2 var(E_tot), dbeta ~ 1/n_step,
    n_step terms).  This experiment verifies that scaling directly at the
    volume where ESS collapses (L=128): train (or reuse) SNFs with
    n_step in {64, 128, 256} at otherwise production hyperparameters
    (linear schedule, plain <W> loss, matrix_o2.py conventions), then measure
    var(W) and ESS_frac on a common-size sample.  If var(W)*n_step/V is
    ~constant, doubling n_step is a predictable ESS rescue lever, orthogonal
    to the adaptive schedule.

INPUTS
    Reuses ckpts_matrix_L128\snf_O2_L128_bt1.120_g0.100.pt (n_step=64,
    found via snf_xy.loading) if present -- no retraining for that point.
    n_step=128/256 models are trained into NEW dirs ckpts_nstep_L128_ns{n}
    (skipped on rerun if the ckpt already exists).

OUTPUTS
    nstep_scaling_L128.json   (per-n_step: var(W), ESS_frac, W_mean,
                               var(W)*n_step/V, ckpt path, train time)
    ckpts_nstep_L128_ns128\snf_O2_local_L128_bt1.120_g0.100.pt
    ckpts_nstep_L128_ns256\snf_O2_local_L128_bt1.120_g0.100.pt
    plus a printed table.

    Resumable: each n_step is skipped if its entry is already in the json;
    a killed training rerun restarts only that n_step (measure-only if the
    ckpt was completed).

EXPECTED RUNTIME (GPU)
    Scaling from L=96 O2-only training 7345 s x (128/96)^2 = ~3.6 h per
    n_step=64-equivalent; training cost is linear in n_step:
      n_step=64  : reuse existing ckpt, measure only  (~10 min)
      n_step=128 : ~7.5 h train + measure
      n_step=256 : ~15 h train + measure
    Total ~22-23 h GPU if nothing is reused beyond the ns=64 point.

GPU-or-CPU: GPU (VRAM-gated; ~6 GB free recommended).

LAUNCH (from anywhere; the script chdirs to the repo root):
    C:\Users\mxq\miniconda3\envs\torch_env\python.exe ^
        staging_next_experiments\nstep_scaling_l128.py
    Optional: --n_steps 64,128 to run a subset; --force to re-measure.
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
from snf_xy.loading import find_checkpoint, build_flow_from_state
from snf_xy.vram_gate import wait_for_vram
from matrix_o2 import train_eval, collect_W, ess_from_W

dtype = torch.float32

L = 128
BT, GAP = 1.12, 0.10
CELL_KEY = f'bt{BT:.3f}_g{GAP:.3f}'
OUT_JSON = 'nstep_scaling_L128.json'


def production_args(n_step, n_meas):
    """matrix_o2.py production hyperparameters, only n_step varies."""
    return SimpleNamespace(
        n_step=n_step, smearing_steps=2, n_or=2, batch=96, pool=384,
        n_meas=n_meas, N_era=25, N_epoch=6, base_lr=3e-3, rho_max=0.24,
        shells='NN1,NN4', kernel='local', full_metrics=False)


def find_existing_ckpt(n_step):
    """Existing ckpt for this n_step, or (None, target_path_to_train_into)."""
    if n_step == 64:
        # the production model (searched through loading.py, both name schemes)
        p = find_checkpoint(L, BT, GAP, method='O2')
        if p is not None:
            return p, None
    d = f'ckpts_nstep_L{L}_ns{n_step}'
    p = os.path.join(d, f'snf_O2_local_L{L}_{CELL_KEY}.pt')
    if os.path.exists(p):
        return p, None
    return None, d


@torch.no_grad()
def measure_from_ckpt(path, device, n_meas, batch):
    """Load a ckpt and measure var(W)/ESS on n_meas x batch fresh samples."""
    sd = torch.load(path, map_location=device, weights_only=False)
    flow, action, betas = build_flow_from_state(sd, device, dtype, n_or=2)
    b0 = float(sd['beta0'])
    delta0 = min(math.pi, 2.0 / max(b0, 0.2))
    masks = checkerboard_masks(L, L, device, dtype)
    pool = local_thermalize(384, L, b0, 1.0, device, dtype,
                            n_therm=max(800, 30 * L), n_or=2)

    def refresh(pl, b):
        return local_sweep(pl, b, 1.0, delta0, masks, n_or=1)

    W, _ = collect_W(flow, pool, action, b0, refresh, n_meas, batch)
    return {'ESS_frac': ess_from_W(W), 'W_var': float(W.var()),
            'W_mean': float(W.mean()), 'n_samples': int(W.shape[0]),
            'train_time_s': 0.0}


def run_one(n_step, device, args_cli, results):
    ckpt, train_dir = find_existing_ckpt(n_step)
    t0 = time.time()
    if ckpt is not None:
        print(f'[ns={n_step}] reusing ckpt {ckpt} (measure only)', flush=True)
        res = measure_from_ckpt(ckpt, device, args_cli.n_meas, args_cli.meas_batch)
        res['ckpt'] = ckpt
        res['trained_here'] = False
    else:
        print(f'[ns={n_step}] no ckpt found -> training into {train_dir}',
              flush=True)
        args = production_args(n_step, args_cli.n_meas)
        action = XYAction(2)
        b0 = BT - GAP
        delta0 = min(math.pi, 2.0 / max(b0, 0.2))
        masks = checkerboard_masks(L, L, device, dtype)
        pool = local_thermalize(args.pool, L, b0, 1.0, device, dtype,
                                n_therm=max(800, 30 * L), n_or=2)

        def refresh(pl, b):
            return local_sweep(pl, b, 1.0, delta0, masks, n_or=1)

        betas = torch.linspace(b0 + GAP / n_step, BT, n_step,
                               device=device, dtype=dtype)
        res, _ = train_eval('O2', action, pool, betas, b0, refresh, args,
                            device, dtype, L, ckpt_dir=train_dir,
                            cell_key=CELL_KEY)
        res.pop('train_history', None)   # keep the json small
        res['ckpt'] = os.path.join(train_dir, f'snf_O2_local_L{L}_{CELL_KEY}.pt')
        res['trained_here'] = True

    V = L * L
    res['n_step'] = n_step
    res['varW_x_nstep_over_V'] = res['W_var'] * n_step / V
    res['wall_time_s'] = time.time() - t0
    results[str(n_step)] = res
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--n_steps', type=str, default='64,128,256')
    ap.add_argument('--n_meas', type=int, default=120,
                    help='measurement batches (x meas_batch samples for the '
                         'measure-only path, x 96 for freshly trained models)')
    ap.add_argument('--meas_batch', type=int, default=256)
    ap.add_argument('--min_free_mib', type=int, default=6000)
    ap.add_argument('--force', action='store_true',
                    help='re-measure even if the json already has the entry')
    ap.add_argument('--device', default='cuda')
    args_cli = ap.parse_args()

    device = args_cli.device if torch.cuda.is_available() else 'cpu'
    if device.startswith('cuda'):
        wait_for_vram(min_free_mib=args_cli.min_free_mib, poll_s=60)
    torch.manual_seed(20260731)
    np.random.seed(20260731)

    results = {}
    if os.path.exists(OUT_JSON):
        with open(OUT_JSON) as f:
            results = json.load(f).get('results', {})

    n_steps = [int(x) for x in args_cli.n_steps.split(',')]
    for ns in n_steps:
        if str(ns) in results and not args_cli.force:
            print(f'[skip] n_step={ns} already in {OUT_JSON}', flush=True)
            continue
        res = run_one(ns, device, args_cli, results)
        print(f'[ns={ns}] varW={res["W_var"]:.3f} ESS={res["ESS_frac"]:.5f} '
              f'varW*ns/V={res["varW_x_nstep_over_V"]:.4f}', flush=True)
        with open(OUT_JSON, 'w') as f:
            json.dump({'L': L, 'beta_tar': BT, 'gap': GAP,
                       'prediction': 'var(W) ~ V / n_step  =>  '
                                     'varW*ns/V approx constant',
                       'results': results}, f, indent=2)

    print(f'\n=== n_step scaling @ L={L}, bt={BT}, gap={GAP} '
          f'(V/n_step prediction) ===')
    print(f'{"n_step":>7s} {"var(W)":>10s} {"varW*ns/V":>11s} '
          f'{"ESS_frac":>10s} {"N":>7s} {"reused":>7s}')
    for ns in sorted(int(k) for k in results):
        r = results[str(ns)]
        print(f'{ns:>7d} {r["W_var"]:>10.3f} '
              f'{r["varW_x_nstep_over_V"]:>11.4f} {r["ESS_frac"]:>10.5f} '
              f'{r["n_samples"]:>7d} {str(not r["trained_here"]):>7s}')
    print(f'saved -> {OUT_JSON}')


if __name__ == '__main__':
    main()
