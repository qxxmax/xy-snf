#!/usr/bin/env python3
"""Matrix experiment v3: adaptive annealing schedule + var(W)-aware training.

A NEW script (matrix_o2.py is untouched) adding the two highest-value
improvements identified after the paper runs:

1. --schedule adaptive : replaces the linear beta grid with the
   equal-thermodynamic-length grid of adaptive_schedule.py (denser where
   sigma_E(beta) is large).  This directly targets the var(W) ~ V growth
   that collapses the ESS at L=128 with a fixed linear n_step=64 grid.

2. --lambda_varw LAM   : trains on  loss = <W> + LAM * var(W)  instead of
   plain <W>.  <W> is the reverse-KL bound but the reweighting ESS is
   governed by var(W); a small LAM (e.g. 0.1-0.5) trades a slightly worse
   bound for smaller work variance.  LAM=0 reproduces the original loss.

Reuses the kernels / metrics / checkpoint format of matrix_o2.py via import,
so results are directly comparable cell-by-cell.  Checkpoints go to a
separate default directory (ckpts_<out-stem>) and are tagged with the
schedule + LAM so nothing collides with the published runs.

Example (single cell, adaptive vs linear A/B on the same seed):

  python matrix_o2_adaptive.py --L 64 --beta_tars 1.12 --gaps 0.10 \
      --schedule adaptive --lambda_varw 0.2 --out matrix_v3_L64_ada.json
  python matrix_o2_adaptive.py --L 64 --beta_tars 1.12 --gaps 0.10 \
      --schedule linear --out matrix_v3_L64_lin.json
"""
import argparse
import json
import math
import os
import time

import numpy as np
import torch

from snf_xy.physics import XYAction
from snf_xy.mc_local import local_thermalize, local_sweep
from snf_xy.montecarlo import checkerboard_masks
from snf_xy.smearing import XYStoutSmearing
from snf_xy.smearing_o2 import XYStoutSmearingO2
from snf_xy import flow as fw

# shared helpers from the published script (imported, not copied)
from matrix_o2 import (make_kernel, collect_W, ess_from_W,
                       smearing_weight_summary)
from adaptive_schedule import build_adaptive_betas

dtype = torch.float32


def build_betas(args, L, b0, bt, device):
    if args.schedule == 'adaptive':
        betas, diag = build_adaptive_betas(
            L, b0, bt, args.n_step, device, dtype,
            n_scan=args.n_scan, return_diag=True)
        return betas, diag
    betas = torch.linspace(b0 + (bt - b0) / args.n_step, bt, args.n_step,
                           device=device, dtype=dtype)
    return betas, None


def train_eval_v3(method, action, pool, betas, b0, refresh, args, device, L,
                  ckpt_dir=None, cell_key=None):
    """Same contract as matrix_o2.train_eval but with the var(W)-regularised
    loss and schedule tagging in the checkpoint."""
    kernel_kind = args.kernel
    if method == 'NE':
        flow = fw.make_NED(betas, action,
                           make_kernel(kernel_kind, L, device, dtype, args.n_or),
                           device)
    else:
        update = make_kernel(kernel_kind, L, device, dtype, args.n_or)
        if method == 'NN1':
            def sf():
                return XYStoutSmearing(L, L, 2, device, dtype,
                                       smearing_steps=args.smearing_steps,
                                       rho_max=args.rho_max)
        elif method == 'O2':
            shells = tuple(args.shells.split(','))

            def sf():
                return XYStoutSmearingO2(L, L, 2, device, dtype,
                                         smearing_steps=args.smearing_steps,
                                         shells=shells,
                                         rho_max_total=args.rho_max)
        else:
            raise ValueError(method)
        flow = fw.make_SNF(betas, action, update, sf, device)

    train_history = []
    if method != 'NE':
        opt = torch.optim.Adam(flow.parameters(), lr=args.base_lr)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(
            opt, T_max=args.N_era * args.N_epoch, eta_min=args.base_lr * 0.05)
        t0 = time.time()
        step = 0
        lam = args.lambda_varw
        for era in range(args.N_era):
            last_loss = float('nan')
            last_var = float('nan')
            for _ in range(args.N_epoch):
                if step % 4 == 0:
                    pool = refresh(pool, b0)
                idx = torch.randint(0, pool.shape[0], (args.batch,), device=device)
                x = pool[idx]
                s0 = action(x, b0).detach()
                opt.zero_grad()
                xo, w, *_ = flow(x, s0)
                loss = w.mean() + (lam * w.var() if lam > 0 else 0.0)
                if not torch.isfinite(loss):
                    opt.zero_grad(); sched.step(); step += 1
                    continue
                loss.backward()
                torch.nn.utils.clip_grad_norm_(flow.parameters(), 5.0)
                opt.step(); sched.step(); step += 1
                last_loss = float(w.mean().detach().cpu())
                last_var = float(w.var().detach().cpu())
            train_history.append({'era': era, 'W_mean': last_loss,
                                  'W_var': last_var,
                                  'lr': float(opt.param_groups[0]['lr']),
                                  'weights': smearing_weight_summary(flow)})
        train_t = time.time() - t0
    else:
        train_t = 0.0

    if ckpt_dir is not None and method != 'NE':
        os.makedirs(ckpt_dir, exist_ok=True)
        tag = f'{args.schedule}_lam{args.lambda_varw:g}'
        ckpt_path = os.path.join(
            ckpt_dir, f'snf_{method}_{kernel_kind}_{tag}_L{L}_{cell_key}.pt')
        torch.save({'flow_state': flow.state_dict(),
                    'method': method, 'kernel': kernel_kind, 'L': L,
                    'beta0': b0, 'beta_tar': float(betas[-1].cpu()),
                    'n_step': args.n_step,
                    'schedule': args.schedule,
                    'betas': betas.detach().cpu().numpy().tolist(),
                    'lambda_varw': args.lambda_varw,
                    'smearing_steps': args.smearing_steps,
                    'shells': args.shells, 'rho_max': args.rho_max,
                    'train_history': train_history},
                   ckpt_path)

    if device.startswith('cuda'):
        torch.cuda.synchronize()
    t_s = time.time()
    W, pool = collect_W(flow, pool, action, b0, refresh, args.n_meas, args.batch)
    if device.startswith('cuda'):
        torch.cuda.synchronize()
    sample_t = time.time() - t_s

    res = {'ESS_frac': ess_from_W(W),
           'W_var': float(W.var()), 'W_mean': float(W.mean()),
           'train_time_s': train_t, 'sample_time_s': sample_t,
           'n_samples': int(W.shape[0]),
           'train_history': train_history}
    return res, pool


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--device', type=str, default='cuda')
    ap.add_argument('--L', type=int, default=32)
    ap.add_argument('--beta_tars', type=str, default='1.12')
    ap.add_argument('--gaps', type=str, default='0.10')
    ap.add_argument('--n_step', type=int, default=64)
    ap.add_argument('--schedule', type=str, default='adaptive',
                    choices=['adaptive', 'linear'])
    ap.add_argument('--n_scan', type=int, default=9,
                    help='sigma_E scan points for the adaptive grid')
    ap.add_argument('--lambda_varw', type=float, default=0.0,
                    help='loss = <W> + lambda*var(W); 0 = original objective')
    ap.add_argument('--smearing_steps', type=int, default=2)
    ap.add_argument('--n_or', type=int, default=2)
    ap.add_argument('--batch', type=int, default=96)
    ap.add_argument('--pool', type=int, default=384)
    ap.add_argument('--n_meas', type=int, default=30)
    ap.add_argument('--N_era', type=int, default=25)
    ap.add_argument('--N_epoch', type=int, default=6)
    ap.add_argument('--base_lr', type=float, default=3e-3)
    ap.add_argument('--rho_max', type=float, default=0.24)
    ap.add_argument('--shells', type=str, default='NN1,NN4')
    ap.add_argument('--methods', type=str, default='NE,O2')
    ap.add_argument('--kernel', type=str, default='local',
                    choices=['local', 'wolff', 'heatbath'])
    ap.add_argument('--out', type=str, default='matrix_o2_v3.json')
    ap.add_argument('--ckpt_dir', type=str, default=None)
    ap.add_argument('--seed', type=int, default=0)
    args = ap.parse_args()

    if args.ckpt_dir is None:
        args.ckpt_dir = 'ckpts_' + os.path.splitext(os.path.basename(args.out))[0]
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    device = args.device if torch.cuda.is_available() else 'cpu'
    L = args.L
    action = XYAction(2)
    methods = args.methods.split(',')
    beta_tars = [float(x) for x in args.beta_tars.split(',')]
    gaps = [float(x) for x in args.gaps.split(',')]

    print(f"=== Matrix v3 @ L={L}, n_step={args.n_step}, "
          f"schedule={args.schedule}, lambda_varw={args.lambda_varw}, "
          f"methods={methods} ===", flush=True)

    cells = {}
    out_data = {'L': L, 'n_step': args.n_step, 'schedule': args.schedule,
                'lambda_varw': args.lambda_varw, 'config': vars(args),
                'cells': cells}

    for bt in beta_tars:
        for gap in gaps:
            b0 = bt - gap
            if b0 < 0.1:
                continue
            delta0 = min(math.pi, 2.0 / max(b0, 0.2))
            masks = checkerboard_masks(L, L, device, dtype)
            pool = local_thermalize(args.pool, L, b0, 1.0, device, dtype,
                                    n_therm=max(800, 30 * L), n_or=2)

            def refresh(pl, b):
                return local_sweep(pl, b, 1.0, delta0, masks, n_or=1)

            betas, sched_diag = build_betas(args, L, b0, bt, device)
            cell_key = f'bt{bt:.3f}_g{gap:.3f}'
            cell_res = {'beta_tar': bt, 'gap': gap, 'beta0': b0,
                        'schedule': args.schedule}
            if sched_diag is not None:
                cell_res['schedule_diag'] = sched_diag

            t_total = time.time()
            for m in methods:
                res, pool = train_eval_v3(m, action, pool, betas, b0, refresh,
                                          args, device, L,
                                          ckpt_dir=args.ckpt_dir,
                                          cell_key=cell_key)
                cell_res[m] = res
            t_total = time.time() - t_total

            cells[cell_key] = cell_res
            line = f'bt={bt:.3f} gap={gap:.3f}  '
            for m in methods:
                line += (f"{m}: varW={cell_res[m]['W_var']:.3f} "
                         f"ESS={cell_res[m]['ESS_frac']:.5f}  ")
            line += f'({t_total:.0f}s)'
            print(line, flush=True)
            with open(args.out, 'w') as f:
                json.dump(out_data, f, indent=2)

    print(f'saved -> {args.out}')


if __name__ == '__main__':
    main()
