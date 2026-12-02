#!/usr/bin/env python3
r"""Round-2 checks that the first ablation round showed to be necessary.

PURPOSE
    Round 1 turned the novelty claim into a number: at L=64 the trained
    NN1+NN4 transport beats the best fixed escort by 5.5 sigma in var(W) and
    7.6 sigma in ESS.  Three things must be settled before that number can be
    quoted.

    seeds   Both trained arms were single-seed, and O2 - NN1 was only 3.6
            sigma while NN1 - escort was 2.0 sigma.  Those quoted sigmas are
            Monte Carlo sampling error and contain no training variability, so
            the arm ordering could be training luck.  Three seeds at L=32.

    escort  The escort scalar was selected by argmin var(W) (rho_1 = 3.16e-4)
            and then compared against the trained arms on ESS, where the
            scan's own optimum is rho_1 = 1.78e-4.  That is unfair on the ESS
            column.  Also rho* was tuned at L=16 and transferred without check.
            This stage measures the ESS-optimal escort and a local transfer
            scan at L=32.  No training.

    therm   get_pool uses the production convention n_therm = max(800, 30L),
            i.e. 3840 sweeps at L=128, while the careful Wolff reference at
            L=64 used 16000.  If the prior is not equilibrated in the slow
            channel the paper itself invokes, every L=128 number inherits an
            initialization systematic that reweighting does not correct.  This
            stage rebuilds the L=128 pool with 4x the thermalization and
            re-measures NE and O2.  No training.

INPUTS   production checkpoints (read only); staging_next_experiments/pools/
OUTPUTS  staging_next_experiments/out_round2/round2.json  (+ npz per cell)
         ckpts_round2_seeds_L32/seed{S}/...pt   (new dirs)
         staging_next_experiments/out_round2/round2.done

EXPECTED RUNTIME (GPU, shared card)
    seeds ~1.5 h, escort ~1 h, therm ~2 h.

GPU-or-CPU: GPU.  VRAM-gated, OOM-tolerant, and gated on TOTAL SYSTEM memory
    (--ram_cap_gb, default 55) so it can never push the host into swap.

LAUNCH
    C:\Users\mxq\miniconda3\envs\torch_env\python.exe ^
        staging_next_experiments\ablation_round2.py --stages seeds,escort,therm
"""
from __future__ import annotations

import argparse
import math
import os
import time
from types import SimpleNamespace

import numpy as np
import torch

import uniform_meas as um
from uniform_meas import ROOT, STAGE

os.chdir(ROOT)

import escort_ablation as ea                                        # noqa: E402
from matrix_o2 import make_kernel, train_eval                       # noqa: E402
from snf_xy import flow as fw                                       # noqa: E402
from snf_xy.loading import build_flow_from_state, find_checkpoint    # noqa: E402
from snf_xy.mc_local import local_sweep, local_thermalize           # noqa: E402
from snf_xy.montecarlo import checkerboard_masks                    # noqa: E402
from snf_xy.physics import XYAction                                 # noqa: E402

OUT_DIR = os.path.join(STAGE, 'out_round2')
OUT_JSON = os.path.join(OUT_DIR, 'round2.json')
DONE = os.path.join(OUT_DIR, 'round2.done')

B0, BT, GAP, NSTEP = ea.B0, ea.BT, ea.GAP, ea.NSTEP
CELL = ea.CELL
POOL, BATCH, ROUND, SWEEPS = ea.ARM_POOL, ea.ARM_BATCH, ea.ARM_ROUND, ea.SWEEPS
SEEDS = (20260901, 20260902, 20260903)


def measure_flow(flow, action, pool, n_round=ROUND):
    for p in flow.parameters():
        p.requires_grad_(False)
    flow.eval()
    W, nr, npl = um.oom_retry(um.measure, flow, action, pool, B0, n_round,
                              BATCH, SWEEPS, tag=':meas')
    assert np.isfinite(W).all()
    s, _ = um.summarize(W, nr, npl)
    s['rho_summary'] = um.rho_summary(flow)
    return s, W


def stage_seeds(state, device, dtype, cap, force=False):
    """Three independent trainings of the NN1-only arm at L=32."""
    L = 32
    action = XYAction(2)
    betas = ea.betas_for(L, device, dtype)
    pool = um.get_pool(L, B0, POOL, device, dtype)
    state.setdefault('seeds', {})
    for seed in SEEDS:
        key = f'L{L}_seed{seed}'
        npz = os.path.join(OUT_DIR, f'W_{key}.npz')
        if state['seeds'].get(key, {}).get('done') and os.path.exists(npz) \
                and not force:
            print(f'skip {key} (done)', flush=True)
            continue
        um.wait_for_ram(cap, 3.0, tag=':seeds')
        cdir = os.path.join(ROOT, f'ckpts_round2_seeds_L{L}', f'seed{seed}')
        ck = os.path.join(cdir, f'snf_O2_local_L{L}_{CELL}.pt')
        assert find_checkpoint(L, BT, GAP, method='O2') != ck
        t0 = time.time()
        if not os.path.exists(ck):
            print(f'--- training {key} ---', flush=True)
            torch.manual_seed(seed)
            tp = local_thermalize(384, L, B0, 1.0, device, dtype,
                                  n_therm=max(800, 30 * L), n_or=2)
            masks = checkerboard_masks(L, L, device, dtype)
            d0 = min(math.pi, 2.0 / max(B0, 0.2))
            um.oom_retry(train_eval, 'O2', action, tp, betas, B0,
                         lambda pl, b: local_sweep(pl, b, 1.0, d0, masks, n_or=1),
                         ea.production_args(), device, dtype, L,
                         ckpt_dir=cdir, cell_key=CELL, tag=':train')
        train_t = time.time() - t0
        sd = torch.load(ck, map_location=device, weights_only=False)
        flow, _, _ = build_flow_from_state(sd, device, dtype, n_or=2)
        s, W = measure_flow(flow, action, pool)
        s.update({'seed': seed, 'L': L, 'ckpt': ck, 'train_time_s': train_t,
                  'npz': os.path.basename(npz), 'done': True})
        np.savez_compressed(um.guard_write(npz, OUT_DIR), W=W)
        state['seeds'][key] = s
        um.atomic_json(um.guard_write(OUT_JSON, OUT_DIR), state)
        print(f'  {key}: varW={s["W_var"]:.5f}({s["W_var_err"]:.5f})  '
              f'ESS={s["ESS_frac"]:.4f}', flush=True)
    vals = [v for k, v in state['seeds'].items() if v.get('done')]
    if len(vals) > 1:
        vw = np.array([v['W_var'] for v in vals])
        es = np.array([v['ESS_frac'] for v in vals])
        state['seed_spread'] = {
            'n': len(vals),
            'varW_mean': float(vw.mean()), 'varW_std': float(vw.std(ddof=1)),
            'ESS_mean': float(es.mean()), 'ESS_std': float(es.std(ddof=1)),
            'note': 'compare varW_std with the round-1 paired differences '
                    'O2-NN1 and NN1-escort at L=32'}
        print('  seed spread: varW %.5f +- %.5f   ESS %.4f +- %.4f'
              % (vw.mean(), vw.std(ddof=1), es.mean(), es.std(ddof=1)), flush=True)


def stage_escort(state, device, dtype, cap, force=False):
    """ESS-optimal escort, plus a local rho* transfer scan at L=32."""
    r1 = json_scan(state)
    action = XYAction(2)
    state.setdefault('escort_fair', {})
    for L in (32, 64):
        pool = um.get_pool(L, B0, POOL, device, dtype)
        betas = ea.betas_for(L, device, dtype)
        key = f'L{L}_rho_ess'
        if state['escort_fair'].get(key, {}).get('done') and not force:
            print(f'skip {key} (done)', flush=True)
            continue
        um.wait_for_ram(cap, 2.0, tag=':escort')
        flow = ea.escort_flow(L, betas, action, device, dtype, r1['by_ESS'],
                              ea.FULL_RHO_MAX)
        s, W = measure_flow(flow, action, pool)
        s.update({'L': L, 'rho_1': r1['by_ESS'], 'criterion': 'argmax ESS',
                  'done': True})
        state['escort_fair'][key] = s
        um.atomic_json(OUT_JSON, state)
        print(f'  {key} rho={r1["by_ESS"]:.6g}: varW={s["W_var"]:.5f}  '
              f'ESS={s["ESS_frac"]:.4f}', flush=True)

    L = 32
    key = 'L32_transfer'
    if not state['escort_fair'].get(key, {}).get('done') or force:
        um.wait_for_ram(cap, 2.0, tag=':transfer')
        pool = um.get_pool(L, B0, POOL, device, dtype)
        betas = ea.betas_for(L, device, dtype)
        grid = [r1['by_varW'] / 2, r1['by_varW'], 2 * r1['by_varW']]
        rec = {'grid': grid, 'varW': [], 'varW_err': [], 'ESS': []}
        for r in grid:
            flow = ea.escort_flow(L, betas, action, device, dtype, r,
                                  ea.FULL_RHO_MAX)
            s, _ = measure_flow(flow, action, pool, n_round=max(8, ROUND // 2))
            rec['varW'].append(s['W_var'])
            rec['varW_err'].append(s['W_var_err'])
            rec['ESS'].append(s['ESS_frac'])
            print(f'  transfer rho={r:.6g}: varW={s["W_var"]:.5f}  '
                  f'ESS={s["ESS_frac"]:.4f}', flush=True)
        rec['argmin_is_centre'] = bool(int(np.argmin(rec['varW'])) == 1)
        rec['done'] = True
        state['escort_fair'][key] = rec
        um.atomic_json(OUT_JSON, state)
        print(f'  rho* transfer from L=16 holds at L=32: {rec["argmin_is_centre"]}',
              flush=True)


def json_scan(state):
    """rho* values from the round-1 L=16 scan."""
    p = os.path.join(STAGE, 'out_escort_ablation', 'escort_ablation.json')
    sc = um.load_json(p)['rho_scan_L16']
    return {'by_varW': sc['rho_star_full'], 'by_ESS': sc['rho_star_by_ESS']}


def stage_therm(state, device, dtype, cap, force=False):
    """Does 4x the prior thermalization move anything at L=128?"""
    L, mult = 128, 4
    base_nt = max(800, 30 * L)
    action = XYAction(2)
    betas = ea.betas_for(L, device, dtype)
    state.setdefault('therm', {})
    for label, nt in (('base', None), (f'x{mult}', base_nt * mult)):
        um.wait_for_ram(cap, 3.0, tag=':therm')
        pool = um.get_pool(L, B0, POOL, device, dtype, n_therm=nt)
        for method in ('NE', 'O2'):
            key = f'L{L}_{method}_{label}'
            if state['therm'].get(key, {}).get('done') and not force:
                print(f'skip {key} (done)', flush=True)
                continue
            if method == 'NE':
                flow = fw.make_NED(betas, action,
                                   make_kernel('local', L, device, dtype, 2), device)
            else:
                ck = find_checkpoint(L, BT, GAP, method='O2')
                sd = torch.load(ck, map_location=device, weights_only=False)
                flow, _, _ = build_flow_from_state(sd, device, dtype, n_or=2)
            s, W = measure_flow(flow, action, pool, n_round=max(8, ROUND // 2))
            s.update({'L': L, 'method': method, 'n_therm': nt or base_nt,
                      'label': label, 'done': True})
            state['therm'][key] = s
            um.atomic_json(OUT_JSON, state)
            print(f'  {key} (n_therm={nt or base_nt}): varW={s["W_var"]:.4f}'
                  f'({s["W_var_err"]:.4f})  ESS={s["ESS_frac"]:.5f}', flush=True)
    for method in ('NE', 'O2'):
        a = state['therm'].get(f'L128_{method}_base')
        b = state['therm'].get(f'L128_{method}_x{mult}')
        if a and b:
            d = b['W_var'] - a['W_var']
            e = math.hypot(a['W_var_err'], b['W_var_err'])
            print(f'  {method}: 4x thermalization shifts varW by {d:+.4f} '
                  f'+- {e:.4f}  ({abs(d)/e:.1f} sigma)', flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--stages', type=str, default='escort,seeds,therm')
    ap.add_argument('--ram_cap_gb', type=float, default=55.0)
    ap.add_argument('--min_free_mib', type=int, default=4000)
    ap.add_argument('--force', action='store_true')
    args = ap.parse_args()

    os.makedirs(OUT_DIR, exist_ok=True)
    um.wait_for_ram(args.ram_cap_gb, 3.0, tag=':start')
    device = um.require_gpu(args.min_free_mib)
    dtype = torch.float32
    state = um.load_json(OUT_JSON, {})
    state.setdefault('meta', {
        'script': 'ablation_round2.py', 'protocol': 'uniform_v1',
        'beta0': B0, 'beta_tar': BT, 'gap': GAP, 'n_step': NSTEP,
        'seeds': list(SEEDS), 'ram_cap_gb': args.ram_cap_gb,
        'meas': {'pool': POOL, 'batch': BATCH, 'n_round': ROUND,
                 'sweeps_between': SWEEPS}})

    for st in args.stages.split(','):
        print(f'=== stage {st} ===', flush=True)
        {'seeds': stage_seeds, 'escort': stage_escort,
         'therm': stage_therm}[st](state, device, dtype, args.ram_cap_gb,
                                   force=args.force)
        um.atomic_json(OUT_JSON, state)

    with open(um.guard_write(DONE, OUT_DIR), 'w') as fh:
        fh.write('ok\n')
    print('wrote', OUT_JSON, flush=True)


if __name__ == '__main__':
    main()
