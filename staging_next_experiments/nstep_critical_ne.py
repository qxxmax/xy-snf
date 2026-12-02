#!/usr/bin/env python3
r"""Critical-path n_step scaling of the NE-MCMC work variance.

PURPOSE
    Every critical measurement in the manuscript sits at n_step = 64, so the
    joint volume / budget behaviour is unconstrained: only A(V, 64) has been
    measured, where var(W) = (gap)^2 * (V/n) * A(V, n).  This scan measures
    A(V, n) at n = 64, 128, 256 on the production critical path so that the
    joint V-n_step statement is either supported or dropped.

    NE only: the baseline needs no training, so every point here is a pure
    measurement.  The SNF arm would need a retrained model per n_step and is
    deliberately out of scope.

    The existing n_step scan is off the critical endpoint (beta 0.85 -> 1.25)
    and its n_step = 256 point rests on 480 trajectories with no stored error.
    This script keeps 1024 independent chains as bootstrap blocks at every
    cell, so se(var W)/var W is about sqrt(2/1024) = 4.4% regardless of n_step,
    and it re-measures n_step = 64 under the same protocol rather than mixing
    in legacy numbers produced by a different sampler convention.

INPUTS   none beyond the cached prior pools (no checkpoints, no training)
OUTPUTS
    staging_next_experiments/out_nstep_critical_ne/nstep_critical_ne.json
    staging_next_experiments/out_nstep_critical_ne/W_NE_L{L}_ns{n}.npz
    staging_next_experiments/out_nstep_critical_ne/nstep_critical_ne.done

EXPECTED RUNTIME (GPU, idle card)
    cost per cell scales with N*n_step; budget is held roughly constant, so
    each of the six cells is ~20-40 min at L=64 and ~1-2 h at L=128.

GPU-or-CPU: GPU (VRAM-gated; ~5 GB free recommended).

LAUNCH
    C:\Users\mxq\miniconda3\envs\torch_env\python.exe ^
        staging_next_experiments\nstep_critical_ne.py
    Optional: --only_L 64  --n_steps 64,128  --force
"""
from __future__ import annotations

import argparse
import os
import time

import numpy as np
import torch

import uniform_meas as um
from uniform_meas import ROOT, STAGE

os.chdir(ROOT)

from snf_xy import flow as fw                                       # noqa: E402
from snf_xy.physics import XYAction                                 # noqa: E402
from matrix_o2 import make_kernel                                   # noqa: E402

OUT_DIR = os.path.join(STAGE, 'out_nstep_critical_ne')
OUT_JSON = os.path.join(OUT_DIR, 'nstep_critical_ne.json')
DONE = os.path.join(OUT_DIR, 'nstep_critical_ne.done')

B0, BT, GAP = 1.02, 1.12, 0.10
POOL, BATCH, SWEEPS = 1024, 256, 8

N_ROUND = {(64, 64): 48, (64, 128): 48, (64, 256): 24,
           (128, 64): 24, (128, 128): 24, (128, 256): 12}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--only_L', type=str, default='64,128')
    ap.add_argument('--n_steps', type=str, default='64,128,256')
    ap.add_argument('--min_free_mib', type=int, default=5000)
    ap.add_argument('--force', action='store_true')
    args = ap.parse_args()

    os.makedirs(OUT_DIR, exist_ok=True)
    device = um.require_gpu(args.min_free_mib)
    dtype = torch.float32
    action = XYAction(2)
    state = um.load_json(OUT_JSON, {})
    state.setdefault('meta', {
        'script': 'nstep_critical_ne.py', 'protocol': 'uniform_v1',
        'method': 'NE', 'beta0': B0, 'beta_tar': BT, 'gap': GAP,
        'kernel': 'local', 'n_or': 2, 'seed_meas': um.SEED_MEAS,
        'blocks': 'independent chains = pool rows', 'pool': POOL,
        'N_rationale': 'se(varW)/varW ~ sqrt(2/n_chains) = 4.4% at 1024 chains, '
                       'independent of N; budget held at N*n_step ~ const',
        'identity': 'var(W) = gap^2 * (V/n) * A(V,n); this scan measures A(V,n)'})
    state.setdefault('results', {})

    for L in [int(x) for x in args.only_L.split(',')]:
        pool = um.get_pool(L, B0, POOL, device, dtype)
        for ns in [int(x) for x in args.n_steps.split(',')]:
            key = f'L{L}_ns{ns}'
            npz = os.path.join(OUT_DIR, f'W_NE_{key}.npz')
            if state['results'].get(key, {}).get('done') and \
                    os.path.exists(npz) and not args.force:
                print(f'skip {key} (done)', flush=True)
                continue
            nr = N_ROUND.get((L, ns), 24)
            print(f'--- {key} (n_round={nr}, N={nr * POOL}) ---', flush=True)
            betas = torch.linspace(B0 + GAP / ns, BT, ns, device=device, dtype=dtype)
            assert abs(float(betas[0]) - (B0 + GAP / ns)) < 1e-6
            assert abs(float(betas[-1]) - BT) < 1e-6
            update = make_kernel('local', L, device, dtype, 2)
            flow = fw.make_NED(betas, action, update, device)
            flow.eval()
            t0 = time.time()
            W, n_round, n_pool = um.measure(flow, action, pool, B0, nr,
                                            BATCH, SWEEPS)
            assert np.isfinite(W).all()
            summ, _ = um.summarize(W, n_round, n_pool)
            V = L * L
            summ.update({
                'L': L, 'n_step': ns, 'V': V,
                'varW_x_nstep_over_V': summ['W_var'] * ns / V,
                'varW_x_nstep_over_V_err': summ['W_var_err'] * ns / V,
                'sample_time_s': time.time() - t0,
                'ess_saturated': bool(
                    abs(summ['ess_vs_N'][-1][1] - summ['ess_vs_N'][-2][1])
                    < 0.1 * max(summ['ess_vs_N'][-1][1], 1e-12)),
                'npz': os.path.basename(npz), 'done': True})
            np.savez_compressed(um.guard_write(npz, OUT_DIR), W=W,
                                n_round=n_round, n_pool=n_pool)
            state['results'][key] = summ
            um.atomic_json(um.guard_write(OUT_JSON, OUT_DIR), state)
            print(f'  varW={summ["W_var"]:.4f}({summ["W_var_err"]:.4f})  '
                  f'varW*n/V={summ["varW_x_nstep_over_V"]:.4f}  '
                  f'ESS={summ["ESS_frac"]:.5f}', flush=True)

    for L in [int(x) for x in args.only_L.split(',')]:
        row = [(ns, state['results'].get(f'L{L}_ns{ns}', {}))
               for ns in (64, 128, 256)]
        row = [(n, r) for n, r in row if r]
        if len(row) > 1:
            base = row[0][1]['varW_x_nstep_over_V']
            print(f'L={L} varW*n/V:', ' '.join(
                f'n={n}:{r["varW_x_nstep_over_V"]:.4f}({r["varW_x_nstep_over_V"] / base:+.3f}x)'
                for n, r in row), flush=True)

    with open(um.guard_write(DONE, OUT_DIR), 'w') as fh:
        fh.write('ok\n')
    print('wrote', OUT_JSON, flush=True)


if __name__ == '__main__':
    main()
