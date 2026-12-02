#!/usr/bin/env python3
r"""Four-arm transport ablation at beta 1.02 -> 1.12, gap 0.10, n_step 64.

PURPOSE
    Separate "the gain comes from a learned transport" from "the gain comes
    from any fixed action-gradient escort".  Arms, all sharing one prior pool,
    one local kernel and one RNG stream:

      NE              identity transport
      escort_matched  frozen single-shell NN1, rho_1 fixed, |Z| <= 0.24
      escort_full     frozen single-shell NN1, rho_1 fixed, |Z| <= 0.96
      NN1             trained single-shell NN1, |Z| <= 0.24
      O2              trained NN1+NN4 production checkpoint, |Z| <= 0.24

    The escort scalar is chosen by a scan at L=16 and then frozen.  Two escort
    arms are reported: one at the production invertibility budget (|Z| <= 0.24,
    the R_max quoted in the manuscript) and one allowed four times that budget.
    If escort loses even at 4x the budget, the negative result is strong.

    XYStoutSmearing (method='NN1') and XYStoutSmearingO2 enforce DIFFERENT
    invertibility bounds: the former caps rho*R with R<=4, i.e. |Z| <= 0.96,
    the latter caps |Z| <= rho_max_total.  The trained NN1 arm therefore uses
    method='O2' with shells='NN1' so that it shares the production budget; the
    legacy method='NN1' path is deliberately not used.

INPUTS
    ckpts_matrix_L{32,64}/snf_O2_L{L}_bt1.120_g0.100.pt   (read only)
    staging_next_experiments/pools/pool_L{L}_b1.020_n*.pt (created once)
OUTPUTS
    staging_next_experiments/out_escort_ablation/escort_ablation.json
    staging_next_experiments/out_escort_ablation/W_{arm}_L{L}.npz
    ckpts_escort_ablation_L{L}/snf_O2_local_L{L}_bt1.120_g0.100.pt (new dir)
    staging_next_experiments/out_escort_ablation/escort_ablation.done

EXPECTED RUNTIME (GPU, idle card)
    L=16 rho scan ~15 min; measurement arms ~10 min each;
    the single trained arm ~35 min at L=32 and ~60 min at L=64.

GPU-or-CPU: GPU (VRAM-gated; ~5 GB free recommended).

LAUNCH
    C:\Users\mxq\miniconda3\envs\torch_env\python.exe ^
        staging_next_experiments\escort_ablation.py
    Optional: --only_L 32  --only_arms NE,escort_matched  --force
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

from matrix_o2 import train_eval                                    # noqa: E402
from snf_xy import flow as fw                                       # noqa: E402
from snf_xy.loading import build_flow_from_state, find_checkpoint   # noqa: E402
from snf_xy.mc_local import local_sweep, local_thermalize           # noqa: E402
from snf_xy.montecarlo import checkerboard_masks                    # noqa: E402
from snf_xy.physics import XYAction                                 # noqa: E402
from snf_xy.smearing_o2 import XYStoutSmearingO2                    # noqa: E402
from matrix_o2 import make_kernel                                   # noqa: E402

OUT_DIR = os.path.join(STAGE, 'out_escort_ablation')
OUT_JSON = os.path.join(OUT_DIR, 'escort_ablation.json')
DONE = os.path.join(OUT_DIR, 'escort_ablation.done')

B0, BT, GAP, NSTEP = 1.02, 1.12, 0.10, 64
CELL = 'bt1.120_g0.100'
PROD_RHO_MAX = 0.24
FULL_RHO_MAX = 0.96
MATCHED_RHO1_CAP = PROD_RHO_MAX / 4.0

SCAN_L, SCAN_POOL, SCAN_BATCH, SCAN_ROUND = 16, 1024, 512, 8
ARM_POOL, ARM_BATCH, ARM_ROUND, SWEEPS = 1024, 256, 48, 8
ARMS = ('NE', 'escort_matched', 'escort_full', 'NN1', 'O2')


def rho_grid():
    g = [0.0]
    g += list(np.geomspace(1e-5, 1e-2, 13))
    g += [0.02, 0.03, 0.04, 0.06, 0.09, 0.12, 0.16, 0.20, 0.235]
    g += [-1e-4, -1e-3, -1e-2, -0.06]
    return sorted({float(f'{x:.10g}') for x in g})


def betas_for(L, device, dtype):
    return torch.linspace(B0 + GAP / NSTEP, BT, NSTEP, device=device, dtype=dtype)


def escort_flow(L, betas, action, device, dtype, rho1, rho_max_total):
    update = make_kernel('local', L, device, dtype, 2)

    def sf():
        return XYStoutSmearingO2(L, L, 2, device, dtype, smearing_steps=2,
                                 shells=('NN1',), rho_max_total=rho_max_total)

    flow = fw.make_SNF(betas, action, update, sf, device)
    set_escort_rho(flow, rho1, rho_max_total)
    flow.eval()
    return flow


def set_escort_rho(flow, rho1, rho_max_total):
    """rho_1 = (rho_max_total/4) * tanh(raw); invert for raw and freeze."""
    rk = rho_max_total / 4.0
    frac = max(min(rho1 / rk, 0.999999), -0.999999)
    raw = math.atanh(frac)
    n = 0
    for lay in flow.layers:
        if hasattr(lay, 'raw'):
            assert lay.n_sh == 1 and lay.shell_sizes == [4], lay.shells
            assert abs(lay.rho_k_max[0] - rk) < 1e-12
            lay.raw.data.fill_(raw)
            lay.raw.requires_grad_(False)
            n += 1
    assert n == len(flow.couplings), (n, len(flow.couplings))
    got = float(flow.layers[0].rho_per_shell(0, 0)[0])
    assert abs(got - rho1) <= 1e-6 * max(abs(rho1), 1e-6) + 1e-12, (got, rho1)
    return raw, got


def production_args(n_meas=2, shells='NN1', rho_max=PROD_RHO_MAX):
    return SimpleNamespace(n_step=NSTEP, smearing_steps=2, n_or=2, batch=96,
                           pool=384, n_meas=n_meas, N_era=25, N_epoch=6,
                           base_lr=3e-3, rho_max=rho_max, shells=shells,
                           kernel='local', full_metrics=False)


def run_scan(device, dtype, state, force=False):
    if state.get('rho_scan_L16', {}).get('done') and not force:
        return state['rho_scan_L16']
    action = XYAction(2)
    betas = betas_for(SCAN_L, device, dtype)
    pool = um.get_pool(SCAN_L, B0, SCAN_POOL, device, dtype)
    grid, rec = rho_grid(), {'grid': [], 'varW': [], 'varW_err': [],
                             'ESS': [], 'W_mean': []}
    t0 = time.time()
    for rho1 in grid:
        flow = escort_flow(SCAN_L, betas, action, device, dtype, rho1, FULL_RHO_MAX)
        W, nr, npl = um.measure(flow, action, pool, B0, SCAN_ROUND, SCAN_BATCH, SWEEPS)
        s, _ = um.summarize(W, nr, npl)
        rec['grid'].append(rho1)
        rec['varW'].append(s['W_var'])
        rec['varW_err'].append(s['W_var_err'])
        rec['ESS'].append(s['ESS_frac'])
        rec['W_mean'].append(s['W_mean'])
        print(f'  rho1={rho1:+.6g}  varW={s["W_var"]:.5f}({s["W_var_err"]:.5f})'
              f'  ESS={s["ESS_frac"]:.4f}', flush=True)
    v = np.asarray(rec['varW'])
    g = np.asarray(rec['grid'])
    rec['rho_star_full'] = float(g[int(v.argmin())])
    m = g <= MATCHED_RHO1_CAP
    rec['rho_star_matched'] = float(g[m][int(v[m].argmin())])
    rec['rho_star_by_ESS'] = float(g[int(np.argmax(rec['ESS']))])
    rec['rho_star_by_Wmean'] = float(g[int(np.argmin(rec['W_mean']))])
    rec['matched_rho1_cap'] = MATCHED_RHO1_CAP
    rec['N'] = SCAN_ROUND * SCAN_POOL
    rec['wall_s'] = time.time() - t0
    rec['done'] = True
    ne = rec['varW'][rec['grid'].index(0.0)]
    rec['identity_varW_at_rho0'] = ne
    print(f'  rho_star_matched={rec["rho_star_matched"]:.6g}  '
          f'rho_star_full={rec["rho_star_full"]:.6g}', flush=True)
    return rec


def build_arm(arm, L, betas, action, device, dtype, scan):
    if arm == 'NE':
        update = make_kernel('local', L, device, dtype, 2)
        flow = fw.make_NED(betas, action, update, device)
        flow.eval()
        return flow, None
    if arm == 'escort_matched':
        return escort_flow(L, betas, action, device, dtype,
                           scan['rho_star_matched'], PROD_RHO_MAX), None
    if arm == 'escort_full':
        return escort_flow(L, betas, action, device, dtype,
                           scan['rho_star_full'], FULL_RHO_MAX), None
    if arm == 'NN1':
        cdir = os.path.join(ROOT, f'ckpts_escort_ablation_L{L}')
        ck = os.path.join(cdir, f'snf_O2_local_L{L}_{CELL}.pt')
        assert find_checkpoint(L, BT, GAP, method='O2') != ck
        if not os.path.exists(ck):
            um.guard_write(cdir, cdir)
            tp = local_thermalize(384, L, B0, 1.0, device, dtype,
                                  n_therm=max(800, 30 * L), n_or=2)
            masks = checkerboard_masks(L, L, device, dtype)
            d0 = min(math.pi, 2.0 / max(B0, 0.2))
            train_eval('O2', action, tp, betas, B0,
                       lambda pl, b: local_sweep(pl, b, 1.0, d0, masks, n_or=1),
                       production_args(), device, dtype, L,
                       ckpt_dir=cdir, cell_key=CELL)
        sd = torch.load(ck, map_location=device, weights_only=False)
        assert sd['shells'] == 'NN1' and abs(sd['rho_max'] - PROD_RHO_MAX) < 1e-12
        flow, _, _ = build_flow_from_state(sd, device, dtype, n_or=2)
        return flow, ck
    if arm == 'O2':
        ck = find_checkpoint(L, BT, GAP, method='O2')
        sd = torch.load(ck, map_location=device, weights_only=False)
        assert abs(sd['beta0'] - B0) < 1e-9 and sd['n_step'] == NSTEP
        assert sd['shells'] == 'NN1,NN4' and sd['L'] == L
        flow, _, _ = build_flow_from_state(sd, device, dtype, n_or=2)
        return flow, ck
    raise ValueError(arm)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--only_L', type=str, default='32,64')
    ap.add_argument('--only_arms', type=str, default=','.join(ARMS))
    ap.add_argument('--min_free_mib', type=int, default=5000)
    ap.add_argument('--force', action='store_true')
    args = ap.parse_args()

    os.makedirs(OUT_DIR, exist_ok=True)
    device = um.require_gpu(args.min_free_mib)
    dtype = torch.float32
    state = um.load_json(OUT_JSON, {})
    state.setdefault('meta', {
        'script': 'escort_ablation.py', 'protocol': 'uniform_v1',
        'beta0': B0, 'beta_tar': BT, 'gap': GAP, 'n_step': NSTEP,
        'kernel': 'local', 'n_or': 2, 'seed_meas': um.SEED_MEAS,
        'meas': {'pool': ARM_POOL, 'batch': ARM_BATCH, 'n_round': ARM_ROUND,
                 'sweeps_between': SWEEPS, 'N': ARM_POOL * ARM_ROUND,
                 'blocks': 'independent chains = pool rows'},
        'budgets': {'production_Z_max': PROD_RHO_MAX,
                    'escort_full_Z_max': FULL_RHO_MAX,
                    'matched_rho1_cap': MATCHED_RHO1_CAP}})
    state.setdefault('results', {})
    state.setdefault('paired', {})

    print('=== rho scan at L=16 ===', flush=True)
    state['rho_scan_L16'] = run_scan(device, dtype, state, force=args.force)
    um.atomic_json(um.guard_write(OUT_JSON, OUT_DIR), state)
    scan = state['rho_scan_L16']

    action = XYAction(2)
    for L in [int(x) for x in args.only_L.split(',')]:
        key = f'L{L}'
        state['results'].setdefault(key, {})
        betas = betas_for(L, device, dtype)
        pool = um.get_pool(L, B0, ARM_POOL, device, dtype)
        wstore = {}
        for arm in [a for a in ARMS if a in args.only_arms.split(',')]:
            cell = state['results'][key].get(arm, {})
            npz = os.path.join(OUT_DIR, f'W_{arm}_L{L}.npz')
            if cell.get('done') and os.path.exists(npz) and not args.force:
                wstore[arm] = np.load(npz)['W']
                print(f'skip {key}/{arm} (done)', flush=True)
                continue
            print(f'--- {key} / {arm} ---', flush=True)
            t0 = time.time()
            flow, ck = build_arm(arm, L, betas, action, device, dtype, scan)
            for p in flow.parameters():
                p.requires_grad_(False)
            train_t = time.time() - t0
            t1 = time.time()
            W, nr, npl = um.measure(flow, action, pool, B0, ARM_ROUND,
                                    ARM_BATCH, SWEEPS)
            assert np.isfinite(W).all()
            summ, _ = um.summarize(W, nr, npl)
            summ.update({'arm': arm, 'L': L, 'ckpt': ck,
                         'build_time_s': train_t,
                         'sample_time_s': time.time() - t1,
                         'rho_summary': um.rho_summary(flow),
                         'npz': os.path.basename(npz), 'done': True})
            np.savez_compressed(um.guard_write(npz, OUT_DIR), W=W,
                                n_round=nr, n_pool=npl)
            state['results'][key][arm] = summ
            wstore[arm] = W
            um.atomic_json(OUT_JSON, state)
            print(f'  varW={summ["W_var"]:.5f}({summ["W_var_err"]:.5f})  '
                  f'ESS={summ["ESS_frac"]:.4f}({summ["ESS_frac_err"]:.4f})',
                  flush=True)

        pk = {}
        for a, b in (('escort_matched', 'NE'), ('escort_full', 'NE'),
                     ('NN1', 'NE'), ('O2', 'NE'), ('NN1', 'escort_matched'),
                     ('O2', 'escort_matched'), ('O2', 'NN1')):
            if a in wstore and b in wstore:
                d, e = um.paired_delta(np.var, wstore[a], wstore[b],
                                       ARM_ROUND, ARM_POOL)
                de, ee = um.paired_delta(um.ess_frac, wstore[a], wstore[b],
                                         ARM_ROUND, ARM_POOL)
                pk[f'{a}-{b}'] = {'d_varW': d, 'd_varW_err': e,
                                  'd_ESS': de, 'd_ESS_err': ee}
        state['paired'][key] = pk
        um.atomic_json(OUT_JSON, state)

    um.atomic_json(OUT_JSON, state)
    with open(um.guard_write(DONE, OUT_DIR), 'w') as fh:
        fh.write('ok\n')
    print('wrote', OUT_JSON, flush=True)


if __name__ == '__main__':
    main()
