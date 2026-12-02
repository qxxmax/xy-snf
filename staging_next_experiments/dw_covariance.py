#!/usr/bin/env python3
r"""Step-resolved work-increment covariance along the annealing path.

PURPOSE
    var(W) = sum_{l,l'} cov(dW_l, dW_l') is an identity.  Measuring that matrix
    tests directly whether the driven path carries a separation of relaxation
    time scales, instead of inferring one from a two-component parametrization
    whose amplitude was back-derived from the same var(W) numbers.

    For the NE arm there is an exact per-sample identity,

        dW_l = (beta_l - beta_{l-1}) * E_tot(x_{l-1}),  beta_{-1} = beta_0,

    because dQ_l cancels the action difference at fixed coupling.  So the NE
    covariance matrix IS the autocovariance of the total energy along the
    driven path, times (gap/n_step)^2, and "is there a spectral gap" becomes
    "is the E_tot autocorrelation along the anneal single-exponential".  The
    script asserts this identity and reports the residual.

    No training.  Existing production checkpoints are read only.

    Flow.forward already records accumulated work when int_meas = n_step, but
    it accumulates in the configuration dtype (float32).  At L=128,
    |S| ~ 3.7e4 and the float32 reduction error is ~0.07 while dW_l ~ 0.15, so
    a float32 matrix would be dominated by a rounding floor that looks exactly
    like "no long-range correlation".  This script therefore reproduces the
    bookkeeping locally with a float64 action reduction.

INPUTS
    ckpts_matrix_L{32,64,128}/snf_O2_L{L}_bt1.120_g0.100.pt   (read only)
OUTPUTS
    staging_next_experiments/out_dw_cov/dw_covariance.json
    staging_next_experiments/out_dw_cov/dw_L{L}_{method}.npz
    staging_next_experiments/out_dw_cov/dw_covariance.done

EXPECTED RUNTIME (GPU, idle card)
    ~10 min per cell at L=32/64, ~35 min at L=128; six cells total.

GPU-or-CPU: GPU (VRAM-gated; ~4.5 GB free recommended).

LAUNCH
    C:\Users\mxq\miniconda3\envs\torch_env\python.exe ^
        staging_next_experiments\dw_covariance.py
    Optional: --only_L 32,64  --vortex_stride 2  --force
"""
from __future__ import annotations

import argparse
import math
import os
import time

import numpy as np
import torch

import uniform_meas as um
from uniform_meas import ROOT, STAGE

os.chdir(ROOT)

from snf_xy import flow as fw                                       # noqa: E402
from snf_xy.loading import build_flow_from_state, find_checkpoint   # noqa: E402
from snf_xy.mc_local import local_sweep                             # noqa: E402
from snf_xy.montecarlo import NED_update, checkerboard_masks        # noqa: E402
from snf_xy.physics import XYAction, vortex_density                 # noqa: E402
from matrix_o2 import make_kernel                                   # noqa: E402

OUT_DIR = os.path.join(STAGE, 'out_dw_cov')
OUT_JSON = os.path.join(OUT_DIR, 'dw_covariance.json')
DONE = os.path.join(OUT_DIR, 'dw_covariance.done')

B0, BT, GAP, NSTEP = 1.02, 1.12, 0.10, 64
POOL, BATCH, ROUND, SWEEPS = 1024, 256, 24, 8


def action64(x, beta):
    s = torch.zeros(x.shape[0], dtype=torch.float64, device=x.device)
    for mu in (1, 2):
        s = s + torch.cos(x - torch.roll(x, -1, dims=mu)).sum(dim=(1, 2),
                                                              dtype=torch.float64)
    return -float(beta) * s


@torch.no_grad()
def run_path(flow, x, b0, vortex_stride=1):
    """Return (W_l, E_tot, vortex); E_tot = -sum cos = action at beta = 1."""
    n = len(flow.couplings)
    s0 = action64(x, b0)
    Q = torch.zeros_like(s0)
    logJ = torch.zeros_like(s0)
    Wl = torch.empty(x.shape[0], n, dtype=torch.float64, device=x.device)
    El = torch.empty(x.shape[0], n, dtype=torch.float64, device=x.device)
    Vx = torch.zeros(x.shape[0], n, dtype=torch.float32, device=x.device)
    l = 0
    for lay in flow.layers:
        if isinstance(lay, NED_update):
            b_l = float(flow.couplings[l])
            El[:, l] = action64(x, 1.0)
            s_old = action64(x, b_l)
            x, _, _ = lay.forward(x)
            s_new = action64(x, b_l)
            Q = Q + (s_new - s_old)
            Wl[:, l] = s_new - s0 - Q - logJ
            if vortex_stride and l % vortex_stride == 0:
                Vx[:, l] = vortex_density(x).float()
            l += 1
        else:
            x, _, dj = lay.forward(x)
            logJ = logJ + dj.double()
    assert l == n, (l, n)
    return Wl, El, Vx


@torch.no_grad()
def collect(flow, pool, b0, n_round, batch, sweeps, vortex_stride):
    n_pool, L = pool.shape[0], pool.shape[1]
    masks = checkerboard_masks(L, L, pool.device, pool.dtype)
    d0 = min(math.pi, 2.0 / max(b0, 0.2))
    torch.manual_seed(um.SEED_MEAS)
    p = pool.clone()
    Ws, Es, Vs = [], [], []
    for r in range(n_round):
        if r:
            for _ in range(sweeps):
                p = local_sweep(p, b0, 1.0, d0, masks, n_or=1)
        for s in range(0, n_pool, batch):
            wl, el, vx = run_path(flow, p[s:s + batch].clone(), b0, vortex_stride)
            Ws.append(wl.cpu().numpy())
            Es.append(el.cpu().numpy())
            Vs.append(vx.cpu().numpy())
    return (np.concatenate(Ws), np.concatenate(Es), np.concatenate(Vs))


def tau_int(rho):
    s, t = 0.5, 1
    while t < len(rho):
        s += rho[t]
        if t >= 6.0 * s:
            break
        t += 1
    return float(s), int(t)


def analyse(Wl, El, Vx, betas, b0, n_round, n_pool, vortex_stride):
    dW = np.diff(Wl, axis=1, prepend=0.0)
    n = dW.shape[1]
    C = np.cov(dW, rowvar=False, ddof=1)
    diag = np.diag(C)
    varW = float(np.var(Wl[:, -1], ddof=1))
    off = float((C.sum() - diag.sum()) / C.sum())
    lag = np.array([np.mean([C[i, i + t] for i in range(n - t)])
                    for t in range(n)])
    rho = lag / lag[0]
    ti, tw = tau_int(rho)
    ev = np.linalg.eigvalsh(C)[::-1]
    pr = float(ev.sum() ** 2 / (ev ** 2).sum())
    p_over_N = n / dW.shape[0]
    mp = float(diag.mean() * (1 + math.sqrt(p_over_N)) ** 2)
    cum = np.array([C[:m + 1, :m + 1].sum() for m in range(n)])
    bl = np.concatenate(([b0], np.asarray(betas, dtype=np.float64)[:-1]))
    dbeta = np.asarray(betas, dtype=np.float64) - bl
    ne_res = float(np.abs(dW - dbeta[None, :] * El).max() / dW.std())
    vlag = None
    if vortex_stride == 1:
        Vc = Vx - Vx.mean(0, keepdims=True)
        cv = Vc.T @ Vc / (Vx.shape[0] - 1)
        dv = np.diag(cv)
        vlag = np.array([np.mean([cv[i, i + t] for i in range(n - t)])
                         for t in range(n)])
        vlag = vlag / vlag[0]
    corr = []
    for l in range(n):
        a, b = dW[:, l], Vx[:, l].astype(np.float64)
        corr.append(float(np.corrcoef(a, b)[0, 1]) if b.std() > 0 else float('nan'))
    return {
        'W_var': varW, 'W_var_from_cov': float(C.sum()),
        'check_cov_sum_rel': float(abs(C.sum() - varW) / varW),
        'check_dW_sum': float(np.abs(dW.sum(1) - Wl[:, -1]).max()),
        'check_NE_identity_rel': ne_res,
        'diag': diag.tolist(), 'offdiag_frac': off,
        'lag_autocov': lag.tolist(), 'lag_corr': rho.tolist(),
        'tau_int': ti, 'tau_window': tw,
        'eigvals': ev.tolist(), 'participation_ratio': pr,
        'p_over_N': p_over_N, 'mp_edge': mp,
        'cum_var_partial': cum.tolist(),
        'vortex_mean': Vx.mean(0).tolist(),
        'corr_dW_vortex': corr,
        'vortex_lag_corr': vlag.tolist() if vlag is not None else None,
        'tau_vortex': tau_int(vlag)[0] if vlag is not None else None,
        'N': int(dW.shape[0]), 'n_chains': n_pool, 'n_round': n_round,
    }, dW, C


def build(method, L, device, dtype):
    action = XYAction(2)
    betas = torch.linspace(B0 + GAP / NSTEP, BT, NSTEP, device=device, dtype=dtype)
    if method == 'NE':
        update = make_kernel('local', L, device, dtype, 2)
        flow = fw.make_NED(betas, action, update, device)
        flow.eval()
        return flow, action, betas, None
    ck = find_checkpoint(L, BT, GAP, method='O2')
    sd = torch.load(ck, map_location=device, weights_only=False)
    assert abs(sd['beta0'] - B0) < 1e-9 and sd['n_step'] == NSTEP and sd['L'] == L
    flow, action, betas = build_flow_from_state(sd, device, dtype, n_or=2)
    return flow, action, betas, ck


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--only_L', type=str, default='32,64,128')
    ap.add_argument('--methods', type=str, default='NE,O2')
    ap.add_argument('--vortex_stride', type=int, default=1)
    ap.add_argument('--min_free_mib', type=int, default=4500)
    ap.add_argument('--force', action='store_true')
    args = ap.parse_args()

    os.makedirs(OUT_DIR, exist_ok=True)
    device = um.require_gpu(args.min_free_mib)
    dtype = torch.float32
    state = um.load_json(OUT_JSON, {})
    state.setdefault('meta', {
        'script': 'dw_covariance.py', 'protocol': 'uniform_v1',
        'beta0': B0, 'beta_tar': BT, 'gap': GAP, 'n_step': NSTEP,
        'dtype_action': 'float64', 'seed_meas': um.SEED_MEAS,
        'meas': {'pool': POOL, 'batch': BATCH, 'n_round': ROUND,
                 'sweeps_between': SWEEPS, 'N': POOL * ROUND},
        'identity': 'NE: dW_l = (beta_l - beta_{l-1}) * E_tot(x_{l-1})'})
    state.setdefault('results', {})

    for L in [int(x) for x in args.only_L.split(',')]:
        pool = um.get_pool(L, B0, POOL, device, dtype)
        for method in args.methods.split(','):
            key = f'L{L}_{method}'
            npz = os.path.join(OUT_DIR, f'dw_{key}.npz')
            if state['results'].get(key, {}).get('done') and \
                    os.path.exists(npz) and not args.force:
                print(f'skip {key} (done)', flush=True)
                continue
            print(f'--- {key} ---', flush=True)
            t0 = time.time()
            flow, action, betas, ck = build(method, L, device, dtype)
            for p in flow.parameters():
                p.requires_grad_(False)
            a0 = action(pool[:8], B0).double().cpu().numpy()
            a1 = action64(pool[:8], B0).cpu().numpy()
            assert np.abs(a0 - a1).max() < 1e-2 * max(1.0, np.abs(a1).max() * 1e-4)
            Wl, El, Vx = collect(flow, pool, B0, ROUND, BATCH, SWEEPS,
                                 args.vortex_stride)
            res, dW, C = analyse(Wl, El, Vx, betas.cpu().numpy(), B0,
                                 ROUND, POOL, args.vortex_stride)
            if method == 'NE':
                assert res['check_NE_identity_rel'] < 1e-5, res['check_NE_identity_rel']
            res.update({'L': L, 'method': method, 'ckpt': ck,
                        'rho_summary': um.rho_summary(flow),
                        'sample_time_s': time.time() - t0,
                        'vortex_stride': args.vortex_stride,
                        'npz': os.path.basename(npz), 'done': True})
            np.savez_compressed(um.guard_write(npz, OUT_DIR), cov=C, dW=dW,
                                W_l=Wl.astype(np.float32),
                                E_tot=El, vortex=Vx,
                                betas=betas.cpu().numpy().astype(np.float64))
            state['results'][key] = res
            um.atomic_json(um.guard_write(OUT_JSON, OUT_DIR), state)
            print(f'  varW={res["W_var"]:.5f}  offdiag_frac={res["offdiag_frac"]:.4f}'
                  f'  tau_int={res["tau_int"]:.3f}  PR={res["participation_ratio"]:.2f}'
                  f'  lam1/mp={res["eigvals"][0] / res["mp_edge"]:.2f}', flush=True)

    with open(um.guard_write(DONE, OUT_DIR), 'w') as fh:
        fh.write('ok\n')
    print('wrote', OUT_JSON, flush=True)


if __name__ == '__main__':
    main()
