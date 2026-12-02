#!/usr/bin/env python3
"""Chunked, resumable config generation for the eta-fit statistics boost
(2026-07-29 plan: fix the equal-ESS eta fit weak points).

Differences from precise_eta.py (which is left untouched):
  * saves in CHUNKS of --chunk configs (a kill can never corrupt more than
    one chunk; the L128 2.9GB BadZipFile incident cannot recur),
  * resumable: existing complete chunks are counted and skipped,
  * VRAM-gated start (waits politely, never touches other processes),
  * loads checkpoints through snf_xy.loading (handles both naming schemes),
  * writes to a NEW directory (default configs_eta_v2/), so all published
    inputs stay immutable.

One (L, method) per invocation; the queue script runs them sequentially.

  python eta_boost_gen.py --L 32 --method snf --n_configs 100000
  python eta_boost_gen.py --L 48 --method ne  --n_configs 20000
"""
import argparse
import glob
import json
import math
import os
import time

import numpy as np
import torch

from snf_xy.physics import (XYAction, magnetization, internal_energy_total,
                            vortex_density)
from snf_xy.mc_local import init_update_local, local_thermalize, local_sweep
from snf_xy.montecarlo import checkerboard_masks
from snf_xy.loading import load_trained_flow
from snf_xy.vram_gate import wait_for_vram
from snf_xy import flow as fw

dtype = torch.float32


def chunk_paths(out_dir, L, method, beta):
    pat = os.path.join(out_dir, f'L{L}_{method}_b{beta:.2f}_c*.npz')
    return sorted(glob.glob(pat))


def valid_chunks(paths):
    """Count chunks that load cleanly (guards against a partial last write)."""
    n_ok, n_cfg = 0, 0
    for p in paths:
        try:
            with np.load(p) as d:
                n_cfg += int(d['W'].shape[0])
            n_ok += 1
        except Exception:
            print(f'[resume] corrupt chunk {p} -> deleting', flush=True)
            os.remove(p)
            break
    return n_ok, n_cfg


@torch.no_grad()
def gen_chunk(flow, pool, action, b0, refresh, n_cfg, batch, device):
    n_pass = (n_cfg + batch - 1) // batch
    N = n_pass * batch
    L = pool.shape[1]
    th = np.empty((N, L, L), np.float16)
    W = np.empty(N); M = np.empty(N); E = np.empty(N); Vx = np.empty(N)
    for p in range(n_pass):
        pool = refresh(pool, b0)
        idx = torch.randint(0, pool.shape[0], (batch,), device=device)
        x = pool[idx]
        s0 = action(x, b0)
        xo, w, *_ = flow(x, s0)
        sl = slice(p * batch, (p + 1) * batch)
        W[sl] = w.detach().cpu().numpy()
        M[sl] = magnetization(xo).cpu().numpy()
        E[sl] = internal_energy_total(xo).cpu().numpy()
        Vx[sl] = vortex_density(xo).cpu().numpy()
        th[sl] = xo.detach().to(torch.float16).cpu().numpy()
    return th, W, M, E, Vx, n_pass, pool


def quick_summary(out_dir, L, method, beta, V):
    W, M = [], []
    for p in chunk_paths(out_dir, L, method, beta):
        with np.load(p) as d:
            W.append(d['W']); M.append(d['M'])
    W = np.concatenate(W); M = np.concatenate(M)
    lw = -W; lw -= lw.max()
    w = np.exp(lw); w /= w.sum()
    ess_abs = 1.0 / np.sum(w * w)
    mag = float(np.sum(w * M))
    chi = float(beta * V * (np.sum(w * M * M) - mag ** 2))
    return {'N': int(len(W)), 'ESS_abs': float(ess_abs),
            'ESS_frac': float(ess_abs / len(W)), 'mag': mag, 'chi': chi,
            'max_weight': float(w.max())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--L', type=int, required=True)
    ap.add_argument('--method', choices=['snf', 'ne'], required=True)
    ap.add_argument('--beta', type=float, default=1.12)
    ap.add_argument('--gap', type=float, default=0.10)
    ap.add_argument('--n_configs', type=int, required=True)
    ap.add_argument('--chunk', type=int, default=16384)
    ap.add_argument('--batch', type=int, default=512)
    ap.add_argument('--pool', type=int, default=1024)
    ap.add_argument('--n_or', type=int, default=2)
    ap.add_argument('--out_dir', default='configs_eta_v2')
    ap.add_argument('--seed', type=int, default=20260729)
    ap.add_argument('--device', default='cuda')
    ap.add_argument('--min_free_mib', type=int, default=3000)
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    device = args.device if torch.cuda.is_available() else 'cpu'
    if device.startswith('cuda'):
        wait_for_vram(min_free_mib=args.min_free_mib, poll_s=60)

    L = args.L
    V = L * L
    b0 = args.beta - args.gap
    torch.manual_seed(args.seed + 1000 * L + (0 if args.method == 'snf' else 1))
    np.random.seed(args.seed + L)

    action = XYAction(2)
    masks = checkerboard_masks(L, L, device, dtype)
    delta0 = min(math.pi, 2.0 / max(b0, 0.2))

    def refresh(pl, b):
        return local_sweep(pl, b, 1.0, delta0, masks, n_or=1)

    if args.method == 'snf':
        flow, meta = load_trained_flow(L, args.beta, args.gap, device=device,
                                       dtype=dtype, n_or=args.n_or)
        print(f'[gen] SNF ckpt: {meta["path"]}', flush=True)
    else:
        betas = torch.linspace(b0 + args.gap / 64, args.beta, 64,
                               device=device, dtype=dtype)
        update = init_update_local(L, L, device, dtype, n_or=args.n_or)
        flow = fw.make_NED(betas, action, update, device)
        print('[gen] NE baseline (no smearing)', flush=True)

    done, n_have = valid_chunks(chunk_paths(args.out_dir, L, args.method, args.beta))
    print(f'[resume] {done} chunks / {n_have} configs already on disk', flush=True)

    pool = local_thermalize(args.pool, L, b0, 1.0, device, dtype,
                            n_therm=max(1000, 40 * L), n_or=2)

    k = done
    while n_have < args.n_configs:
        n_this = min(args.chunk, args.n_configs - n_have)
        t0 = time.time()
        th, W, M, E, Vx, npass, pool = gen_chunk(
            flow, pool, action, b0, refresh, n_this, args.batch, device)
        fout = os.path.join(args.out_dir,
                            f'L{L}_{args.method}_b{args.beta:.2f}_c{k:03d}.npz')
        tmp = fout + '.tmp.npz'
        np.savez_compressed(tmp, theta_f16=th, W=W, M=M, E=E, vortex=Vx,
                            L=L, beta=args.beta, gap=args.gap,
                            n_pass=npass, batch=args.batch, seed=args.seed,
                            protocol='g0.10_unified_20260729')
        os.replace(tmp, fout)
        n_have += len(W)
        k += 1
        print(f'[chunk {k:03d}] +{len(W)} -> {n_have}/{args.n_configs} '
              f'({time.time()-t0:.0f}s, {os.path.getsize(fout)/1e6:.0f}MB)',
              flush=True)

    s = quick_summary(args.out_dir, L, args.method, args.beta, V)
    mfile = os.path.join(args.out_dir, f'summary_L{L}_{args.method}.json')
    json.dump(s, open(mfile, 'w'), indent=2)
    print(f'[done] L={L} {args.method}: N={s["N"]} ESS_abs={s["ESS_abs"]:.0f} '
          f'(frac {s["ESS_frac"]:.4f}) |m|={s["mag"]:.5f} chi={s["chi"]:.4f}',
          flush=True)


if __name__ == '__main__':
    main()
