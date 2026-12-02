#!/usr/bin/env python3
"""Independent equilibrium sector reference for the 2D XY model.

Batched single-cluster Wolff updates (snf_xy/wolff.py) interleaved with local
Metropolis+overrelaxation sweeps (snf_xy/mc_local.py); both kernels satisfy
detailed balance at coupling beta, and the wrapping Wolff clusters change the
global winding sector, so the chain is ergodic across sectors.

Per measurement round it records, per configuration:
  q_abs   total plaquette vorticity count sum_p |q_p|
  wx_med, wy_med, wx0, wy0, ndis_x, ndis_y, wmax_row   winding labels
  min_margin, margin_counts (EPS_GRID)                 link-boundary margins
  M (|m|), E_tot                                       validation observables
  wind_changed  (0/1 vs the previous round, winding-mixing diagnostic)

Chunked + resumable; VRAM-gated; peak VRAM asserted and logged.

  python wolff_ref.py --L 128 --beta 1.12 --batch 256 --rounds 2400 \
      --n_wolff 2 --n_loc 1 --chunk_rounds 400 --out_dir out_wolff
"""
import argparse
import glob
import json
import math
import os
import sys
import time

import numpy as np
import torch

XY_ROOT = r'D:\thermohmcsnf2d\xy_snf'
sys.path.insert(0, XY_ROOT)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from snf_xy.wolff import wolff_sweep, wolff_thermalize          # noqa: E402
from snf_xy.mc_local import local_sweep                          # noqa: E402
from snf_xy.montecarlo import checkerboard_masks                 # noqa: E402
from snf_xy.vram_gate import wait_for_vram                       # noqa: E402
from sector_common import EPS_GRID                               # noqa: E402
from sector_torch import sector_stats_t                          # noqa: E402


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--L', type=int, required=True)
    ap.add_argument('--beta', type=float, required=True)
    ap.add_argument('--batch', type=int, default=256)
    ap.add_argument('--rounds', type=int, required=True,
                    help='total measurement rounds (samples = rounds*batch)')
    ap.add_argument('--chunk_rounds', type=int, default=400)
    ap.add_argument('--n_wolff', type=int, default=2)
    ap.add_argument('--n_loc', type=int, default=1)
    ap.add_argument('--n_therm', type=int, default=None)
    ap.add_argument('--seed', type=int, default=20260813)
    ap.add_argument('--device', default='cuda')
    ap.add_argument('--min_free_mib', type=int, default=6000)
    ap.add_argument('--out_dir', default='out_wolff')
    args = ap.parse_args()

    dtype = torch.float32
    # Gate BEFORE any CUDA initialization (nvidia-smi only): on this shared
    # machine torch.cuda init fails transiently while the card is held.
    if args.device.startswith('cuda'):
        if not wait_for_vram(min_free_mib=args.min_free_mib, poll_s=60,
                             timeout_s=6 * 3600):
            print('[wolff_ref] VRAM gate never opened; aborting politely',
                  flush=True)
            sys.exit(3)
        if not torch.cuda.is_available():
            print('[wolff_ref] CUDA unavailable after gate; aborting for '
                  'queue-level retry (never falling back to CPU)', flush=True)
            sys.exit(3)
    device = args.device
    if device.startswith('cuda'):
        torch.cuda.reset_peak_memory_stats()

    L, beta = args.L, args.beta
    tag = f'L{L}_b{beta:.2f}'
    os.makedirs(args.out_dir, exist_ok=True)
    eps_grid = torch.tensor(EPS_GRID, dtype=dtype, device=device)
    masks = checkerboard_masks(L, L, device, dtype)
    delta_loc = min(math.pi, 2.0 / max(beta, 0.2))
    n_therm = args.n_therm or max(400, 3 * L)

    done = sorted(glob.glob(os.path.join(args.out_dir, f'wolff_{tag}_c*.npz')))
    k0 = len(done)
    rounds_done = 0
    for p in done:
        try:
            with np.load(p) as d:
                rounds_done += int(d['q_abs'].shape[0]) // args.batch
        except Exception:
            print(f'[wolff_ref] corrupt chunk {p}; ignoring rest', flush=True)
            break
    print(f'[wolff_ref] {tag}: resume with {k0} chunks / {rounds_done} rounds',
          flush=True)

    torch.manual_seed(args.seed + 7919 * k0 + 13 * L + int(beta * 1000))
    t0 = time.time()
    th = wolff_thermalize(args.batch, L, beta, 1.0, device, dtype,
                          n_therm=n_therm)
    for _ in range(20):
        th = local_sweep(th, beta, 1.0, delta_loc, masks, n_or=2)
    print(f'[wolff_ref] thermalized in {time.time()-t0:.0f}s', flush=True)

    prev_wind = None
    k = k0
    while rounds_done < args.rounds:
        n_this = min(args.chunk_rounds, args.rounds - rounds_done)
        acc = None
        t0 = time.time()
        for _ in range(n_this):
            for _ in range(args.n_wolff):
                th = wolff_sweep(th, beta, 1.0)
            for _ in range(args.n_loc):
                th = local_sweep(th, beta, 1.0, delta_loc, masks, n_or=2)
            st = sector_stats_t(th, EPS_GRID)
            st['M'] = (torch.sqrt(torch.cos(th).mean(dim=(1, 2)) ** 2
                                  + torch.sin(th).mean(dim=(1, 2)) ** 2))
            dxl = th - torch.roll(th, -1, dims=2)
            dyl = th - torch.roll(th, -1, dims=1)
            st['E'] = -(torch.cos(dxl).sum(dim=(1, 2))
                        + torch.cos(dyl).sum(dim=(1, 2)))
            wind = torch.stack([st['wx_med'], st['wy_med']], dim=1)
            if prev_wind is None:
                st['wind_changed'] = torch.zeros(th.shape[0], dtype=torch.int8,
                                                 device=device)
            else:
                st['wind_changed'] = (wind != prev_wind).any(dim=1).to(torch.int8)
            prev_wind = wind
            if acc is None:
                acc = {kk: [] for kk in st}
            for kk, v in st.items():
                acc[kk].append(v.cpu().numpy())
        out = {kk: np.concatenate(v, axis=0) for kk, v in acc.items()}
        fout = os.path.join(args.out_dir, f'wolff_{tag}_c{k:03d}.npz')
        tmp = fout + '.tmp.npz'
        np.savez_compressed(tmp, L=L, beta=beta, batch=args.batch,
                            n_wolff=args.n_wolff, n_loc=args.n_loc,
                            eps_grid=EPS_GRID, seed=args.seed, **out)
        os.replace(tmp, fout)
        rounds_done += n_this
        k += 1
        peak = (torch.cuda.max_memory_allocated() / 2 ** 20
                if device.startswith('cuda') else 0.0)
        print(f'[wolff_ref] {tag} chunk {k:03d}: +{n_this * args.batch} '
              f'samples ({time.time()-t0:.0f}s) rounds {rounds_done}/'
              f'{args.rounds} peakVRAM={peak:.0f}MiB', flush=True)
        if peak > 2048:
            print('[wolff_ref] WARNING peak VRAM above 2 GiB budget', flush=True)

    meta = {'tag': tag, 'L': L, 'beta': beta, 'batch': args.batch,
            'rounds': rounds_done, 'samples': rounds_done * args.batch,
            'n_wolff': args.n_wolff, 'n_loc': args.n_loc,
            'n_therm': n_therm,
            'peak_vram_mib': (torch.cuda.max_memory_allocated() / 2 ** 20
                              if device.startswith('cuda') else 0.0)}
    with open(os.path.join(args.out_dir, f'wolff_{tag}_meta.json'), 'w',
              encoding='utf-8') as f:
        json.dump(meta, f, indent=1)
    print(f'[wolff_ref] {tag} done: {meta}', flush=True)


if __name__ == '__main__':
    main()
