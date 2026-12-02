#!/usr/bin/env python3
"""Instrumented SNF production sampler: standard sampling path (identical
protocol to eta_boost_gen.py / the equal-ESS production), but with per-substep
topological instrumentation of the deterministic transport.

For every trajectory it records
  W, Q, logJ, S_end                        generalized-work bookkeeping
  x0 sector: q_abs_0, wx_med_0, wy_med_0, wmax_row_0
  endpoint sector: q_abs, q_net, wx_med, wy_med, wx0, wy0, ndis_x, ndis_y,
                   wmax_row, min_margin, margin_counts, M, E
  det_cross_links   number of link crossings of +-pi during the 256
                    deterministic checkerboard substeps (wrap jumps > pi)
  det_flips         number of plaquette vorticity changes during those substeps
  det_flip_substeps number of substeps with at least one flip
  det_wind_changes  winding-label changes across deterministic layers
  stoch_flips       plaquette vorticity changes across stochastic kernels
                    (per-layer net field difference, summed over layers)
  stoch_wind_changes winding-label changes across stochastic kernels
  min_margin_traj   min over substeps of the pre-substep link margin
  max_dtheta_traj   max realized single-site |delta theta| over all substeps
  qabs_path         sum_p |q_p| after layers 8,16,...,64 (lag along the path)

The instrumented smearing replicates XYStoutSmearingO2.forward line by line
(using the module's own _accumulate_Z and masks); on the first batch the
result is verified against layer.forward on a cloned input.

  python instrumented_gen.py --L 128 --n_samples 32768 --batch 256 \
      --chunk 4096 --out_dir out_instr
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

from snf_xy.loading import load_trained_flow                     # noqa: E402
from snf_xy.mc_local import local_thermalize, local_sweep        # noqa: E402
from snf_xy.montecarlo import checkerboard_masks, NED_update     # noqa: E402
from snf_xy.smearing_o2 import XYStoutSmearingO2                 # noqa: E402
from snf_xy.vram_gate import wait_for_vram                       # noqa: E402
from sector_common import EPS_GRID                               # noqa: E402
from sector_torch import (wrap_t, link_diffs_t, plaq_q_t,        # noqa: E402
                          winding_labels_t, sector_stats_t)

TWO_PI = 2.0 * math.pi


def smear_substep(layer, cfgs, sm, eo, mask):
    """Replicates one masked substep of XYStoutSmearingO2.forward exactly."""
    Zr, Zi = layer._accumulate_Z(cfgs, sm, eo)
    R = torch.sqrt(Zr ** 2 + Zi ** 2 + 1e-30)
    alpha = torch.atan2(Zi, Zr)
    cosdiff = torch.cos(cfgs - alpha)
    wr = torch.cos(cfgs) + Zr
    wi = torch.sin(cfgs) + Zi
    theta_new = torch.atan2(wi, wr)
    num = 1.0 + R * cosdiff
    den = 1.0 + 2.0 * R * cosdiff + R ** 2
    logjac_site = (torch.log(num.clamp(min=1e-30))
                   - torch.log(den.clamp(min=1e-30)))
    new_cfgs = mask * theta_new + (1.0 - mask) * cfgs
    dlogJ = (mask * logjac_site).sum(dim=(1, 2))
    return new_cfgs, dlogJ


@torch.no_grad()
def instrumented_smear(layer, x, ctr):
    """Apply one full smearing layer with crossing instrumentation."""
    dlogJ_total = torch.zeros(x.shape[0], dtype=x.dtype, device=x.device)
    dx_pre, dy_pre = link_diffs_t(x)
    q_pre = plaq_q_t(dx_pre, dy_pre)
    for sm in range(layer.smearing_steps):
        for eo, mask in enumerate(layer.masks):
            margin_pre = torch.minimum(
                (math.pi - dx_pre.abs()).amin(dim=(1, 2)),
                (math.pi - dy_pre.abs()).amin(dim=(1, 2)))
            ctr['min_margin_traj'] = torch.minimum(ctr['min_margin_traj'],
                                                   margin_pre)
            x_new, dlogJ = smear_substep(layer, x, sm, eo, mask)
            dlogJ_total += dlogJ
            dth = (wrap_t(x_new - x).abs() * mask).amax(dim=(1, 2))
            ctr['max_dtheta_traj'] = torch.maximum(ctr['max_dtheta_traj'], dth)
            dx_post, dy_post = link_diffs_t(x_new)
            crossed = (((dx_post - dx_pre).abs() > math.pi).sum(dim=(1, 2))
                       + ((dy_post - dy_pre).abs() > math.pi).sum(dim=(1, 2)))
            ctr['det_cross_links'] += crossed.to(torch.int32)
            q_post = plaq_q_t(dx_post, dy_post)
            nf = (q_post != q_pre).sum(dim=(1, 2)).to(torch.int32)
            ctr['det_flips'] += nf
            ctr['det_flip_substeps'] += (nf > 0).to(torch.int32)
            x = x_new
            dx_pre, dy_pre, q_pre = dx_post, dy_post, q_post
    return x, dlogJ_total


def verify_layer(layer, x):
    """Instrumented substeps must reproduce layer.forward bit for bit."""
    ctr = dict(det_cross_links=torch.zeros(x.shape[0], dtype=torch.int32,
                                           device=x.device),
               det_flips=torch.zeros(x.shape[0], dtype=torch.int32,
                                     device=x.device),
               det_flip_substeps=torch.zeros(x.shape[0], dtype=torch.int32,
                                             device=x.device),
               min_margin_traj=torch.full((x.shape[0],), 10.0, device=x.device),
               max_dtheta_traj=torch.zeros(x.shape[0], device=x.device))
    xa, ja = instrumented_smear(layer, x.clone(), ctr)
    xb, _, jb = layer.forward(x.clone())
    dth = wrap_t(xa - xb).abs().max().item()
    dj = (ja - jb).abs().max().item()
    return dth, dj


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--L', type=int, required=True)
    ap.add_argument('--beta_tar', type=float, default=1.12)
    ap.add_argument('--gap', type=float, default=0.10)
    ap.add_argument('--n_samples', type=int, required=True)
    ap.add_argument('--batch', type=int, default=256)
    ap.add_argument('--chunk', type=int, default=4096)
    ap.add_argument('--pool', type=int, default=1024)
    ap.add_argument('--n_or', type=int, default=2)
    ap.add_argument('--seed', type=int, default=20260813)
    ap.add_argument('--device', default='cuda')
    ap.add_argument('--min_free_mib', type=int, default=6000)
    ap.add_argument('--out_dir', default='out_instr')
    args = ap.parse_args()

    dtype = torch.float32
    torch.set_default_dtype(dtype)
    # Gate BEFORE any CUDA initialization (nvidia-smi only); abort rather
    # than fall back to CPU, so the queue can retry with a fresh process.
    if args.device.startswith('cuda'):
        if not wait_for_vram(min_free_mib=args.min_free_mib, poll_s=60,
                             timeout_s=6 * 3600):
            print('[instr] VRAM gate never opened; aborting politely',
                  flush=True)
            sys.exit(3)
        if not torch.cuda.is_available():
            print('[instr] CUDA unavailable after gate; aborting for '
                  'queue-level retry (never falling back to CPU)', flush=True)
            sys.exit(3)
    device = args.device
    if device.startswith('cuda'):
        torch.cuda.reset_peak_memory_stats()

    L = args.L
    b0 = args.beta_tar - args.gap
    tag = f'L{L}'
    os.makedirs(args.out_dir, exist_ok=True)

    done = sorted(glob.glob(os.path.join(args.out_dir, f'instr_{tag}_c*.npz')))
    k0, n_have = 0, 0
    for p in done:
        try:
            with np.load(p) as d:
                n_have += int(d['W'].shape[0])
            k0 += 1
        except Exception:
            print(f'[instr] corrupt chunk {p}; stopping resume count', flush=True)
            break
    print(f'[instr] {tag}: resume {k0} chunks / {n_have} samples', flush=True)
    if n_have >= args.n_samples:
        print('[instr] target already reached', flush=True)
        return

    torch.manual_seed(args.seed + 1000 * L + 17 * k0)
    np.random.seed(args.seed + L + k0)

    flow, meta = load_trained_flow(L, args.beta_tar, args.gap, device=device,
                                   dtype=dtype, root=XY_ROOT, n_or=args.n_or)
    action = meta['action']
    print(f'[instr] ckpt {meta["path"]}', flush=True)

    masks = checkerboard_masks(L, L, device, dtype)
    delta0 = min(math.pi, 2.0 / max(b0, 0.2))
    t0 = time.time()
    pool = local_thermalize(args.pool, L, b0, 1.0, device, dtype,
                            n_therm=max(1000, 40 * L), n_or=2)
    print(f'[instr] pool thermalized in {time.time()-t0:.0f}s', flush=True)

    smear_layers = [l for l in flow.layers
                    if isinstance(l, XYStoutSmearingO2)]
    x_test = pool[:min(8, args.pool)].clone()
    worst = (0.0, 0.0)
    for lay in smear_layers:
        d1, d2 = verify_layer(lay, x_test)
        worst = (max(worst[0], d1), max(worst[1], d2))
    print(f'[instr] substep replication check: max|dtheta|={worst[0]:.3e} '
          f'max|dlogJ|={worst[1]:.3e}', flush=True)

    B = args.batch
    n_layer_probe = 8      # record q_abs after every 8th annealing layer
    k = k0
    while n_have < args.n_samples:
        n_this = min(args.chunk, args.n_samples - n_have)
        n_pass = (n_this + B - 1) // B
        rec = None
        t0 = time.time()
        for p in range(n_pass):
            pool = local_sweep(pool, b0, 1.0, delta0, masks, n_or=1)
            idx = torch.randint(0, pool.shape[0], (B,), device=device)
            x = pool[idx]
            s0 = action(x, b0)

            st0 = sector_stats_t(x, EPS_GRID)
            ctr = dict(
                det_cross_links=torch.zeros(B, dtype=torch.int32, device=device),
                det_flips=torch.zeros(B, dtype=torch.int32, device=device),
                det_flip_substeps=torch.zeros(B, dtype=torch.int32, device=device),
                min_margin_traj=torch.full((B,), 10.0, device=device),
                max_dtheta_traj=torch.zeros(B, device=device))
            det_wind = torch.zeros(B, dtype=torch.int32, device=device)
            sto_wind = torch.zeros(B, dtype=torch.int32, device=device)
            sto_flips = torch.zeros(B, dtype=torch.int32, device=device)

            Q = torch.zeros(B, dtype=dtype, device=device)
            logJ = torch.zeros(B, dtype=dtype, device=device)
            dx_c, dy_c = link_diffs_t(x)
            _, _, wx_c, wy_c = winding_labels_t(dx_c, dy_c)
            q_c = plaq_q_t(dx_c, dy_c)
            qabs_path = []
            l_ned = 0
            for layer in flow.layers:
                if isinstance(layer, NED_update):
                    xn, dQ, _ = layer.forward(x)
                    Q += dQ
                    x = xn
                    dx_n, dy_n = link_diffs_t(x)
                    q_n = plaq_q_t(dx_n, dy_n)
                    sto_flips += (q_n != q_c).sum(dim=(1, 2)).to(torch.int32)
                    _, _, wx_n, wy_n = winding_labels_t(dx_n, dy_n)
                    sto_wind += ((wx_n != wx_c) | (wy_n != wy_c)).to(torch.int32)
                    wx_c, wy_c, q_c = wx_n, wy_n, q_n
                    l_ned += 1
                    if l_ned % n_layer_probe == 0:
                        qabs_path.append(
                            q_c.abs().sum(dim=(1, 2)).to(torch.int32))
                else:
                    x, dlogJ = instrumented_smear(layer, x, ctr)
                    logJ += dlogJ
                    dx_n, dy_n = link_diffs_t(x)
                    q_n = plaq_q_t(dx_n, dy_n)
                    _, _, wx_n, wy_n = winding_labels_t(dx_n, dy_n)
                    det_wind += ((wx_n != wx_c) | (wy_n != wy_c)).to(torch.int32)
                    wx_c, wy_c, q_c = wx_n, wy_n, q_n

            s_end = action(x, flow.couplings[-1])
            W = s_end - s0 - Q - logJ
            st1 = sector_stats_t(x, EPS_GRID)
            M = torch.sqrt(torch.cos(x).mean(dim=(1, 2)) ** 2
                           + torch.sin(x).mean(dim=(1, 2)) ** 2)
            dxl = x - torch.roll(x, -1, dims=2)
            dyl = x - torch.roll(x, -1, dims=1)
            E = -(torch.cos(dxl).sum(dim=(1, 2))
                  + torch.cos(dyl).sum(dim=(1, 2)))

            row = dict(
                W=W, Q=Q, logJ=logJ, S_end=s_end, M=M, E=E,
                q_abs_0=st0['q_abs'], wx_med_0=st0['wx_med'],
                wy_med_0=st0['wy_med'], wmax_row_0=st0['wmax_row'],
                q_abs=st1['q_abs'], q_net=st1['q_net'],
                wx_med=st1['wx_med'], wy_med=st1['wy_med'],
                wx0=st1['wx0'], wy0=st1['wy0'],
                ndis_x=st1['ndis_x'], ndis_y=st1['ndis_y'],
                wmax_row=st1['wmax_row'], min_margin=st1['min_margin'],
                margin_counts=st1['margin_counts'],
                det_cross_links=ctr['det_cross_links'],
                det_flips=ctr['det_flips'],
                det_flip_substeps=ctr['det_flip_substeps'],
                det_wind_changes=det_wind, stoch_wind_changes=sto_wind,
                stoch_flips=sto_flips,
                min_margin_traj=ctr['min_margin_traj'],
                max_dtheta_traj=ctr['max_dtheta_traj'],
                qabs_path=torch.stack(qabs_path, dim=1)
                if qabs_path else torch.zeros((B, 0), dtype=torch.int32))
            if rec is None:
                rec = {kk: [] for kk in row}
            for kk, v in row.items():
                rec[kk].append(v.cpu().numpy())

        out = {kk: np.concatenate(v, axis=0) for kk, v in rec.items()}
        fout = os.path.join(args.out_dir, f'instr_{tag}_c{k:03d}.npz')
        tmp = fout + '.tmp.npz'
        np.savez_compressed(tmp, L=L, beta_tar=args.beta_tar, gap=args.gap,
                            batch=B, seed=args.seed, eps_grid=EPS_GRID,
                            ckpt=meta['path'],
                            replication_check=np.array(worst), **out)
        os.replace(tmp, fout)
        n_have += out['W'].shape[0]
        k += 1
        peak = (torch.cuda.max_memory_allocated() / 2 ** 20
                if device.startswith('cuda') else 0.0)
        print(f'[instr] {tag} chunk {k:03d}: +{out["W"].shape[0]} '
              f'({time.time()-t0:.0f}s) total {n_have}/{args.n_samples} '
              f'peakVRAM={peak:.0f}MiB', flush=True)
        if peak > 2048:
            print('[instr] WARNING peak VRAM above 2 GiB budget', flush=True)

    meta_out = {'tag': tag, 'L': L, 'n_samples': n_have,
                'batch': B, 'ckpt': meta['path'],
                'replication_check_max_dtheta': worst[0],
                'replication_check_max_dlogJ': worst[1],
                'peak_vram_mib': (torch.cuda.max_memory_allocated() / 2 ** 20
                                  if device.startswith('cuda') else 0.0)}
    with open(os.path.join(args.out_dir, f'instr_{tag}_meta.json'), 'w',
              encoding='utf-8') as f:
        json.dump(meta_out, f, indent=1)
    print(f'[instr] {tag} done: {meta_out}', flush=True)


if __name__ == '__main__':
    main()
