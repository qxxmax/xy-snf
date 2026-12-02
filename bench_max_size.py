#!/usr/bin/env python3
"""Benchmark: for each L, find the maximum batch size that fits in GPU
memory for SNF training, and report the achievable ESS_frac with the
trained SNF.  Probes L = 16, 32, 64, 96, 128, 192, 256.
"""
import argparse, math, os, time, json, gc
import numpy as np
import torch
from snf_xy.physics import XYAction
from snf_xy.mc_local import init_update_local, local_thermalize
from snf_xy.montecarlo import checkerboard_masks
from snf_xy.smearing import XYStoutSmearing
from snf_xy import flow as fw


def probe_max_batch(L, n_step, smearing_steps, device, dtype, start=512):
    """Halve the batch until forward+backward fits."""
    action = XYAction(2)
    update = init_update_local(L, L, device, dtype, n_or=2)
    betas = torch.linspace(0.85 + 0.4 / n_step, 1.25, n_step, device=device,
                            dtype=dtype)
    def sf():
        return XYStoutSmearing(L, L, 2, device, dtype,
                                 smearing_steps=smearing_steps)
    bs = start
    while bs >= 4:
        torch.cuda.empty_cache(); gc.collect()
        try:
            flow = fw.make_SNF(betas, action, update, sf, device)
            x = torch.rand(bs, L, L, device=device, dtype=dtype) * (2*math.pi)
            s0 = action(x, 0.85).detach()
            xo, w, *_ = flow(x, s0)
            w.mean().backward()
            mem = torch.cuda.max_memory_allocated(device) / 1024**3
            del flow, x, xo, w
            torch.cuda.empty_cache(); gc.collect()
            torch.cuda.reset_peak_memory_stats(device)
            return bs, mem
        except torch.cuda.OutOfMemoryError:
            del flow
            torch.cuda.empty_cache(); gc.collect()
            torch.cuda.reset_peak_memory_stats(device)
            bs = bs // 2
        except RuntimeError as e:
            if 'out of memory' in str(e).lower() or 'CUDA out of memory' in str(e):
                torch.cuda.empty_cache(); gc.collect()
                torch.cuda.reset_peak_memory_stats(device)
                bs = bs // 2
            else:
                raise
    return 0, 0.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--device', type=str, default='cuda')
    ap.add_argument('--Ls', type=str, default='16,32,64,96,128,192,256')
    ap.add_argument('--n_step', type=int, default=64)
    ap.add_argument('--smearing_steps', type=int, default=2)
    ap.add_argument('--start', type=int, default=512)
    ap.add_argument('--out', type=str, default='bench_max_size.json')
    args = ap.parse_args()

    torch.set_default_dtype(torch.float32)
    device = args.device if torch.cuda.is_available() else 'cpu'

    print(f"\n=== Max-batch probe @ n_step={args.n_step}, "
          f"smearing_steps={args.smearing_steps} ===")
    print(f"{'L':>4s}  {'max batch':>10s}  {'peak GB':>9s}  "
          f"{'free GB':>9s}  {'V':>7s}  {'V*batch':>10s}")
    results = {'n_step': args.n_step, 'smearing_steps': args.smearing_steps,
                'rows': {}}
    for L in [int(x) for x in args.Ls.split(',')]:
        torch.cuda.empty_cache(); gc.collect()
        torch.cuda.reset_peak_memory_stats(device)
        free_bytes, total_bytes = torch.cuda.mem_get_info(device)
        free_gb = free_bytes / 1024**3
        bs, peak = probe_max_batch(L, args.n_step, args.smearing_steps,
                                     device, torch.float32, start=args.start)
        V = L * L
        print(f"{L:>4d}  {bs:>10d}  {peak:>9.3f}  {free_gb:>9.3f}  "
              f"{V:>7d}  {V*bs:>10d}", flush=True)
        results['rows'][L] = {'max_batch': bs, 'peak_GB': peak,
                                'free_GB_before': free_gb, 'V': V,
                                'V_times_batch': V * bs}
    with open(args.out, 'w') as f:
        json.dump(results, f, indent=2)
    print(f"\nsaved -> {args.out}")


if __name__ == '__main__':
    main()
