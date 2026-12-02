#!/usr/bin/env python3
r"""Chunked, resumable config generation from an EXPLICIT checkpoint path.

PURPOSE
    eta_boost_gen.py locates checkpoints via snf_xy.loading.DEFAULT_SEARCH_DIRS,
    which does not know about the new adaptive-schedule directories
    (ckpts_matrix_adaptive_L128, ckpts_matrix_adaptive_L192, ...).  This small
    wrapper accepts --ckpt <path> directly and reuses eta_boost_gen's chunked /
    resumable / VRAM-gated generation machinery by import, so loading.py and
    eta_boost_gen.py stay untouched.

    Crucial difference vs. snf_xy.loading.build_flow_from_state: adaptive
    checkpoints store the actual (non-linear) beta grid under sd['betas'];
    the flow MUST be rebuilt on that grid (the per-layer smearing weights are
    tied to their beta nodes).  We use the stored grid when present and fall
    back to the linspace convention otherwise, so plain matrix_o2.py
    checkpoints work too.

INPUTS
    --ckpt        path to a .pt saved by matrix_o2.py or matrix_o2_adaptive.py
    --n_configs   total configs to produce (resumes from existing chunks)
    --tag         method tag used in output filenames (default 'snfada')
    L / beta_tar / gap / n_step / shells are read from the checkpoint itself.

OUTPUTS
    <out_dir>/L{L}_{tag}_b{beta:.2f}_c###.npz   (same fields/format as
        eta_boost_gen.py: theta_f16, W, M, E, vortex, ... protocol tag)
    <out_dir>/summary_L{L}_{tag}.json           (N, ESS_abs, ESS_frac, mag, chi)

EXPECTED RUNTIME (GPU)
    Same as eta_boost_gen.py for the same L / n_configs / batch:
    L=128 100k @ batch 256: ~0.5-3.5h;  L=192 50k @ batch 128: ~2-4h.

GPU-or-CPU: GPU (VRAM-gated start; falls back to CPU only if CUDA absent).

LAUNCH (from D:\thermohmcsnf2d\xy_snf, or anywhere -- the script chdirs):
    C:\Users\mxq\miniconda3\envs\torch_env\python.exe ^
        staging_next_experiments\gen_from_ckpt.py ^
        --ckpt ckpts_matrix_adaptive_L128\snf_O2_local_adaptive_lam0.2_L128_bt1.120_g0.100.pt ^
        --n_configs 100000 --chunk 8192 --batch 256 --min_free_mib 5000
"""
import argparse
import json
import math
import os
import sys
import time

# Make the repo root importable + the cwd, so eta_boost_gen's relative output
# paths (configs_eta_v2/...) land in the same place as the production runs.
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
os.chdir(ROOT)

import numpy as np
import torch

from snf_xy.physics import XYAction
from snf_xy.mc_local import init_update_local, local_thermalize, local_sweep
from snf_xy.montecarlo import checkerboard_masks
from snf_xy.smearing import XYStoutSmearing
from snf_xy.smearing_o2 import XYStoutSmearingO2
from snf_xy.vram_gate import wait_for_vram
from snf_xy.flow import make_SNF

# chunked generation machinery, reused (not copied) from the production script
from eta_boost_gen import chunk_paths, valid_chunks, gen_chunk, quick_summary

dtype = torch.float32


def build_flow_from_ckpt(path, device, n_or=2):
    """Rebuild the flow exactly on the beta grid it was trained on.

    Uses sd['betas'] (saved by matrix_o2_adaptive.py) when present; otherwise
    reconstructs the matrix_o2.py linspace grid.  Returns (flow, sd).
    """
    sd = torch.load(path, map_location=device, weights_only=False)
    L = sd['L']
    b0 = sd['beta0']
    bt = sd['beta_tar']
    ns = sd.get('n_step', 64)
    if 'betas' in sd:
        betas = torch.tensor(sd['betas'], device=device, dtype=dtype)
    else:
        betas = torch.linspace(b0 + (bt - b0) / ns, bt, ns,
                               device=device, dtype=dtype)
    action = XYAction(2)
    update = init_update_local(L, L, device, dtype, n_or=n_or)
    ms = sd['smearing_steps']
    rho_max = sd.get('rho_max', 0.24)
    if sd.get('method', 'O2') == 'O2':
        shells = tuple(sd['shells'].split(','))

        def sf():
            return XYStoutSmearingO2(L, L, 2, device, dtype,
                                     smearing_steps=ms, shells=shells,
                                     rho_max_total=rho_max)
    else:
        def sf():
            return XYStoutSmearing(L, L, 2, device, dtype,
                                   smearing_steps=ms, rho_max=rho_max)
    flow = make_SNF(betas, action, update, sf, device)
    flow.load_state_dict(sd['flow_state'])
    flow.eval()
    return flow, sd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt', required=True,
                    help='explicit path to a trained SNF checkpoint (.pt)')
    ap.add_argument('--n_configs', type=int, required=True)
    ap.add_argument('--tag', default='snfada',
                    help="method tag in output filenames (default 'snfada'; "
                         "must differ from 'snf'/'ne' to avoid collisions)")
    ap.add_argument('--chunk', type=int, default=16384)
    ap.add_argument('--batch', type=int, default=512)
    ap.add_argument('--pool', type=int, default=1024)
    ap.add_argument('--n_or', type=int, default=2)
    ap.add_argument('--out_dir', default='configs_eta_v2')
    ap.add_argument('--seed', type=int, default=20260731)
    ap.add_argument('--device', default='cuda')
    ap.add_argument('--min_free_mib', type=int, default=4000)
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    device = args.device if torch.cuda.is_available() else 'cpu'
    if device.startswith('cuda'):
        wait_for_vram(min_free_mib=args.min_free_mib, poll_s=60)

    flow, sd = build_flow_from_ckpt(args.ckpt, device, n_or=args.n_or)
    L = sd['L']
    beta = float(sd['beta_tar'])
    gap = beta - float(sd['beta0'])
    V = L * L
    b0 = float(sd['beta0'])
    print(f'[gen] ckpt: {args.ckpt}', flush=True)
    print(f'[gen] L={L} beta_tar={beta:.3f} gap={gap:.3f} '
          f'schedule={sd.get("schedule", "linear")} '
          f'lambda_varw={sd.get("lambda_varw", 0.0)}', flush=True)

    torch.manual_seed(args.seed + 1000 * L)
    np.random.seed(args.seed + L)

    action = XYAction(2)
    masks = checkerboard_masks(L, L, device, dtype)
    delta0 = min(math.pi, 2.0 / max(b0, 0.2))

    def refresh(pl, b):
        return local_sweep(pl, b, 1.0, delta0, masks, n_or=1)

    done, n_have = valid_chunks(chunk_paths(args.out_dir, L, args.tag, beta))
    print(f'[resume] {done} chunks / {n_have} configs already on disk',
          flush=True)

    pool = local_thermalize(args.pool, L, b0, 1.0, device, dtype,
                            n_therm=max(1000, 40 * L), n_or=2)

    k = done
    while n_have < args.n_configs:
        n_this = min(args.chunk, args.n_configs - n_have)
        t0 = time.time()
        th, W, M, E, Vx, npass, pool = gen_chunk(
            flow, pool, action, b0, refresh, n_this, args.batch, device)
        fout = os.path.join(args.out_dir,
                            f'L{L}_{args.tag}_b{beta:.2f}_c{k:03d}.npz')
        tmp = fout + '.tmp.npz'
        np.savez_compressed(tmp, theta_f16=th, W=W, M=M, E=E, vortex=Vx,
                            L=L, beta=beta, gap=gap,
                            n_pass=npass, batch=args.batch, seed=args.seed,
                            ckpt=os.path.basename(args.ckpt),
                            protocol='g0.10_unified_20260729')
        os.replace(tmp, fout)
        n_have += len(W)
        k += 1
        print(f'[chunk {k:03d}] +{len(W)} -> {n_have}/{args.n_configs} '
              f'({time.time()-t0:.0f}s, {os.path.getsize(fout)/1e6:.0f}MB)',
              flush=True)

    s = quick_summary(args.out_dir, L, args.tag, beta, V)
    s['ckpt'] = args.ckpt
    mfile = os.path.join(args.out_dir, f'summary_L{L}_{args.tag}.json')
    json.dump(s, open(mfile, 'w'), indent=2)
    print(f'[done] L={L} {args.tag}: N={s["N"]} ESS_abs={s["ESS_abs"]:.0f} '
          f'(frac {s["ESS_frac"]:.4f}) |m|={s["mag"]:.5f} chi={s["chi"]:.4f}',
          flush=True)


if __name__ == '__main__':
    main()
