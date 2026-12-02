#!/usr/bin/env python3
r"""Thermalized Wolff equilibrium references at L=96 and L=128, configs retained.

PURPOSE
    The manuscript validates L>=48 against local Metropolis-overrelaxation
    ensembles only, i.e. against the same kernel the SNF itself uses, run in
    equilibrium instead of along a driven path.  That is not an algorithmically
    independent check, and it is weakest exactly where the paper's own slow-mode
    argument bites.  Wolff references already exist at L=48 and L=64 (they agree
    with the local references) but not at L=96, which is inside the
    Weber-Minnhagen fit range, nor at L=128.

    Unlike ref_chain_aware.py this script RETAINS the spin configurations, so
    any observable or resampling scheme can be rebuilt later without
    regenerating the ensemble.

MEMORY DISCIPLINE (the reason this is a separate script)
    Configurations are streamed to disk in small chunks and never accumulated,
    so resident memory stays flat at a few hundred MB.  Before thermalization
    and before every chunk the script checks TOTAL SYSTEM memory and blocks
    while the machine as a whole is above --ram_cap_gb, so it can never be the
    process that pushes the host into swap.  It also VRAM-gates and never
    touches any other process.

INPUTS   none (equilibrium sampling from a random start)
OUTPUTS  under --out_dir (default E:, which has the space)
    ref_wolff_L{L}_b1.120_configs.json      observables + errors + provenance
    ref_wolff_L{L}_b1.120_configs.npz       raw per-measurement quantities
    configs_L{L}/chunk_XXXX.npy             (chunk_meas, chains, L, L) float32
    configs_L{L}/manifest.json              chunk index, resume state

EXPECTED RUNTIME (GPU, shared card)
    L=96  ~3 h  (24000 thermalization flips + 100 x 100 gap flips)
    L=128 ~6 h  (32000 thermalization flips + 100 x 120 gap flips)
DISK     L=96 ~0.9 GB, L=128 ~1.7 GB of configurations.

GPU-or-CPU: GPU (VRAM ~150-270 MiB; host RAM ~0.9 GB).

LAUNCH
    C:\Users\mxq\miniconda3\envs\torch_env\python.exe ^
        staging_next_experiments\wolff_ref_configs.py --L 96
    Optional: --chains 256 --n_meas 100 --ram_cap_gb 55 --dry_run
"""
from __future__ import annotations

import argparse
import ctypes
import json
import math
import os
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
os.chdir(ROOT)

import ref_chain_aware as rca                                       # noqa: E402
from snf_xy.physics import wrap_angle                               # noqa: E402
from snf_xy.vram_gate import wait_for_vram                          # noqa: E402
from snf_xy.wolff import wolff_sweep                                # noqa: E402

DEFAULT_OUT = r'E:\xy_snf_refs_wolff_20260827'
PRESET = {96: dict(chains=256, n_meas=100, gap=100, n_therm=24000),
          128: dict(chains=256, n_meas=100, gap=120, n_therm=32000)}


class MEMORYSTATUSEX(ctypes.Structure):
    _fields_ = [('dwLength', ctypes.c_ulong), ('dwMemoryLoad', ctypes.c_ulong),
                ('ullTotalPhys', ctypes.c_ulonglong),
                ('ullAvailPhys', ctypes.c_ulonglong),
                ('ullTotalPageFile', ctypes.c_ulonglong),
                ('ullAvailPageFile', ctypes.c_ulonglong),
                ('ullTotalVirtual', ctypes.c_ulonglong),
                ('ullAvailVirtual', ctypes.c_ulonglong),
                ('ullAvailExtendedVirtual', ctypes.c_ulonglong)]


def sys_mem_gb():
    """(total, used) physical memory of the whole machine, in GiB."""
    m = MEMORYSTATUSEX()
    m.dwLength = ctypes.sizeof(m)
    if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m)):
        raise OSError('GlobalMemoryStatusEx failed')
    tot = m.ullTotalPhys / 2 ** 30
    return tot, tot - m.ullAvailPhys / 2 ** 30


def oom_retry(fn, *a, tag='', min_free_mib=3000, **kw):
    """Run fn; on CUDA OOM free the cache, wait for VRAM, and retry forever.

    A one-shot gate at launch is not enough: another job can take the card
    hours into a long thermalization, which is exactly how the first attempt
    at L=96 died.
    """
    while True:
        try:
            return fn(*a, **kw)
        except Exception as e:
            if 'out of memory' not in str(e).lower():
                raise
            print(f'  [oom{tag}] {type(e).__name__}; releasing cache and waiting',
                  flush=True)
            try:
                torch.cuda.empty_cache()
            except Exception:
                pass
            time.sleep(60)
            wait_for_vram(min_free_mib=min_free_mib, poll_s=60)


@torch.no_grad()
def thermalize_ckpt(L, beta, chains, n_therm, device, dtype, ck_path,
                    beta_start=0.4, anneal_frac=0.5, ck_every=2000,
                    min_free_mib=3000):
    """rca.thermalize's Wolff schedule, made restartable and OOM-tolerant.

    Schedule is copied from ref_chain_aware.thermalize so that the L=96/128
    references stay comparable with the existing L=48/64 ones.
    """
    n_ramp = max(1, int(anneal_frac * n_therm))
    ramp = [beta_start + (beta - beta_start) * i / max(n_ramp - 1, 1)
            for i in range(n_ramp)]
    schedule = ramp + [beta] * (n_therm - n_ramp)
    start = 0
    if os.path.exists(ck_path):
        d = torch.load(ck_path, map_location=device, weights_only=False)
        theta = d['theta'].to(device=device, dtype=dtype)
        start = int(d['step'])
        print(f'  [therm] resuming at {start}/{n_therm}', flush=True)
    else:
        theta = torch.rand(chains, L, L, device=device, dtype=dtype) * 2 * math.pi
    t0 = time.time()
    for i in range(start, n_therm):
        theta = oom_retry(wolff_sweep, theta, schedule[i], 1.0,
                          tag=':therm', min_free_mib=min_free_mib)
        if (i + 1) % ck_every == 0 or i == n_therm - 1:
            torch.save({'theta': theta.detach().cpu(), 'step': i + 1}, ck_path)
            el = time.time() - t0
            done = i + 1 - start
            print(f'  [therm] {i+1}/{n_therm}  {el:.0f}s  '
                  f'{el/max(done,1)*(n_therm-i-1):.0f}s left', flush=True)
    return wrap_angle(theta)


def wait_for_ram(cap_gb, need_gb, tag='', poll_s=30, verbose=True):
    """Block while the WHOLE MACHINE would exceed cap_gb if we used need_gb."""
    while True:
        tot, used = sys_mem_gb()
        if used + need_gb <= cap_gb:
            if verbose:
                print(f'  [ram{tag}] used {used:.1f} + need {need_gb:.1f} '
                      f'<= cap {cap_gb:.1f} GB of {tot:.1f}, go', flush=True)
            return used
        print(f'  [ram{tag}] used {used:.1f} GB, need {need_gb:.1f}, '
              f'cap {cap_gb:.1f} -- waiting {poll_s}s', flush=True)
        time.sleep(poll_s)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--L', type=int, required=True, choices=(96, 128))
    ap.add_argument('--beta', type=float, default=1.12)
    ap.add_argument('--chains', type=int, default=None)
    ap.add_argument('--n_meas', type=int, default=None)
    ap.add_argument('--gap', type=int, default=None)
    ap.add_argument('--n_therm', type=int, default=None)
    ap.add_argument('--chunk_meas', type=int, default=5)
    ap.add_argument('--ram_cap_gb', type=float, default=55.0)
    ap.add_argument('--min_free_mib', type=int, default=2000)
    ap.add_argument('--seed', type=int, default=20260827)
    ap.add_argument('--out_dir', type=str, default=DEFAULT_OUT)
    ap.add_argument('--dry_run', action='store_true')
    args = ap.parse_args()

    p = dict(PRESET[args.L])
    for k in ('chains', 'n_meas', 'gap', 'n_therm'):
        if getattr(args, k) is not None:
            p[k] = getattr(args, k)
    L, beta = args.L, args.beta
    stem = f'ref_wolff_L{L}_b{beta:.3f}_configs'
    out = args.out_dir
    cdir = os.path.join(out, f'configs_L{L}')
    os.makedirs(cdir, exist_ok=True)
    man_path = os.path.join(cdir, 'manifest.json')
    jsn = os.path.join(out, stem + '.json')

    cfg_bytes = p['chains'] * L * L * 4
    chunk_gb = cfg_bytes * args.chunk_meas / 2 ** 30
    need_gb = max(1.2, 3 * chunk_gb + 1.0)
    total_gb = cfg_bytes * p['n_meas'] / 2 ** 30
    tot, used = sys_mem_gb()
    print(f'L={L} beta={beta} chains={p["chains"]} n_meas={p["n_meas"]} '
          f'gap={p["gap"]} n_therm={p["n_therm"]}', flush=True)
    print(f'  configs: {total_gb:.2f} GB on disk, chunk buffer {chunk_gb*1024:.0f} MB, '
          f'process budget {need_gb:.1f} GB', flush=True)
    print(f'  system now: used {used:.1f} / {tot:.1f} GB, cap {args.ram_cap_gb} GB', flush=True)
    if os.path.exists(jsn):
        print(f'  [skip] {jsn} exists', flush=True)
        return 0
    if args.dry_run:
        return 0

    wait_for_ram(args.ram_cap_gb, need_gb, tag=':start')
    wait_for_vram(min_free_mib=args.min_free_mib, poll_s=60)

    device, dtype = 'cuda', torch.float32
    torch.manual_seed(args.seed)
    man = {'L': L, 'beta': beta, 'chunks': [], 'done_meas': 0, **p}
    if os.path.exists(man_path):
        man = json.loads(open(man_path, encoding='utf-8').read())
        print(f'  resuming at measurement {man["done_meas"]}', flush=True)

    t0 = time.time()
    theta = thermalize_ckpt(L, beta, p['chains'], p['n_therm'], device, dtype,
                            os.path.join(cdir, 'therm_ckpt.pt'),
                            min_free_mib=args.min_free_mib)
    t_therm = time.time() - t0
    print(f'  thermalized in {t_therm:.0f}s', flush=True)

    acc = {k: [] for k in ('Ax', 'Bx', 'Ay', 'By', 'mx', 'my', 'nvort')}
    buf = []
    t0 = time.time()
    for i in range(p['n_meas']):
        with torch.no_grad():
            for _ in range(p['gap']):
                theta = oom_retry(wolff_sweep, theta, beta, 1.0, tag=':meas',
                                  min_free_mib=args.min_free_mib)
            q = rca.raw_quantities(theta)
        for k in acc:
            acc[k].append(q[k])
        buf.append(wrap_angle(theta).to(torch.float32).cpu().numpy())
        if len(buf) == args.chunk_meas or i == p['n_meas'] - 1:
            wait_for_ram(args.ram_cap_gb, need_gb, tag=':chunk', verbose=False)
            idx = len(man['chunks'])
            cp = os.path.join(cdir, f'chunk_{idx:04d}.npy')
            np.save(cp, np.stack(buf))
            man['chunks'].append({'file': os.path.basename(cp),
                                  'n_meas': len(buf), 'first_meas': i - len(buf) + 1})
            man['done_meas'] = i + 1
            with open(man_path, 'w', encoding='utf-8') as fh:
                json.dump(man, fh, indent=1)
            buf = []
        if (i + 1) % 10 == 0 or i == p['n_meas'] - 1:
            el = time.time() - t0
            _, used = sys_mem_gb()
            print(f'    meas {i+1}/{p["n_meas"]}  {el:.0f}s  '
                  f'{el/(i+1)*(p["n_meas"]-i-1):.0f}s left  sys_used={used:.1f} GB',
                  flush=True)
    t_meas = time.time() - t0

    raw = {k: np.concatenate(v) for k, v in acc.items()}
    est = rca.error_estimates(raw, beta, L * L, p['n_meas'], p['chains'],
                              n_boot=400)
    payload = {'stem': stem, 'kernel': 'wolff', 'L': L, 'beta': beta,
               'chains': p['chains'], 'n_meas': p['n_meas'], 'gap': p['gap'],
               'n_therm': p['n_therm'], 'n_or': 2, 'seed': args.seed,
               'N_samples': p['n_meas'] * p['chains'], 'device': device,
               'torch': torch.__version__,
               't_thermalize_s': t_therm, 't_measure_s': t_meas,
               'configs_dir': cdir, 'configs_gb': total_gb,
               'ram_cap_gb': args.ram_cap_gb,
               'note': 'configurations retained; chain-level jackknife is the '
                       'primary error estimate',
               **est}
    np.savez_compressed(os.path.join(out, stem + '.npz'),
                        n_meas=p['n_meas'], n_chains=p['chains'], **raw)
    with open(jsn, 'w', encoding='utf-8') as fh:
        json.dump(payload, fh, indent=1, default=float)
    print(f'  wrote {jsn}', flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
