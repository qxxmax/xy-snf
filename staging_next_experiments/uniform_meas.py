#!/usr/bin/env python3
r"""Shared measurement protocol for the transport-ablation experiment round.

PURPOSE
    One measurement convention for every arm, so that arms are comparable.

    Bootstrap blocks are independent thermalized chains (rows of the pool);
    local_thermalize builds each row from its own random start with its own
    update stream, so the row index is an exact independent unit and no
    autocorrelation-time estimate is needed.  collect_W in matrix_o2.py draws
    pool rows WITH REPLACEMENT and refreshes every 4th batch, so its output is
    not iid and cannot carry a naive bootstrap; that is why this module exists.

    Every arm replays the same cached pool and the same measurement seed.
    Smearing layers draw no random numbers and NE / SNF flows contain the same
    number of NED_update layers, so all arms consume identical RNG streams and
    arm differences are common-random-number paired.  Paired bootstrap on the
    difference is far tighter than combining two marginal errors.

INPUTS   cached pools under staging_next_experiments/pools/
OUTPUTS  none directly; imported by the three experiment scripts.
GPU-or-CPU: GPU (callers VRAM-gate before allocating).
"""
from __future__ import annotations

import ctypes
import json
import math
import os
import sys
import time

import numpy as np
import torch


def xy_root() -> str:
    here = os.path.dirname(os.path.abspath(__file__))
    root = os.path.dirname(here)
    if not os.path.isdir(os.path.join(root, 'snf_xy')):
        raise FileNotFoundError(f'snf_xy not found under {root}')
    if root not in sys.path:
        sys.path.insert(0, root)
    return root


ROOT = xy_root()
STAGE = os.path.join(ROOT, 'staging_next_experiments')
POOL_DIR = os.path.join(STAGE, 'pools')

from snf_xy.mc_local import local_sweep, local_thermalize          # noqa: E402
from snf_xy.montecarlo import checkerboard_masks                    # noqa: E402
from snf_xy.vram_gate import wait_for_vram                          # noqa: E402

SEED_MEAS = 20260827
SEED_POOL = 20260827
N_BOOT = 400


def require_gpu(min_free_mib: int) -> str:
    if not torch.cuda.is_available():
        raise SystemExit(
            'CUDA unavailable in this interpreter. Use '
            r'C:\Users\mxq\miniconda3\envs\torch_env\python.exe')
    wait_for_vram(min_free_mib=min_free_mib, poll_s=60)
    return 'cuda'


def guard_write(path: str, *roots: str) -> str:
    ap = os.path.abspath(path)
    if not any(ap.startswith(os.path.abspath(r)) for r in roots):
        raise RuntimeError(f'refusing to write outside allowed roots: {ap}')
    return path


def atomic_json(path: str, obj) -> None:
    tmp = path + '.tmp'
    with open(tmp, 'w', encoding='utf-8') as fh:
        json.dump(obj, fh, indent=1)
    os.replace(tmp, path)


def load_json(path: str, default=None):
    if os.path.exists(path):
        with open(path, encoding='utf-8') as fh:
            return json.load(fh)
    return default if default is not None else {}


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


def wait_for_ram(cap_gb=55.0, need_gb=2.0, tag='', poll_s=30):
    """Block while the WHOLE MACHINE would exceed cap_gb if we used need_gb."""
    while True:
        tot, used = sys_mem_gb()
        if used + need_gb <= cap_gb:
            return used
        print(f'  [ram{tag}] used {used:.1f} GB + need {need_gb:.1f} > cap '
              f'{cap_gb:.1f} of {tot:.1f} -- waiting {poll_s}s', flush=True)
        time.sleep(poll_s)


def oom_retry(fn, *a, tag='', min_free_mib=3000, **kw):
    """Run fn; on CUDA OOM free the cache, wait for VRAM, retry."""
    while True:
        try:
            return fn(*a, **kw)
        except Exception as e:
            if 'out of memory' not in str(e).lower():
                raise
            print(f'  [oom{tag}] {type(e).__name__}; waiting for VRAM', flush=True)
            try:
                torch.cuda.empty_cache()
            except Exception:
                pass
            time.sleep(60)
            wait_for_vram(min_free_mib=min_free_mib, poll_s=60)


def get_pool(L: int, b0: float, n_pool: int, device: str, dtype,
             n_therm: int | None = None) -> torch.Tensor:
    """Load the cached prior pool for (L, b0, n_pool), creating it once.

    n_therm defaults to the production convention max(800, 30L); passing a
    larger value writes a separately named cache so the two can be compared.
    """
    os.makedirs(POOL_DIR, exist_ok=True)
    nt = n_therm if n_therm is not None else max(800, 30 * L)
    suffix = '' if n_therm is None else f'_t{nt}'
    path = os.path.join(POOL_DIR, f'pool_L{L}_b{b0:.3f}_n{n_pool}{suffix}.pt')
    if os.path.exists(path):
        p = torch.load(path, map_location=device).to(dtype)
        assert tuple(p.shape) == (n_pool, L, L), (path, tuple(p.shape))
        return p
    torch.manual_seed(SEED_POOL + L)
    p = local_thermalize(n_pool, L, b0, 1.0, device, dtype, n_therm=nt, n_or=2)
    guard_write(path, POOL_DIR)
    torch.save(p.cpu(), path)
    return p.to(device)


@torch.no_grad()
def measure(flow, action, pool, b0, n_round, batch, sweeps_between,
            seed=SEED_MEAS, n_or=1):
    """Return (W float64[N], n_round, n_pool). Sample index is r*n_pool + chain."""
    n_pool, L = pool.shape[0], pool.shape[1]
    assert n_pool % batch == 0, (n_pool, batch)
    masks = checkerboard_masks(L, L, pool.device, pool.dtype)
    delta0 = min(math.pi, 2.0 / max(b0, 0.2))
    torch.manual_seed(seed)
    p = pool.clone()
    out = []
    for r in range(n_round):
        if r:
            for _ in range(sweeps_between):
                p = local_sweep(p, b0, 1.0, delta0, masks, n_or=n_or)
        for s in range(0, n_pool, batch):
            x = p[s:s + batch].clone()
            w = flow(x, action(x, b0))[1]
            out.append(w.double().cpu().numpy())
    return np.concatenate(out), n_round, n_pool


def chain_boot(stat, W, n_round, n_pool, picks=None, n_boot=N_BOOT, seed=0):
    """Bootstrap over chains. Returns (samples, picks) so arms can share picks."""
    Wm = W.reshape(n_round, n_pool)
    if picks is None:
        picks = np.random.default_rng(seed).integers(0, n_pool,
                                                     size=(n_boot, n_pool))
    return np.array([stat(Wm[:, p].ravel()) for p in picks]), picks


def ess_frac(W) -> float:
    lw = -np.asarray(W, dtype=np.float64)
    lw = lw - lw.max()
    w = np.exp(lw)
    w /= w.sum()
    return float(1.0 / (w ** 2).sum() / len(w))


def free_energy(W) -> float:
    W = np.asarray(W, dtype=np.float64)
    m = W.mean()
    return float(-np.log(np.mean(np.exp(-(W - m)))) + m)


def summarize(W, n_round, n_pool, picks=None, seed=0):
    """Point estimates plus chain-bootstrap errors; returns (dict, picks)."""
    stats = {'W_var': np.var, 'W_mean': np.mean,
             'ESS_frac': ess_frac, 'DF': free_energy}
    out, shared = {}, picks
    for name, fn in stats.items():
        out[name] = float(fn(W))
        samp, shared = chain_boot(fn, W, n_round, n_pool, picks=shared, seed=seed)
        out[name + '_err'] = float(samp.std(ddof=1))
        if name == 'W_var':
            out['W_var_ci'] = [float(v) for v in np.percentile(samp, [2.5, 97.5])]
    out['n_samples'] = int(W.size)
    out['n_chains'] = int(n_pool)
    out['n_round'] = int(n_round)
    out['ess_vs_N'] = [[int(n), ess_frac(W[:n])]
                       for n in (W.size // 8, W.size // 4, W.size // 2, W.size)
                       if n > 0]
    return out, shared


def paired_delta(stat, Wa, Wb, n_round, n_pool, seed=0):
    """CRN-paired difference stat(Wa) - stat(Wb) with a bootstrap error."""
    sa, picks = chain_boot(stat, Wa, n_round, n_pool, seed=seed)
    sb, _ = chain_boot(stat, Wb, n_round, n_pool, picks=picks)
    d = sa - sb
    return float(stat(Wa) - stat(Wb)), float(d.std(ddof=1))


def rho_summary(flow):
    layers = [l for l in flow.layers if hasattr(l, 'rho_per_shell')]
    if not layers:
        return None
    vals = np.asarray([l.rho_per_shell(sm, eo).detach().cpu().numpy()
                       for l in layers
                       for sm in range(l.smearing_steps)
                       for eo in range(2)])
    return {'shells': list(layers[0].shells),
            'rho_k_max': [float(v) for v in layers[0].rho_k_max],
            'rho_mean_per_shell': [float(v) for v in vals.mean(0)],
            'rho_absmax_per_shell': [float(v) for v in np.abs(vals).max(0)],
            'rho_abs_mean': float(np.abs(vals).mean()),
            'n_smearing_layers': len(layers)}
