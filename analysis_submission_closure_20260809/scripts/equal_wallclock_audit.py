import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(r"D:\thermohmcsnf2d\xy_snf")
OUT = ROOT / "analysis_submission_closure_20260809"
sys.path.insert(0, str(ROOT))

from snf_xy import flow as fw
from snf_xy import physics as P
from snf_xy.loading import load_trained_flow
from snf_xy.mc_local import init_update_local, local_sweep, local_thermalize
from snf_xy.montecarlo import checkerboard_masks
from snf_xy.physics import XYAction


def weights(W):
    lw = -np.asarray(W, dtype=np.float64)
    lw -= np.max(lw)
    w = np.exp(lw)
    return w / np.sum(w)


def estimate(W, mag, mag2, hel):
    q = weights(W)
    m = float(q @ mag)
    m2 = float(q @ mag2)
    return {
        "N": int(len(W)),
        "ESS": float(1.0 / np.sum(q * q)),
        "ESS_frac": float(1.0 / (len(q) * np.sum(q * q))),
        "mag": m,
        "chi": float(BETA_TAR * VOLUME * (m2 - m * m)),
        "helicity": float(q @ hel),
    }


def jackknife(W, mag, mag2, hel, batch):
    nblock = len(W) // batch
    n = nblock * batch
    arrays = [np.asarray(x[:n]) for x in (W, mag, mag2, hel)]
    full = estimate(*arrays)
    vals = {k: [] for k in ("mag", "chi", "helicity")}
    for b in range(nblock):
        keep = np.ones(n, dtype=bool)
        keep[b * batch:(b + 1) * batch] = False
        cur = estimate(*(x[keep] for x in arrays))
        for k in vals:
            vals[k].append(cur[k])
    for k, x in vals.items():
        x = np.asarray(x)
        full[k + "_se"] = float(np.sqrt((nblock - 1) / nblock * np.sum((x - x.mean()) ** 2)))
    full["n_jackknife_blocks"] = nblock
    return full


@torch.no_grad()
def one_batch(flow, pool, action, beta0, refresh, batch):
    pool = refresh(pool, beta0)
    idx = torch.randint(0, len(pool), (batch,), device=pool.device)
    x = pool[idx]
    y, W, *_ = flow(x, action(x, beta0))
    mag = P.magnetization(y)
    return pool, {
        "W": W.detach().cpu().numpy().astype(np.float64),
        "mag": mag.detach().cpu().numpy().astype(np.float64),
        "mag2": (mag * mag).detach().cpu().numpy().astype(np.float64),
        "hel": P.helicity_modulus(y, BETA_TAR).detach().cpu().numpy().astype(np.float64),
    }


@torch.no_grad()
def run_fixed_batches(flow, pool, action, beta0, refresh, batch, nbatch, cap_bytes):
    chunks = {k: [] for k in ("W", "mag", "mag2", "hel")}
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(nbatch):
        pool, d = one_batch(flow, pool, action, beta0, refresh, batch)
        for k in chunks:
            chunks[k].append(d[k])
        if torch.cuda.max_memory_allocated() > cap_bytes:
            raise MemoryError("self GPU allocation exceeded the configured 20 GiB cap")
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - t0
    return pool, {k: np.concatenate(v) for k, v in chunks.items()}, elapsed


@torch.no_grad()
def run_ne_to_targets(flow, pool, action, beta0, refresh, batch, target_n, target_s, cap_bytes):
    chunks = {k: [] for k in ("W", "mag", "mag2", "hel")}
    batch_wall = []
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    elapsed = 0.0
    n = 0
    while n < target_n or elapsed < target_s:
        pool, d = one_batch(flow, pool, action, beta0, refresh, batch)
        for k in chunks:
            chunks[k].append(d[k])
        n += batch
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - t0
        batch_wall.append(elapsed)
        if torch.cuda.max_memory_allocated() > cap_bytes:
            raise MemoryError("self GPU allocation exceeded the configured 20 GiB cap")
    return pool, {k: np.concatenate(v) for k, v in chunks.items()}, elapsed, batch_wall


def summarize(d, batch, sample_s, pool_s):
    ans = jackknife(d["W"], d["mag"], d["mag2"], d["hel"], batch)
    ans.update({
        "sample_seconds": float(sample_s),
        "pool_seconds": float(pool_s),
        "sampling_ESS_per_second": float(ans["ESS"] / sample_s),
        "end_to_end_ESS_per_second": float(ans["ESS"] / (sample_s + pool_s)),
    })
    for k in ("mag", "chi", "helicity"):
        ans[k + "_sample_time_variance"] = float(sample_s * ans[k + "_se"] ** 2)
        ans[k + "_end_to_end_time_variance"] = float((sample_s + pool_s) * ans[k + "_se"] ** 2)
    return ans


def training_provenance(L):
    path = ROOT / (f"matrix_o2_L{L}_ckpt.json" if L in (32, 64) else f"matrix_o2_L{L}.json")
    data = json.loads(path.read_text(encoding="utf-8"))
    seconds = float(data["cells"]["bt1.120_g0.100"]["O2"]["train_time_s"])
    return {"seconds": seconds, "source": str(path)}


def run_L(L, batch, nbatch, args):
    global VOLUME
    VOLUME = L * L
    device = torch.device(args.device)
    dtype = torch.float32
    beta0 = BETA_TAR - args.gap
    action = XYAction(2)
    masks = checkerboard_masks(L, L, device, dtype)
    delta = min(math.pi, 2.0 / max(beta0, 0.2))
    refresh = lambda x, b: local_sweep(x, b, 1.0, delta, masks, n_or=1)

    torch.manual_seed(args.seed + L)
    torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    pool0 = local_thermalize(
        max(args.pool, batch), L, beta0, 1.0, device, dtype,
        n_therm=max(800, 30 * L), n_or=2,
    )
    torch.cuda.synchronize()
    pool_s = time.perf_counter() - t0

    snf, meta = load_trained_flow(
        L, BETA_TAR, args.gap, device=device, dtype=dtype, root=str(ROOT), n_or=2,
    )
    betas = torch.linspace(beta0 + args.gap / 64, BETA_TAR, 64, device=device, dtype=dtype)
    ne = fw.make_NED(betas, action, init_update_local(L, L, device, dtype, n_or=2), device)

    warm = pool0[:batch].clone()
    one_batch(snf, warm, action, beta0, refresh, batch)
    one_batch(ne, warm, action, beta0, refresh, batch)
    torch.cuda.synchronize()

    cap = int(args.memory_cap_gib * (1024 ** 3))
    _, snf_data, snf_s = run_fixed_batches(
        snf, pool0.clone(), action, beta0, refresh, batch, nbatch, cap,
    )
    _, ne_data, ne_s, ne_batch_wall = run_ne_to_targets(
        ne, pool0.clone(), action, beta0, refresh, batch,
        len(snf_data["W"]), snf_s, cap,
    )
    ne_fixed = {k: v[:len(snf_data["W"])] for k, v in ne_data.items()}
    ne_fixed_s = ne_batch_wall[nbatch - 1]
    cost_ratio = snf_s / ne_fixed_s
    equal_steps = int(np.clip(round((64 * cost_ratio) / 8) * 8, 64, args.max_equal_steps))
    equal_betas = torch.linspace(
        beta0 + args.gap / equal_steps, BETA_TAR, equal_steps,
        device=device, dtype=dtype,
    )
    ne_equal_steps = fw.make_NED(
        equal_betas, action, init_update_local(L, L, device, dtype, n_or=2), device,
    )
    one_batch(ne_equal_steps, warm, action, beta0, refresh, batch)
    torch.cuda.synchronize()
    _, ne_steps_data, ne_steps_s = run_fixed_batches(
        ne_equal_steps, pool0.clone(), action, beta0, refresh, batch, nbatch, cap,
    )

    snf_summary = summarize(snf_data, batch, snf_s, pool_s)
    ne_fixed_summary = summarize(ne_fixed, batch, ne_fixed_s, pool_s)
    ne_wall_summary = summarize(ne_data, batch, ne_s, pool_s)
    ne_steps_summary = summarize(ne_steps_data, batch, ne_steps_s, pool_s)
    training = training_provenance(L)
    ne_best_rate = max(
        ne_wall_summary["sampling_ESS_per_second"],
        ne_steps_summary["sampling_ESS_per_second"],
    )
    snf_rate = snf_summary["sampling_ESS_per_second"]
    if snf_rate > ne_best_rate:
        break_even_ess = training["seconds"] / (1.0 / ne_best_rate - 1.0 / snf_rate)
        break_even_raw_snf = break_even_ess / snf_summary["ESS_frac"]
    else:
        break_even_ess = None
        break_even_raw_snf = None
    result = {
        "L": L,
        "beta0": beta0,
        "beta_target": BETA_TAR,
        "batch": batch,
        "snf_batches": nbatch,
        "checkpoint": meta["path"],
        "warmup_excluded_from_timing": True,
        "initial_pool_cost_reported_separately_and_in_end_to_end_metric": True,
        "peak_self_gpu_bytes": int(torch.cuda.max_memory_allocated()),
        "training": training,
        "break_even_against_best_NE": {
            "effective_samples": break_even_ess,
            "raw_SNF_trajectories": break_even_raw_snf,
            "definition": "training cost divided by the sampling-time advantage per effective sample",
        },
        "SNF_fixed_N": snf_summary,
        "NE_fixed_N": ne_fixed_summary,
        "NE_equal_wallclock_more_trajectories": ne_wall_summary,
        "NE_equal_cost_more_steps": {
            "n_step": equal_steps,
            "wallclock_ratio_to_SNF": float(ne_steps_s / snf_s),
            **ne_steps_summary,
        },
    }
    np.savez_compressed(
        OUT / f"equal_wallclock_L{L}.npz",
        **{f"SNF_{k}": v for k, v in snf_data.items()},
        **{f"NE_{k}": v for k, v in ne_data.items()},
        **{f"NE_equal_steps_{k}": v for k, v in ne_steps_data.items()},
    )
    return result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--Ls", default="32,64,128")
    ap.add_argument("--batches", default="256,128,32")
    ap.add_argument("--n-batches", type=int, default=16)
    ap.add_argument("--gap", type=float, default=0.10)
    ap.add_argument("--pool", type=int, default=256)
    ap.add_argument("--memory-cap-gib", type=float, default=20.0)
    ap.add_argument("--max-equal-steps", type=int, default=512)
    ap.add_argument("--seed", type=int, default=20260809)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    if not torch.cuda.is_available() or not args.device.startswith("cuda"):
        raise RuntimeError("This timing audit requires an idle CUDA device")
    Ls = [int(x) for x in args.Ls.split(",")]
    batches = [int(x) for x in args.batches.split(",")]
    if len(Ls) != len(batches):
        raise ValueError("--Ls and --batches must have the same length")
    results = [run_L(L, b, args.n_batches, args) for L, b in zip(Ls, batches)]
    out = OUT / "equal_wallclock_audit.json"
    out.write_text(json.dumps({"cells": results}, indent=2), encoding="utf-8")
    print(json.dumps({"output": str(out), "cells": results}, indent=2))


BETA_TAR = 1.12
VOLUME = 0

if __name__ == "__main__":
    main()
