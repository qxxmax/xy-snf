#!/usr/bin/env python3
"""Equivalence and cost benchmark for the optimized XY Monte-Carlo kernels.

The claim being tested is that ``snf_xy.kernels_fast`` reproduces the existing
kernels bit for bit while using less memory and less time.  Bitwise equality is
checked rather than ``allclose`` because anything weaker would leave open the
possibility that the sampler has quietly changed, which is exactly the risk
that matters when the kernels are used to generate reference ensembles.

Sizes are kept small: this runs on a GPU that is simultaneously executing the
reference-generation jobs, and it must not crowd them.
"""

import argparse
import math
import time

import torch

from snf_xy import kernels_fast as fk
from snf_xy.mc_local import local_sweep, metropolis_sweep, overrelax_sweep
from snf_xy.montecarlo import checkerboard_masks, local_field_parts
from snf_xy.wolff import wolff_sweep


def reset(seed, device):
    torch.manual_seed(seed)
    if device.startswith("cuda"):
        torch.cuda.manual_seed_all(seed)
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()


def peak_mib():
    return torch.cuda.max_memory_allocated() / (1024 ** 2)


def timed(fn, device, n_warm=2):
    for _ in range(n_warm):
        fn()
    if device.startswith("cuda"):
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    out = fn()
    if device.startswith("cuda"):
        torch.cuda.synchronize()
    return out, time.perf_counter() - t0


def bitwise(a, b):
    if a.dtype != b.dtype or a.shape != b.shape:
        return False, float("nan")
    d = (a - b).abs().max().item()
    return bool(torch.equal(a, b)), d


def run_wolff(L, B, beta, n_sweep, seed, device, dtype):
    theta0 = (torch.rand(B, L, L, device=device, dtype=dtype) * 2 * math.pi)

    def old():
        th = theta0.clone()
        for _ in range(n_sweep):
            th = wolff_sweep(th, beta, 1.0)
        return th

    def new():
        th = theta0.clone()
        for _ in range(n_sweep):
            th = fk.wolff_sweep_fast(th, beta, 1.0)
        return th

    def new_lm():
        th = theta0.clone()
        for _ in range(n_sweep):
            th = fk.wolff_sweep_fast(th, beta, 1.0, low_mem=True)
        return th

    res = {}
    for name, fn in (("original", old), ("fast", new), ("fast low_mem", new_lm)):
        reset(seed, device)
        out, dt = timed(fn, device)
        res[name] = (out, dt, peak_mib() if device.startswith("cuda") else 0.0)
    return res


def run_local(L, B, beta, n_sweep, seed, device, dtype):
    theta0 = (torch.rand(B, L, L, device=device, dtype=dtype) * 2 * math.pi)
    delta = min(math.pi, 2.0 / max(beta, 0.2))
    fmasks = checkerboard_masks(L, L, device, dtype)
    bmasks = fk.checkerboard_masks_bool(L, L, device)

    def old():
        th = theta0.clone()
        for _ in range(n_sweep):
            th = local_sweep(th, beta, 1.0, delta, fmasks, n_or=2)
        return th

    def new():
        th = theta0.clone()
        for _ in range(n_sweep):
            th = fk.local_sweep_fast(th, beta, 1.0, delta, bmasks, n_or=2)
        return th

    res = {}
    for name, fn in (("original", old), ("fast", new)):
        reset(seed, device)
        out, dt = timed(fn, device)
        res[name] = (out, dt, peak_mib() if device.startswith("cuda") else 0.0)
    return res


def run_field(L, B, seed, device, dtype):
    cfg = (torch.rand(B, L, L, device=device, dtype=dtype) * 2 * math.pi)
    res = {}
    for name, fn in (("original", lambda: local_field_parts(cfg, D=2)),
                     ("fast", lambda: fk.local_field_parts_fast(cfg.clone(), D=2))):
        reset(seed, device)
        out, dt = timed(fn, device)
        res[name] = (out, dt, peak_mib() if device.startswith("cuda") else 0.0)
    return res


def report(title, res, ref="original"):
    print()
    print(f"--- {title}")
    base_t = res[ref][1]
    base_m = res[ref][2]
    print(f"    {'variant':<16} {'time_s':>9} {'speedup':>8} "
          f"{'peak_MiB':>10} {'mem_saved':>10} {'bitwise':>9} {'max|diff|':>11}")
    for name, (out, dt, mem) in res.items():
        if isinstance(out, tuple):
            eq = all(bitwise(o, r)[0] for o, r in zip(out, res[ref][0]))
            md = max(bitwise(o, r)[1] for o, r in zip(out, res[ref][0]))
        else:
            eq, md = bitwise(out, res[ref][0])
        print(f"    {name:<16} {dt:>9.3f} {base_t / dt:>8.2f}x "
              f"{mem:>10.1f} {(1 - mem / base_m) * 100 if base_m else 0:>9.1f}% "
              f"{str(eq):>9} {md:>11.3e}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--beta", type=float, default=1.12)
    ap.add_argument("--seed", type=int, default=1234)
    args = ap.parse_args()

    device = args.device if torch.cuda.is_available() else "cpu"
    dtype = torch.float32
    torch.set_default_dtype(dtype)
    print(f"device={device}  beta={args.beta}  dtype={dtype}")
    if device.startswith("cuda"):
        print(f"gpu={torch.cuda.get_device_name(0)}")

    for L, B in ((32, 256), (64, 128), (128, 64)):
        print()
        print("=" * 92)
        print(f"L={L}  batch={B}   ({B * L * L / 1e6:.2f} M sites)")
        print("=" * 92)
        report(f"local_field_parts  L={L} B={B}",
               run_field(L, B, args.seed, device, dtype))
        report(f"local Metropolis+OR sweep x5  L={L} B={B}",
               run_local(L, B, args.beta, 5, args.seed, device, dtype))
        report(f"Wolff sweep x5  L={L} B={B}",
               run_wolff(L, B, args.beta, 5, args.seed, device, dtype))


if __name__ == "__main__":
    main()
