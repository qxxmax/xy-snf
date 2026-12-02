#!/usr/bin/env python3
r"""Parallel worker pool for the remaining chain-aware reference jobs.

The earlier serial queues were killed with most of the grid still outstanding,
and a single serial queue leaves the GPU idle whenever a job is in its
launch-latency-bound phase.  Several workers therefore share one job list.

Work is claimed rather than pre-partitioned: a worker takes the next unclaimed
job by creating its claim file with O_EXCL, so the assignment adapts to the
very uneven job durations (2 minutes at L=16, over two hours at L=128) without
any worker sitting idle at the end.

Admission control is per job rather than a single global threshold, because the
memory a job needs is set by chains*L^2 and spans two orders of magnitude
across the list.  A worker waits until the GPU has room for its own job, so a
large job never starts into a GPU that several small ones have already filled.
No running process is ever signalled or throttled.
"""

import argparse
import json
import math
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = r"E:\xy_snf_refs_20260812"
LOG_DIR = os.path.join(OUT_DIR, "logs")
CLAIM_DIR = os.path.join(OUT_DIR, "_claims")
PY = sys.executable

# (kernel, L, beta, chains, gap, n_meas), most load-bearing first.
JOBS = [
    # -- the independent second family at the analysis coupling.  Every
    #    beta=1.12 conclusion in the paper rests on these agreeing with the
    #    local+OR runs that are already done.
    ("wolff", 32, 1.12, 4096, 50, 200),
    ("wolff", 48, 1.12, 2048, 60, 200),
    ("wolff", 64, 1.12, 1024, 80, 200),
    ("wolff", 96, 1.12, 512, 90, 200),
    ("wolff", 128, 1.12, 512, 100, 160),
    # -- the L=128 cells the audit flagged, both kernels
    ("localor", 128, 1.25, 1024, 120, 160),
    ("wolff", 128, 1.25, 512, 100, 160),
    ("localor", 128, 1.40, 1024, 100, 160),
    ("wolff", 128, 1.40, 512, 80, 160),
    # -- remaining screening-grid cells
    ("wolff", 64, 1.25, 1024, 80, 200),
    ("localor", 64, 1.25, 1024, 50, 200),
    ("wolff", 64, 1.00, 1024, 80, 200),
    ("localor", 64, 1.00, 1024, 50, 200),
    ("wolff", 32, 1.25, 4096, 50, 200),
    ("localor", 32, 1.25, 2048, 40, 200),
    ("wolff", 32, 1.00, 4096, 50, 200),
    ("localor", 32, 1.00, 2048, 40, 200),
    ("wolff", 16, 1.00, 8192, 50, 200),
    ("localor", 16, 1.00, 2048, 30, 200),
    ("wolff", 16, 0.80, 8192, 50, 200),
    ("localor", 16, 0.80, 2048, 30, 200),
]


def stem(kernel, L, beta):
    return f"ref_{kernel}_L{L}_b{beta:.2f}"


def vram_need_mib(kernel, L, chains):
    """Rough upper bound on the job's device footprint.

    The kernels hold on the order of a dozen lattice-shaped buffers at once
    (Wolff carries several boolean masks during cluster growth), on top of a
    CUDA context of about 1.2 GiB.
    """
    buffers = 14 if kernel == "wolff" else 10
    lattice = chains * L * L * 4 * buffers / (1024 ** 2)
    return int(1300 + 2.0 * lattice)


def free_vram_mib():
    try:
        o = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
            stderr=subprocess.DEVNULL)
        return int(o.decode().strip().splitlines()[0])
    except Exception:
        return None


def free_ram_mib():
    try:
        o = subprocess.check_output(
            ["powershell", "-NoProfile", "-Command",
             "(Get-CimInstance Win32_OperatingSystem).FreePhysicalMemory"],
            stderr=subprocess.DEVNULL)
        return int(int(o.decode().strip()) / 1024)
    except Exception:
        return None


def wait_room(need_mib, ram_floor_mib, tag, poll=45):
    while True:
        v = free_vram_mib()
        r = free_ram_mib()
        if (v is None or v >= need_mib) and (r is None or r >= ram_floor_mib):
            return v, r
        print(f"  [{tag}] waiting: free vram={v} (need {need_mib}), "
              f"free ram={r} (need {ram_floor_mib})", flush=True)
        time.sleep(poll)


def claim(name):
    """Atomically take ownership of a job; False if another worker has it."""
    path = os.path.join(CLAIM_DIR, name)
    try:
        fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        return False
    with os.fdopen(fd, "w") as f:
        f.write(f"{os.getpid()} {time.time()}\n")
    return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--worker", type=str, required=True)
    ap.add_argument("--ram_floor_mib", type=int, default=6000)
    ap.add_argument("--seed", type=int, default=20260812)
    args = ap.parse_args()

    os.makedirs(LOG_DIR, exist_ok=True)
    os.makedirs(CLAIM_DIR, exist_ok=True)
    tag = args.worker
    t_start = time.time()
    n_ok = 0

    for kernel, L, beta, chains, gap, n_meas in JOBS:
        s = stem(kernel, L, beta)
        if os.path.isfile(os.path.join(OUT_DIR, s + ".json")):
            continue
        if not claim(s):
            continue

        need = vram_need_mib(kernel, L, chains)
        v, r = wait_room(need, args.ram_floor_mib, tag)
        print(f"[{tag}] start {s}  chains={chains} gap={gap} n_meas={n_meas}  "
              f"(need {need} MiB, free {v} MiB)", flush=True)

        cmd = [PY, "-u", os.path.join(HERE, "ref_chain_aware.py"),
               "--kernel", kernel, "--L", str(L), "--beta", str(beta),
               "--chains", str(chains), "--gap", str(gap),
               "--n_meas", str(n_meas), "--out_dir", OUT_DIR,
               "--min_free_mib", str(min(need, 4000)), "--seed", str(args.seed)]
        log = os.path.join(LOG_DIR, s + ".log")
        t0 = time.time()
        with open(log, "w", encoding="utf-8") as f:
            rc = subprocess.call(cmd, cwd=HERE, stdout=f, stderr=subprocess.STDOUT)
        dt = (time.time() - t0) / 60

        if rc != 0:
            print(f"[{tag}] FAIL {s} rc={rc} after {dt:.1f} min -> {log}", flush=True)
            # release the claim so a later pass can retry the job
            try:
                os.remove(os.path.join(CLAIM_DIR, s))
            except OSError:
                pass
            continue

        with open(os.path.join(OUT_DIR, s + ".json"), encoding="utf-8") as f:
            d = json.load(f)
        c, ej, ei = d["central"], d["err_chain_jackknife"], d["err_iid_delta"]
        n_ok += 1
        print(f"[{tag}] ok   {s}  {dt:.1f} min  E/V={c['energy']:.6f}({ej['energy']:.1e})"
              f"  |m|={c['mag']:.5f}({ej['mag']:.1e})"
              f"  chi={c['chi']:.3f}({ej['chi']:.2f})"
              f"  Ups={c['upsilon']:.5f}({ej['upsilon']:.1e})"
              f"  jack/iid(E)={ej['energy'] / ei['energy']:.2f}", flush=True)

    print(f"[{tag}] WORKER_DONE  {n_ok} jobs in "
          f"{(time.time() - t_start) / 60:.0f} min", flush=True)


if __name__ == "__main__":
    main()
