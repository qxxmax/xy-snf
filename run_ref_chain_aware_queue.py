#!/usr/bin/env python3
r"""Serial, resumable, VRAM-gated queue for the chain-aware reference runs.

Phase 1 regenerates every volume used in the eta / BKT analysis at beta=1.12
with BOTH kernels, which turns the references into a genuine two-family
cross-check: single-cluster Wolff and annealed local Metropolis+overrelaxation
have completely different dynamics, so an observable on which they agree is not
a dynamics artefact.

Phase 2 covers the remaining (L, beta) cells of the physics tables, including
the L=128 beta=1.25 susceptibility that the audit flagged.

The measurement gap is chosen per volume as roughly five times the measured
local-update tau_int of |m| (8.75 sweeps at L=64, 23.8 at L=128), which is the
quantity the published references decorrelated for far too briefly.  Wolff gaps
are quoted in cluster flips; one flip touches about 0.16-0.26 of the lattice at
these couplings, so 50-100 flips is 10-16 sweep-equivalents.

Chain counts are large because the batched Wolff kernel is launch-latency
bound: at fixed L the cost per flip is nearly independent of the batch size up
to several thousand chains, so statistics are almost free and the delete-one
chain jackknife gets thousands of independent groups.

Usage
    python run_ref_chain_aware_queue.py                 # phase 1 then phase 2
    python run_ref_chain_aware_queue.py --phase 1
    python run_ref_chain_aware_queue.py --dry_run
"""

import argparse
import json
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = r"E:\xy_snf_refs_20260812"
LOG_DIR = os.path.join(OUT_DIR, "logs")
PY = sys.executable

# (kernel, L, beta, chains, gap, n_meas)
PHASE1 = [
    # --- annealed local Metropolis+OR: cheap, run first so results land early
    ("localor", 16, 1.12, 2048, 30, 200),
    ("localor", 32, 1.12, 2048, 40, 200),
    ("localor", 48, 1.12, 2048, 45, 200),
    ("localor", 64, 1.12, 1024, 50, 200),
    ("localor", 96, 1.12, 1024, 80, 200),
    ("localor", 128, 1.12, 1024, 120, 160),
    # --- single-cluster Wolff: the independent second family
    ("wolff", 16, 1.12, 8192, 50, 200),
    ("wolff", 32, 1.12, 4096, 50, 200),
    ("wolff", 48, 1.12, 2048, 60, 200),
    ("wolff", 64, 1.12, 1024, 80, 200),
    ("wolff", 96, 1.12, 512, 90, 200),
    ("wolff", 128, 1.12, 512, 100, 160),
]

PHASE2 = [
    # the L=128 susceptibility cells the audit flagged, both kernels
    ("localor", 128, 1.25, 1024, 120, 160),
    ("wolff", 128, 1.25, 512, 100, 160),
    ("localor", 128, 1.40, 1024, 100, 160),
    ("wolff", 128, 1.40, 512, 80, 160),
    # remaining physics-table cells
    ("wolff", 16, 0.80, 8192, 50, 200),
    ("localor", 16, 0.80, 2048, 30, 200),
    ("wolff", 16, 1.00, 8192, 50, 200),
    ("localor", 16, 1.00, 2048, 30, 200),
    ("wolff", 32, 1.00, 4096, 50, 200),
    ("localor", 32, 1.00, 2048, 40, 200),
    ("wolff", 32, 1.25, 4096, 50, 200),
    ("localor", 32, 1.25, 2048, 40, 200),
    ("wolff", 64, 1.00, 1024, 80, 200),
    ("localor", 64, 1.00, 1024, 50, 200),
    ("wolff", 64, 1.25, 1024, 80, 200),
    ("localor", 64, 1.25, 1024, 50, 200),
]


# Replicas of the published protocols, chain-aware.  These deliberately reuse
# the ORIGINAL chain counts and measurement gaps (2 Wolff flips at L=16/32,
# 20 sweeps x 16 measurements at L=64/128) so that the ratio
# err_chain_jackknife / err_iid_delta measures directly, and without any
# modelling, how far the published error bars are understated.  They are cheap
# precisely because the original protocols were short.
PHASE3 = [
    ("wolff", 16, 1.12, 512, 2, 400, "oldprotocol"),
    ("wolff", 32, 1.12, 384, 2, 300, "oldprotocol"),
    ("localor", 64, 1.12, 512, 20, 16, "oldprotocol"),
    ("localor", 128, 1.12, 512, 20, 16, "oldprotocol"),
    ("localor", 128, 1.25, 512, 20, 16, "oldprotocol"),
    ("localor", 128, 1.40, 512, 20, 16, "oldprotocol"),
]


def stem(kernel, L, beta, tag=""):
    return f"ref_{kernel}_L{L}_b{beta:.2f}" + (f"_{tag}" if tag else "")


def run_one(job, min_free_mib, seed):
    kernel, L, beta, chains, gap, n_meas = job[:6]
    tag = job[6] if len(job) > 6 else ""
    s = stem(kernel, L, beta, tag)
    done = os.path.join(OUT_DIR, s + ".json")
    if os.path.isfile(done):
        print(f"[skip] {s} already present", flush=True)
        return "skipped"
    cmd = [PY, "-u", os.path.join(HERE, "ref_chain_aware.py"),
           "--kernel", kernel, "--L", str(L), "--beta", str(beta),
           "--chains", str(chains), "--gap", str(gap), "--n_meas", str(n_meas),
           "--out_dir", OUT_DIR, "--min_free_mib", str(min_free_mib),
           "--seed", str(seed)] + (["--tag", tag] if tag else [])
    log = os.path.join(LOG_DIR, s + ".log")
    print(f"[run ] {s}  chains={chains} gap={gap} n_meas={n_meas}", flush=True)
    t0 = time.time()
    with open(log, "w", encoding="utf-8") as f:
        rc = subprocess.call(cmd, cwd=HERE, stdout=f, stderr=subprocess.STDOUT)
    dt = time.time() - t0
    if rc != 0:
        print(f"[FAIL] {s}  rc={rc}  after {dt / 60:.1f} min -> {log}", flush=True)
        return "failed"
    with open(done, encoding="utf-8") as f:
        d = json.load(f)
    c, ej, ei = d["central"], d["err_chain_jackknife"], d["err_iid_delta"]
    print(f"[ok  ] {s}  {dt / 60:.1f} min   "
          f"E/V={c['energy']:.6f}({ej['energy']:.1e})  "
          f"|m|={c['mag']:.5f}({ej['mag']:.1e})  "
          f"chi={c['chi']:.3f}({ej['chi']:.2f})  "
          f"Ups={c['upsilon']:.5f}({ej['upsilon']:.1e})  "
          f"jack/iid(E)={ej['energy'] / ei['energy']:.2f}", flush=True)
    return "ok"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", type=int, default=0, choices=[0, 1, 2, 3],
                    help="0 = phases 1 and 2")
    ap.add_argument("--min_free_mib", type=int, default=6000)
    ap.add_argument("--seed", type=int, default=20260812)
    ap.add_argument("--dry_run", action="store_true")
    args = ap.parse_args()

    os.makedirs(OUT_DIR, exist_ok=True)
    os.makedirs(LOG_DIR, exist_ok=True)

    jobs = (PHASE1 if args.phase == 1 else
            PHASE2 if args.phase == 2 else
            PHASE3 if args.phase == 3 else PHASE1 + PHASE2)
    print(f"=== chain-aware reference queue: {len(jobs)} jobs -> {OUT_DIR} ===",
          flush=True)
    if args.dry_run:
        for j in jobs:
            print("   ", j, "->", stem(j[0], j[1], j[2],
                                       j[6] if len(j) > 6 else ""))
        return

    t0 = time.time()
    tally = {}
    for i, job in enumerate(jobs, 1):
        print(f"\n--- [{i}/{len(jobs)}] elapsed {(time.time() - t0) / 60:.0f} min ---",
              flush=True)
        r = run_one(job, args.min_free_mib, args.seed)
        tally[r] = tally.get(r, 0) + 1
    print(f"\n=== queue finished in {(time.time() - t0) / 60:.0f} min: {tally} ===",
          flush=True)


if __name__ == "__main__":
    main()
