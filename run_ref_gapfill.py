#!/usr/bin/env python3
r"""Serial driver for the reference jobs the main queues did not deliver.

Three of them are gap-fills after transient failures (a CUDA OOM caused by
contention with the other jobs on the shared GPU, and a phase-3 queue exit),
and one is a new diagnostic.

The diagnostic is the point of this file.  The published L=32 Wolff reference
disagrees with the new chain-aware local+OR reference by 5.5 sigma in the
energy, which is far outside either error bar, so one of the two is biased
rather than merely noisy.  Running Wolff at L=32 twice -- once with the
published 500-flip thermalization and once with 8000 flips, everything else
held fixed -- isolates thermalization as the cause or rules it out.  The pair
of runs is what makes the comparison a controlled one; neither is informative
alone.
"""

import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = r"E:\xy_snf_refs_20260812"
LOG_DIR = os.path.join(OUT_DIR, "logs")
PY = sys.executable

# (kernel, L, beta, chains, gap, n_meas, tag, n_therm)
JOBS = [
    # replication of the published L=32 protocol, chain-aware; measures how far
    # the published error bar is understated and whether the chains drift
    ("wolff", 32, 1.12, 384, 2, 300, "oldprotocol", 500),
    # same kernel and gap, 16x the thermalization: the controlled comparison
    ("wolff", 32, 1.12, 2048, 50, 200, "longtherm", 8000),
    # phase-3 gap-fill
    ("localor", 128, 1.40, 512, 20, 16, "oldprotocol", None),
]


def main():
    os.makedirs(LOG_DIR, exist_ok=True)
    for i, (kernel, L, beta, chains, gap, n_meas, tag, n_therm) in enumerate(JOBS, 1):
        stem = f"ref_{kernel}_L{L}_b{beta:.2f}" + (f"_{tag}" if tag else "")
        done = os.path.join(OUT_DIR, stem + ".json")
        if os.path.isfile(done):
            print(f"[skip] {stem}", flush=True)
            continue
        cmd = [PY, "-u", os.path.join(HERE, "ref_chain_aware.py"),
               "--kernel", kernel, "--L", str(L), "--beta", str(beta),
               "--chains", str(chains), "--gap", str(gap),
               "--n_meas", str(n_meas), "--out_dir", OUT_DIR,
               "--min_free_mib", "6000", "--seed", "20260812"]
        if tag:
            cmd += ["--tag", tag]
        if n_therm is not None:
            cmd += ["--n_therm", str(n_therm)]
        log = os.path.join(LOG_DIR, stem + ".log")
        print(f"[run ] [{i}/{len(JOBS)}] {stem}", flush=True)
        t0 = time.time()
        with open(log, "w", encoding="utf-8") as f:
            rc = subprocess.call(cmd, cwd=HERE, stdout=f, stderr=subprocess.STDOUT)
        dt = (time.time() - t0) / 60
        if rc != 0:
            print(f"[FAIL] {stem} rc={rc} after {dt:.1f} min -> {log}", flush=True)
            continue
        import json
        with open(done, encoding="utf-8") as f:
            d = json.load(f)
        c, ej, ei = d["central"], d["err_chain_jackknife"], d["err_iid_delta"]
        print(f"[ok  ] {stem}  {dt:.1f} min  E/V={c['energy']:.6f}({ej['energy']:.1e})"
              f"  |m|={c['mag']:.5f}({ej['mag']:.1e})"
              f"  Ups={c['upsilon']:.5f}({ej['upsilon']:.1e})"
              f"  jack/iid(E)={ej['energy'] / ei['energy']:.2f}", flush=True)
    print("GAPFILL_QUEUE_DONE", flush=True)


if __name__ == "__main__":
    main()
