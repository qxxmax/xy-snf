"""Fill thermalized Wolff references at L=48 then L=64.

Does not overwrite the failed L=64/128 productions (uses tag=longtherm).
Does not touch the manuscript. Waits for free VRAM so existing GPU jobs
are not killed or crowded out.
"""
from __future__ import annotations

import os
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
PY = sys.executable
OUT = Path(r"D:\thermohmcsnf2d\xy_snf\refs_wolff_20260816")
TMP = Path(r"D:\tmp\wolff_fill")
LOG = OUT / "logs"
MIN_FREE = 20000

JOBS = [
    {
        "L": 48,
        "chains": 512,
        "n_meas": 200,
        "gap": 60,
        "n_therm": 8000,
        "tag": "longtherm",
    },
    {
        "L": 64,
        "chains": 512,
        "n_meas": 200,
        "gap": 80,
        "n_therm": 16000,
        "tag": "longtherm",
    },
]


def free_vram_mib() -> int | None:
    try:
        o = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
            stderr=subprocess.DEVNULL,
        )
        return int(o.decode().strip().splitlines()[0])
    except Exception:
        return None


def wait_free(min_free: int) -> int:
    while True:
        f = free_vram_mib()
        print(f"[vram] free={f} MiB  need>={min_free}", flush=True)
        if f is not None and f >= min_free:
            return f
        time.sleep(60)


def _d_drive_env() -> dict[str, str]:
    """Keep caches/temp off C: (C: has only ~2 GB free)."""
    TMP.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ)
    env["TEMP"] = str(TMP)
    env["TMP"] = str(TMP)
    env["TMPDIR"] = str(TMP)
    env["CUDA_CACHE_PATH"] = str(TMP / "cuda")
    env["TORCH_HOME"] = str(TMP / "torch")
    env["XDG_CACHE_HOME"] = str(TMP / "cache")
    return env


def main() -> None:
    LOG.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)
    env = _d_drive_env()
    print(f"[out] {OUT}", flush=True)
    print(f"[tmp] {TMP}", flush=True)
    for job in JOBS:
        stem = f"ref_wolff_L{job['L']}_b1.12_{job['tag']}"
        jsn = OUT / f"{stem}.json"
        if jsn.exists():
            print(f"[skip] {jsn} already exists", flush=True)
            continue
        wait_free(MIN_FREE)
        cmd = [
            PY, "-u", str(HERE / "ref_chain_aware.py"),
            "--kernel", "wolff",
            "--L", str(job["L"]),
            "--beta", "1.12",
            "--chains", str(job["chains"]),
            "--n_meas", str(job["n_meas"]),
            "--gap", str(job["gap"]),
            "--n_therm", str(job["n_therm"]),
            "--tag", job["tag"],
            "--out_dir", str(OUT),
            "--min_free_mib", str(MIN_FREE),
        ]
        log = LOG / f"{stem}.log"
        print(f"[start] {' '.join(cmd)}", flush=True)
        print(f"[log] {log}", flush=True)
        with log.open("w", encoding="utf-8") as fh:
            p = subprocess.run(
                cmd, cwd=str(HERE), env=env, stdout=fh, stderr=subprocess.STDOUT
            )
        print(f"[done] L={job['L']} exit={p.returncode}", flush=True)
        if p.returncode != 0:
            print("[stop] not continuing after a failed job", flush=True)
            sys.exit(p.returncode)
    print("[all] L=48 and L=64 longtherm finished", flush=True)


if __name__ == "__main__":
    main()
