#!/usr/bin/env python3
"""Extract small, read-only fixtures for labtools/test_regression.py.

Reads only the `W` member out of the large stored config archives (numpy's
NpzFile is lazy, so the theta arrays are never decompressed) and the small
reference NPZ on E:.  Writes exclusively into labtools/fixtures/.
"""
from __future__ import annotations

import glob
import json
import os

import numpy as np

ROOT = r"D:\thermohmcsnf2d\xy_snf"
OUT = os.path.join(ROOT, "labtools", "fixtures")
REF = r"E:\xy_snf_refs_20260812"


def main():
    os.makedirs(OUT, exist_ok=True)

    # -- L=128 SNF importance weights, configs_eta_v2 stream (the "v2" stream in
    #    reanalysis_varw_khat_20260813.py; N = 100096)
    files = sorted(glob.glob(os.path.join(ROOT, "configs_eta_v2",
                                          "L128_snf_b1.12_c*.npz")))
    Ws = []
    for p in files:
        with np.load(p) as d:
            Ws.append(np.asarray(d["W"], dtype=np.float64))
        print("  W from", os.path.basename(p), Ws[-1].shape, flush=True)
    W = np.concatenate(Ws)
    np.savez_compressed(os.path.join(OUT, "L128_snf_b1.12_v2_W.npz"),
                        W=W, n_files=len(files))
    print("W total", W.shape, "-> L128_snf_b1.12_v2_W.npz")

    # -- chain-aware references: keep the small per-(meas, chain) atoms only.
    #    localor L=128 is fully decorrelated at its 120-sweep gap (tau -> 1/2);
    #    wolff L=128 has a non-trivial stored tau_int and is the useful pin.
    stems = ("ref_localor_L128_b1.12", "ref_wolff_L128_b1.12")
    for stem in stems:
        src = os.path.join(REF, stem + ".npz")
        if not os.path.exists(src):
            continue
        with np.load(src) as z:
            keep = {k: np.asarray(z[k]) for k in
                    ("n_meas", "n_chains", "Ax", "Ay", "mx", "my")}
        np.savez_compressed(os.path.join(OUT, stem + "_atoms.npz"), **keep)
        print(stem, "atoms ->", {k: np.shape(v) for k, v in keep.items()})

    meta = {
        "L128_snf_b1.12_v2_W.npz": {
            "source_files": files,
            "N": int(W.size),
            "member": "W (the SNF work; logw = -W)",
        },
        **{s + "_atoms.npz": {
            "source": os.path.join(REF, s + ".npz"),
            "note": "subset of members of the chain-aware reference NPZ",
        } for s in stems},
    }
    with open(os.path.join(OUT, "FIXTURES.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    print("wrote", os.path.join(OUT, "FIXTURES.json"))


if __name__ == "__main__":
    main()
