#!/usr/bin/env python3
"""Stream stored (W, theta) production chunks and write per-sample sector
summaries.  Never modifies the raw chunks; RAM-bounded (< ~1.5 GB) via the
zip-member streaming reader.

Per input chunk `<name>.npz` (keys theta_f16, W, M, E, vortex, ...) writes
`<out_dir>/sector_<name>.npz` with per-sample:
  W, M, E, vortex_stored           copied through (float64)
  q_abs, q_net                     recomputed plaquette vorticity counts
  wx_med, wy_med, wx0, wy0         winding labels (median rows / row 0)
  wx_mean, wy_mean                 float row-averaged windings
  ndis_x, ndis_y, wmax_row         row-winding disagreement diagnostics
  min_margin, margin_counts        link distance to the wrapping boundary
  sumcos/sumsin x/y                spin-wave covariates
plus eps_grid, chunk meta, and validation scalars (vorticity match count,
max integer deviation of windings).

Resumable: complete outputs are skipped (presence of 'done' flag).

Usage (one job, priority-ordered file list):
  python scan_stored.py --list files.txt --out_dir out_scan --block 1024
  python scan_stored.py --files "D:/path/L128_*chunk*.npz" --out_dir out_scan
"""
import argparse
import glob
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from sector_common import EPS_GRID, iter_npz_member, npz_member_shape, sector_stats


def find_theta_key(path):
    with np.load(path, allow_pickle=False) as d:
        for k in ('theta_f16', 'theta', 'configs'):
            if k in d.files:
                return k, d.files
    raise KeyError(f'no theta member found in {path}')


def scan_one(path, out_path, block):
    t0 = time.time()
    theta_key, files = find_theta_key(path)
    shape, dtype = npz_member_shape(path, theta_key)
    N, L = int(shape[0]), int(shape[1])
    small = {}
    with np.load(path, allow_pickle=False) as d:
        for k in ('W', 'M', 'E', 'vortex', 'L', 'beta', 'beta0', 'seed'):
            if k in d.files:
                small[k] = np.asarray(d[k])
    W = small.get('W')
    if W is None or W.shape[0] != N:
        raise ValueError(f'{path}: W missing or mismatched')

    acc = None
    n_done = 0
    for start, blk in iter_npz_member(path, theta_key, block_rows=block):
        st = sector_stats(blk.astype(np.float32))
        if acc is None:
            acc = {k: [] for k in st}
        for k, v in st.items():
            acc[k].append(v)
        n_done += blk.shape[0]
    out = {k: np.concatenate(v, axis=0) for k, v in acc.items()}
    assert out['q_abs'].shape[0] == N, 'row count mismatch'

    # validation: recomputed vorticity vs stored density
    checks = {}
    if 'vortex' in small:
        stored_counts = np.rint(small['vortex'] * L * L).astype(np.int64)
        mism = int((stored_counts != out['q_abs']).sum())
        checks['vortex_count_mismatches'] = mism
        checks['vortex_count_maxabsdiff'] = int(
            np.abs(stored_counts - out['q_abs']).max(initial=0))
    checks['q_net_nonzero'] = int((out['q_net'] != 0).sum())
    checks['winding_int_dev_max'] = float(out['int_dev'].max(initial=0.0))
    out.pop('int_dev')

    tmp = out_path + '.tmp.npz'
    np.savez_compressed(
        tmp,
        W=W.astype(np.float64),
        M=small.get('M', np.zeros(0)),
        E=small.get('E', np.zeros(0)),
        vortex_stored=small.get('vortex', np.zeros(0)),
        eps_grid=EPS_GRID, L=L, N=N,
        beta=small.get('beta', np.zeros(0)),
        beta0=small.get('beta0', np.zeros(0)),
        seed=small.get('seed', np.zeros(0)),
        src=os.path.basename(path),
        checks=json.dumps(checks),
        done=np.array([1], dtype=np.int8),
        **out)
    os.replace(tmp, out_path)
    dt = time.time() - t0
    print(f'[scan] {os.path.basename(path)}: N={N} L={L} '
          f'{dt:.0f}s  checks={checks}', flush=True)
    return checks


def is_done(out_path):
    if not os.path.exists(out_path):
        return False
    try:
        with np.load(out_path, allow_pickle=False) as d:
            return 'done' in d.files
    except Exception:
        try:
            os.remove(out_path)
        except OSError:
            pass
        return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--files', default=None, help='glob for input chunks')
    ap.add_argument('--list', default=None, help='text file: one npz per line')
    ap.add_argument('--out_dir', required=True)
    ap.add_argument('--block', type=int, default=1024)
    args = ap.parse_args()

    paths = []
    if args.list:
        with open(args.list, 'r', encoding='utf-8') as f:
            for line in f:
                line = line.strip()
                if line and not line.startswith('#'):
                    paths.append(line)
    if args.files:
        paths.extend(sorted(glob.glob(args.files)))
    if not paths:
        print('no input files', flush=True)
        return

    os.makedirs(args.out_dir, exist_ok=True)
    print(f'[scan] {len(paths)} chunks -> {args.out_dir}', flush=True)
    for p in paths:
        base = os.path.basename(p).replace('.npz', '')
        out_path = os.path.join(args.out_dir, f'sector_{base}.npz')
        if is_done(out_path):
            print(f'[skip] {base}', flush=True)
            continue
        try:
            scan_one(p, out_path, args.block)
        except Exception as e:
            print(f'[FAIL] {base}: {type(e).__name__}: {e}', flush=True)
    print('[scan] all done', flush=True)


if __name__ == '__main__':
    main()
