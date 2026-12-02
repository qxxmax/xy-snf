#!/usr/bin/env python3
"""Faster variant of scan_stored.py (torch-CPU, multithreaded), designed to
run CONCURRENTLY with the original scanner on the same list:

  * processes the file list in --reverse order, so the two scanners meet in
    the middle instead of duplicating work;
  * skips files whose outputs are complete (same is_done rule);
  * writes through a process-unique tmp name, so a simultaneous finish on
    the meeting file cannot corrupt the output (os.replace is atomic);
  * computes the full-sample observables identically; the per-link
    margin_counts grid is evaluated on a 1/8 systematic subsample (the
    per-sample min_margin, used for top-K localization, stays full-sample).
    Subsampled rows are marked by margin_counts == -1 elsewhere.

Output format is identical to scan_stored.py plus 'margin_sub' (int, the
subsampling stride).
"""
import argparse
import glob
import json
import math
import os
import sys
import time

import numpy as np
import torch

math_pi = math.pi

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from sector_common import EPS_GRID, iter_npz_member, npz_member_shape
from sector_torch import link_diffs_t, plaq_q_t, winding_labels_t

torch.set_num_threads(max(2, min(8, (os.cpu_count() or 8) // 2)))

MARGIN_SUB = 8


def sector_stats_fast(th_np, eps_grid=EPS_GRID, margin_sub=MARGIN_SUB):
    th = torch.from_numpy(np.ascontiguousarray(th_np, dtype=np.float32))
    B = th.shape[0]
    dx, dy = link_diffs_t(th)
    q = plaq_q_t(dx, dy)
    q_abs = q.abs().sum(dim=(1, 2)).to(torch.int32)
    q_net = q.sum(dim=(1, 2)).to(torch.int32)
    wx, wy, wx_med, wy_med = winding_labels_t(dx, dy)
    sx = dx.sum(dim=2) / (2 * math_pi)
    sy = dy.sum(dim=1) / (2 * math_pi)
    dev = max(float((sx - torch.round(sx)).abs().max()),
              float((sy - torch.round(sy)).abs().max()))
    ndis_x = (wx != wx_med[:, None]).sum(dim=1).to(torch.int16)
    ndis_y = (wy != wy_med[:, None]).sum(dim=1).to(torch.int16)
    wmax_row = torch.maximum(wx.abs().max(dim=1).values,
                             wy.abs().max(dim=1).values).to(torch.int16)
    m1 = math_pi - dx.abs()
    m2 = math_pi - dy.abs()
    min_margin = torch.minimum(m1.amin(dim=(1, 2)), m2.amin(dim=(1, 2)))
    counts = torch.full((B, len(eps_grid)), -1, dtype=torch.int32)
    sel = torch.arange(0, B, margin_sub)
    m1s, m2s = m1[sel], m2[sel]
    for k, eps in enumerate(eps_grid):
        counts[sel, k] = ((m1s < eps).sum(dim=(1, 2))
                          + (m2s < eps).sum(dim=(1, 2))).to(torch.int32)
    sumcos_x = torch.cos(dx).sum(dim=(1, 2)).to(torch.float64)
    sumsin_x = torch.sin(dx).sum(dim=(1, 2)).to(torch.float64)
    sumcos_y = torch.cos(dy).sum(dim=(1, 2)).to(torch.float64)
    sumsin_y = torch.sin(dy).sum(dim=(1, 2)).to(torch.float64)
    out = dict(q_abs=q_abs, q_net=q_net,
               wx_med=wx_med, wy_med=wy_med,
               wx_mean=wx.to(torch.float64).mean(dim=1),
               wy_mean=wy.to(torch.float64).mean(dim=1),
               wx0=wx[:, 0], wy0=wy[:, 0],
               ndis_x=ndis_x, ndis_y=ndis_y, wmax_row=wmax_row,
               min_margin=min_margin.to(torch.float32),
               margin_counts=counts,
               sumcos_x=sumcos_x, sumsin_x=sumsin_x,
               sumcos_y=sumcos_y, sumsin_y=sumsin_y)
    out = {k: v.numpy() for k, v in out.items()}
    out['int_dev'] = np.full(B, dev, dtype=np.float32)
    return out


def find_theta_key(path):
    with np.load(path, allow_pickle=False) as d:
        for k in ('theta_f16', 'theta', 'configs'):
            if k in d.files:
                return k
    raise KeyError(f'no theta member found in {path}')


def is_done(out_path):
    if not os.path.exists(out_path):
        return False
    try:
        with np.load(out_path, allow_pickle=False) as d:
            return 'done' in d.files
    except Exception:
        return False


def scan_one(path, out_path, block):
    t0 = time.time()
    theta_key = find_theta_key(path)
    shape, dtype = npz_member_shape(path, theta_key)
    N, L = int(shape[0]), int(shape[1])
    small = {}
    with np.load(path, allow_pickle=False) as d:
        for k in ('W', 'M', 'E', 'vortex', 'beta', 'beta0', 'seed'):
            if k in d.files:
                small[k] = np.asarray(d[k])
    W = small.get('W')
    if W is None or W.shape[0] != N:
        raise ValueError(f'{path}: W missing or mismatched')

    acc = None
    for start, blk in iter_npz_member(path, theta_key, block_rows=block):
        st = sector_stats_fast(blk.astype(np.float32))
        if acc is None:
            acc = {k: [] for k in st}
        for k, v in st.items():
            acc[k].append(v)
    out = {k: np.concatenate(v, axis=0) for k, v in acc.items()}

    checks = {}
    if 'vortex' in small:
        stored_counts = np.rint(small['vortex'] * L * L).astype(np.int64)
        checks['vortex_count_mismatches'] = int(
            (stored_counts != out['q_abs']).sum())
        checks['vortex_count_maxabsdiff'] = int(
            np.abs(stored_counts - out['q_abs']).max(initial=0))
    checks['q_net_nonzero'] = int((out['q_net'] != 0).sum())
    checks['winding_int_dev_max'] = float(out['int_dev'].max(initial=0.0))
    out.pop('int_dev')

    tmp = out_path + f'.tmp{os.getpid()}.npz'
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
        margin_sub=MARGIN_SUB,
        done=np.array([1], dtype=np.int8),
        **out)
    os.replace(tmp, out_path)
    print(f'[scanF] {os.path.basename(path)}: N={N} L={L} '
          f'{time.time()-t0:.0f}s  checks={checks}', flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--files', default=None)
    ap.add_argument('--list', default=None)
    ap.add_argument('--out_dir', required=True)
    ap.add_argument('--block', type=int, default=1024)
    ap.add_argument('--reverse', action='store_true')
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
    if args.reverse:
        paths = paths[::-1]
    os.makedirs(args.out_dir, exist_ok=True)
    print(f'[scanF] {len(paths)} chunks -> {args.out_dir} '
          f'(reverse={args.reverse}, threads={torch.get_num_threads()})',
          flush=True)
    for p in paths:
        base = os.path.basename(p).replace('.npz', '')
        out_path = os.path.join(args.out_dir, f'sector_{base}.npz')
        if is_done(out_path):
            print(f'[skipF] {base}', flush=True)
            continue
        try:
            scan_one(p, out_path, args.block)
        except Exception as e:
            print(f'[FAILF] {base}: {type(e).__name__}: {e}', flush=True)
    print('[scanF] all done', flush=True)


if __name__ == '__main__':
    main()
