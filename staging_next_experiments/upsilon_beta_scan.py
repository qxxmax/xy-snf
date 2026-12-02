#!/usr/bin/env python3
r"""Upsilon(beta, L) scan around beta=1.12 -> Weber-Minnhagen beta_BKT.

PURPOSE
    Localize the BKT coupling from our own data.  The helicity modulus
    Upsilon(beta, L) is computed on a small beta grid around 1.12 by
    REWEIGHTING samples produced at nearby anchor couplings:

        w(beta) ~ exp(-W_snf + (beta - bt_anchor) * C),   C = sum_links cos(d)

    (S(beta) = -beta*C, so moving the coupling only reweights by exp((beta-bt)C);
    the anchor's SNF work W enters as usual).  With Upsilon(beta, L) in hand,
    the Weber-Minnhagen finite-size form

        Upsilon(beta_BKT, L) = (2 / (pi*beta_BKT)) * (1 + 1/(2*(ln L + c)))

    holds with a free constant c ONLY at beta_BKT; we fit it at every grid
    beta and take the chi^2 minimum as the beta_BKT estimate (plus the naive
    2/(pi*beta) crossings per L as a cross-check).

TWO MODES (--mode)
    snf (default, GPU-light):
        Uses EXISTING checkpoints found via snf_xy.loading at anchors
        bt in {1.00, 1.12, 1.25} (gap 0.10).  Inventory on disk today:
          L=16 : 1.00, 1.12, 1.25   (all present)
          L=32 : 1.00, 1.12, 1.25
          L=64 : 1.00, 1.12, 1.25
          L=128: 1.12, 1.25         (no bt=1.00 ckpt -> that anchor is skipped
                                     and betas below ~1.06 lean on the 1.12
                                     anchor; watch the reported rw_ESS)
        For the 1.12 anchor, the saved unified-protocol configs in
        configs_eta_v2/ are reused when available (free statistics, CPU-only
        derivation); other anchors get a fresh small SNF sample (default 8192).
    localmc (CPU-capable fallback, slower):
        Ignores checkpoints entirely; runs a plain local Metropolis+OR chain
        AT EACH grid beta and measures Upsilon directly (no reweighting).
        Use if checkpoints prove insufficient (e.g. rw_ESS collapses at the
        grid edges) or if no GPU is available.

INPUTS
    ckpts_matrix_L{16,32,64,128} checkpoints (snf mode), and optionally
    configs_eta_v2\L{L}_snf_b1.12_c*.npz.

OUTPUTS
    staging_next_experiments\upsilon_cache\*.npz  (per-anchor sample caches;
        reruns skip finished anchors -> fully resumable)
    upsilon_beta_scan.json  (Upsilon(beta, L) table with jackknife errors and
        reweighting ESS, WM chi^2(beta) curve, beta_BKT estimate, crossings)
    plus a printed table.

EXPECTED RUNTIME
    snf mode: ~20-40 min GPU (a few 8192-config anchor samples; L=128 chunk
        rate ~130 s / 8192 configs) + ~10-20 min CPU for the saved-config
        derivation.  localmc mode: several hours CPU (or ~1 h GPU).

GPU-or-CPU: snf mode wants a GPU (VRAM-gated, ~4 GB); localmc runs on CPU.

LAUNCH (from anywhere; the script chdirs to the repo root):
    C:\Users\mxq\miniconda3\envs\torch_env\python.exe ^
        staging_next_experiments\upsilon_beta_scan.py --mode snf
    C:\Users\mxq\miniconda3\envs\torch_env\python.exe ^
        staging_next_experiments\upsilon_beta_scan.py --mode localmc --device cpu
"""
import argparse
import glob
import json
import math
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
os.chdir(ROOT)

import numpy as np
import torch

from snf_xy.physics import XYAction
from snf_xy.mc_local import local_thermalize, local_sweep
from snf_xy.montecarlo import checkerboard_masks
from snf_xy.loading import find_checkpoint, build_flow_from_state
from snf_xy.vram_gate import wait_for_vram

dtype = torch.float32
J = 1.0
CACHE_DIR = os.path.join('staging_next_experiments', 'upsilon_cache')
OUT_JSON = 'upsilon_beta_scan.json'


# ----------------------------------------------------------------------
# per-config link sums (the only raw ingredients Upsilon + reweighting need)
# ----------------------------------------------------------------------

def link_sums_np(theta, batch=2000):
    """theta (N,L,L) float -> per-config Ax,Bx,Ay,By (cos/sin link sums)."""
    N = theta.shape[0]
    out = {k: np.empty(N, np.float64) for k in ('Ax', 'Bx', 'Ay', 'By')}
    for s in range(0, N, batch):
        th = theta[s:s + batch].astype(np.float32)
        dx = th - np.roll(th, -1, axis=2)
        dy = th - np.roll(th, -1, axis=1)
        out['Ax'][s:s + batch] = np.cos(dx).sum(axis=(1, 2))
        out['Bx'][s:s + batch] = np.sin(dx).sum(axis=(1, 2))
        out['Ay'][s:s + batch] = np.cos(dy).sum(axis=(1, 2))
        out['By'][s:s + batch] = np.sin(dy).sum(axis=(1, 2))
    return out


# ----------------------------------------------------------------------
# anchor sample acquisition (all three sources land in the same cache format:
# W, Ax, Bx, Ay, By, bt_anchor;  C = Ax + Ay)
# ----------------------------------------------------------------------

def cache_path(L, bt, source):
    return os.path.join(CACHE_DIR, f'ups_L{L}_bt{bt:.2f}_{source}.npz')


def derive_from_saved_configs(L, bt, max_cfg):
    """CPU: reuse configs_eta_v2 unified-protocol samples for the bt anchor."""
    paths = sorted(glob.glob(
        os.path.join('configs_eta_v2', f'L{L}_snf_b{bt:.2f}_c*.npz')))
    if not paths:
        return None
    W, TH = [], []
    n = 0
    for p in paths:
        with np.load(p) as d:
            W.append(d['W'])
            TH.append(d['theta_f16'])
            n += d['W'].shape[0]
        if n >= max_cfg:
            break
    W = np.concatenate(W)[:max_cfg]
    TH = np.concatenate(TH)[:max_cfg]
    s = link_sums_np(TH)
    return {'W': W.astype(np.float64), 'bt': bt, **s}


@torch.no_grad()
def gen_snf_anchor(L, bt, gap, n_samples, batch, device, n_or=2):
    """GPU: small fresh sample from an existing checkpoint at (L, bt)."""
    path = find_checkpoint(L, bt, gap, method='O2')
    if path is None:
        return None
    sd = torch.load(path, map_location=device, weights_only=False)
    flow, action, betas = build_flow_from_state(sd, device, dtype, n_or=n_or)
    b0 = float(sd['beta0'])
    delta0 = min(math.pi, 2.0 / max(b0, 0.2))
    masks = checkerboard_masks(L, L, device, dtype)
    pool = local_thermalize(512, L, b0, 1.0, device, dtype,
                            n_therm=max(1000, 40 * L), n_or=2)
    n_pass = (n_samples + batch - 1) // batch
    W = np.empty(n_pass * batch)
    TH = np.empty((n_pass * batch, L, L), np.float16)
    for p in range(n_pass):
        pool = local_sweep(pool, b0, 1.0, delta0, masks, n_or=1)
        idx = torch.randint(0, pool.shape[0], (batch,), device=device)
        x = pool[idx]
        s0 = action(x, b0)
        xo, w, *_ = flow(x, s0)
        sl = slice(p * batch, (p + 1) * batch)
        W[sl] = w.detach().cpu().numpy()
        TH[sl] = xo.detach().to(torch.float16).cpu().numpy()
    s = link_sums_np(TH)
    print(f'  [anchor L={L} bt={bt:.2f}] {len(W)} configs from {path}',
          flush=True)
    return {'W': W, 'bt': bt, 'ckpt': path, **s}


@torch.no_grad()
def gen_localmc(L, beta, n_samples, device, n_chains=256, n_skip=2, n_or=2):
    """Local-MC-only sampling directly at `beta` (fallback mode; W = 0)."""
    delta = min(math.pi, 2.0 / max(beta, 0.2))
    masks = checkerboard_masks(L, L, device, dtype)
    pool = local_thermalize(n_chains, L, beta, 1.0, device, dtype,
                            n_therm=max(1000, 40 * L), n_or=n_or)
    n_pass = (n_samples + n_chains - 1) // n_chains
    TH = np.empty((n_pass * n_chains, L, L), np.float16)
    for p in range(n_pass):
        for _ in range(n_skip):
            pool = local_sweep(pool, beta, 1.0, delta, masks, n_or=n_or)
        TH[p * n_chains:(p + 1) * n_chains] = \
            pool.detach().to(torch.float16).cpu().numpy()
    s = link_sums_np(TH)
    return {'W': np.zeros(n_pass * n_chains), 'bt': beta, **s}


def get_anchor(L, bt, args, device):
    """Cached anchor sample for (L, bt) in snf mode, or None if no source."""
    for source in ('saved', 'gen'):
        p = cache_path(L, bt, source)
        if os.path.exists(p):
            with np.load(p) as d:
                return {k: d[k] for k in ('W', 'Ax', 'Bx', 'Ay', 'By')} | \
                       {'bt': float(d['bt'])}
    d = None
    if abs(bt - 1.12) < 1e-9:
        d = derive_from_saved_configs(L, bt, args.max_saved)
        source = 'saved'
    if d is None:
        d = gen_snf_anchor(L, bt, args.gap, args.n_samples, args.batch, device)
        source = 'gen'
    if d is None:
        return None
    os.makedirs(CACHE_DIR, exist_ok=True)
    np.savez_compressed(cache_path(L, bt, source),
                        W=d['W'], Ax=d['Ax'], Bx=d['Bx'],
                        Ay=d['Ay'], By=d['By'], bt=d['bt'])
    return d


# ----------------------------------------------------------------------
# reweighted Upsilon + jackknife
# ----------------------------------------------------------------------

def upsilon_reweighted(d, beta, V, n_blocks=32):
    """Upsilon(beta) from an anchor sample d, with jackknife error and the
    effective sample size of the combined (SNF x coupling-shift) weights."""
    C = d['Ax'] + d['Ay']
    logw = -d['W'] + (beta - d['bt']) * C
    logw = logw - logw.max()
    w = np.exp(logw)

    def ups(wsel, sel=slice(None)):
        wn = wsel / wsel.sum()
        vals = []
        for A, B in ((d['Ax'][sel], d['Bx'][sel]),
                     (d['Ay'][sel], d['By'][sel])):
            mA = np.sum(wn * A)
            mB2 = np.sum(wn * B * B)
            vals.append((J * mA - beta * J * J * mB2) / V)
        return 0.5 * (vals[0] + vals[1])

    val = ups(w)
    wn = w / w.sum()
    rw_ess = float(1.0 / np.sum(wn * wn))

    N = len(w)
    bs = N // n_blocks
    jk = []
    for k in range(n_blocks):
        mask = np.ones(n_blocks * bs, bool)
        mask[k * bs:(k + 1) * bs] = False
        idx = np.where(mask)[0]
        jk.append(ups(w[idx], idx))
    err = float(np.sqrt((n_blocks - 1) * np.var(jk)))
    return float(val), err, rw_ess


# ----------------------------------------------------------------------
# Weber-Minnhagen intersection
# ----------------------------------------------------------------------

def wm_chi2(beta, ups_by_L):
    """Best-fit chi^2 of Upsilon(L) = (2/(pi*beta))*(1 + 0.5/(ln L + c))
    over a dense c grid.  ups_by_L: {L: (val, err)}."""
    Ls = np.array(sorted(ups_by_L))
    y = np.array([ups_by_L[L][0] for L in Ls])
    e = np.array([max(ups_by_L[L][1], 1e-6) for L in Ls])
    lnL = np.log(Ls)
    pref = 2.0 / (math.pi * beta)
    best = (np.inf, None)
    for c in np.linspace(-lnL.min() + 0.05, 12.0, 2400):
        f = pref * (1.0 + 0.5 / (lnL + c))
        chi2 = float(np.sum(((y - f) / e) ** 2))
        if chi2 < best[0]:
            best = (chi2, float(c))
    return {'chi2': best[0], 'c': best[1], 'ndof': max(len(Ls) - 1, 1)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--mode', choices=['snf', 'localmc'], default='snf')
    ap.add_argument('--Ls', type=str, default='16,32,64,128')
    ap.add_argument('--anchors', type=str, default='1.00,1.12,1.25',
                    help='anchor beta_tar values to look for ckpts at (snf mode)')
    ap.add_argument('--gap', type=float, default=0.10)
    ap.add_argument('--beta_min', type=float, default=1.06)
    ap.add_argument('--beta_max', type=float, default=1.18)
    ap.add_argument('--beta_step', type=float, default=0.01)
    ap.add_argument('--n_samples', type=int, default=8192,
                    help='fresh configs per generated anchor (snf) / per '
                         'grid beta (localmc)')
    ap.add_argument('--max_saved', type=int, default=30000,
                    help='cap on configs_eta_v2 configs reused per anchor')
    ap.add_argument('--batch', type=int, default=256)
    ap.add_argument('--device', default='cuda')
    ap.add_argument('--min_free_mib', type=int, default=4000)
    args = ap.parse_args()

    device = args.device if torch.cuda.is_available() else 'cpu'
    if device.startswith('cuda'):
        wait_for_vram(min_free_mib=args.min_free_mib, poll_s=60)
    torch.manual_seed(20260731)
    np.random.seed(20260731)

    Ls = [int(x) for x in args.Ls.split(',')]
    anchors = [float(x) for x in args.anchors.split(',')]
    n_grid = int(round((args.beta_max - args.beta_min) / args.beta_step)) + 1
    grid = [round(args.beta_min + i * args.beta_step, 6) for i in range(n_grid)]

    # ---- acquire anchor samples ----
    samples = {}     # (L, bt) -> sample dict
    t0 = time.time()
    if args.mode == 'snf':
        for L in Ls:
            for bt in anchors:
                d = get_anchor(L, bt, args, device)
                if d is None:
                    print(f'[warn] no ckpt/configs for L={L} bt={bt:.2f} '
                          f'-> anchor skipped', flush=True)
                    continue
                samples[(L, bt)] = d
    else:
        for L in Ls:
            for beta in grid:
                p = cache_path(L, beta, 'localmc')
                if os.path.exists(p):
                    with np.load(p) as d:
                        samples[(L, beta)] = \
                            {k: d[k] for k in ('W', 'Ax', 'Bx', 'Ay', 'By')} | \
                            {'bt': float(d['bt'])}
                    continue
                print(f'[localmc] L={L} beta={beta:.3f} '
                      f'({args.n_samples} configs)', flush=True)
                d = gen_localmc(L, beta, args.n_samples, device)
                os.makedirs(CACHE_DIR, exist_ok=True)
                np.savez_compressed(p, W=d['W'], Ax=d['Ax'], Bx=d['Bx'],
                                    Ay=d['Ay'], By=d['By'], bt=d['bt'])
                samples[(L, beta)] = d
    print(f'[samples] {len(samples)} anchors ready ({time.time()-t0:.0f}s)',
          flush=True)

    # ---- Upsilon(beta, L) ----
    table = {}       # str(L) -> {str(beta): {ups, err, rw_ess, anchor}}
    for L in Ls:
        V = L * L
        avail = [bt for (LL, bt) in samples if LL == L]
        if not avail:
            print(f'[warn] no anchors at all for L={L}', flush=True)
            continue
        row = {}
        for beta in grid:
            bt = min(avail, key=lambda b: abs(beta - b))
            val, err, rw_ess = upsilon_reweighted(samples[(L, bt)], beta, V)
            row[f'{beta:.3f}'] = {'ups': val, 'err': err,
                                  'rw_ess': rw_ess, 'anchor': bt}
        table[str(L)] = row

    # ---- WM fit chi^2(beta) + naive crossings ----
    wm = {}
    for beta in grid:
        ups_by_L = {}
        for L in Ls:
            r = table.get(str(L), {}).get(f'{beta:.3f}')
            if r is not None:
                ups_by_L[L] = (r['ups'], r['err'])
        if len(ups_by_L) >= 3:
            wm[f'{beta:.3f}'] = wm_chi2(beta, ups_by_L)
    beta_bkt = None
    if wm:
        beta_bkt = float(min(wm, key=lambda b: wm[b]['chi2']))

    crossings = {}
    for L in Ls:
        row = table.get(str(L), {})
        prev = None
        for beta in grid:
            r = row.get(f'{beta:.3f}')
            if r is None:
                continue
            diff = r['ups'] - 2.0 / (math.pi * beta)
            if prev is not None and prev[1] > 0 >= diff:
                b1, d1 = prev
                crossings[str(L)] = b1 + (beta - b1) * d1 / (d1 - diff)
                break
            prev = (beta, diff)

    out = {'mode': args.mode, 'Ls': Ls, 'beta_grid': grid,
           'anchors_used': sorted(f'L{L}_bt{bt:.2f}' for (L, bt) in samples),
           'upsilon': table, 'wm_fit': wm, 'beta_BKT_wm': beta_bkt,
           'kn_crossings_2_over_pi_beta': crossings,
           'config': vars(args)}
    with open(OUT_JSON, 'w') as f:
        json.dump(out, f, indent=2)

    # ---- printed table ----
    print(f'\n=== Upsilon(beta, L), mode={args.mode} '
          f'(2/(pi*beta) shown for reference) ===')
    hdr = f'{"beta":>7s} {"2/pi b":>8s}'
    for L in Ls:
        hdr += f'  {"L=" + str(L):>16s}'
    print(hdr)
    for beta in grid:
        line = f'{beta:>7.3f} {2.0/(math.pi*beta):>8.4f}'
        for L in Ls:
            r = table.get(str(L), {}).get(f'{beta:.3f}')
            line += (f'  {r["ups"]:>7.4f}+-{r["err"]:<6.4f}'
                     if r else f'  {"---":>16s}')
        print(line)
    if wm:
        print('\nWM chi2(beta):')
        for b in sorted(wm):
            print(f'  beta={b}: chi2/ndof={wm[b]["chi2"]/wm[b]["ndof"]:.3f} '
                  f'(c={wm[b]["c"]:.2f})')
        print(f'\nbeta_BKT (WM chi2 minimum) = {beta_bkt}')
    if crossings:
        print(f'KN crossings 2/(pi*beta): {crossings}')
    print(f'saved -> {OUT_JSON}')


if __name__ == '__main__':
    main()
