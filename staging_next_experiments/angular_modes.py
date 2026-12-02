#!/usr/bin/env python3
r"""Which angular structures carry the rare importance weights?

PURPOSE
    The L=128 sector rescan already showed that the weight tail is not a
    topological-sector failure: winding mismatch and vortex-count mismatch are
    both far too small, and removing wound configurations leaves the PSIS shape
    unchanged.  What remains open is which angular structure the tail IS
    associated with.  The XY angle field splits into a smooth long-wavelength
    part, a vortex part, and a global twist, and these are different physical
    channels with different relaxation times.

    This measures, per stored trajectory, four angular observables and relates
    them to the generalized work and to the rare-weight tail:

        B2      = Bx^2 + By^2,  B_mu = sum_x sin(theta_x - theta_{x+mu})
                  twist-sensitive; Bx is the quantity entering Upsilon
        S_kmin  = |sum_x e^{i theta_x} e^{i k.x}|^2 / V at the two minimal k
                  long-wavelength spin-wave power
        N_v     stored vortex count
        w2      = wx^2 + wy^2, global winding

    A marginal correlation is not enough.  All four covary with the energy, and
    the work covaries with the energy too, so a marginal ranking mostly
    measures which observable looks most like the energy.  The same trap was
    already hit once in this project: the per-step correlation between the work
    increment and the vortex density turned out to equal the energy-vortex
    correlation identically for the NE arm.  Every quantity here is therefore
    reported marginally, partially (controlling for E), as a standardized
    tail-versus-bulk shift, and as a unique contribution in a joint regression.

INPUTS   configs_eta*/L{L}_{snf,ne}_b1.12*.npz with theta_f16, W, E, M, vortex
OUTPUTS  staging_next_experiments/out_angular/angular_modes.json (+ per-cell npz)
GPU-or-CPU: GPU for the reductions; configurations are streamed from the zip
    member in batches, so resident memory stays a few hundred MB regardless of
    the 3.3 GB member size.  Gated on total system memory.

LAUNCH
    C:\Users\mxq\miniconda3\envs\torch_env\python.exe ^
        staging_next_experiments\angular_modes.py --cells L128_snf,L128_ne
    Optional: --chunks 3   --batch 2048   --ram_cap_gb 55
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import os
import sys
import time
import zipfile

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
os.chdir(ROOT)

import uniform_meas as um                                          # noqa: E402

OUT_DIR = os.path.join(HERE, 'out_angular')
OUT_JSON = os.path.join(OUT_DIR, 'angular_modes.json')
TWO_PI = 2.0 * math.pi


def find_cells():
    """Map a cell label to the list of npz files holding its trajectories."""
    cells = {}
    for pat, tag in ((os.path.join(ROOT, 'configs_eta', 'L*_*_b1.12.npz'), ''),
                     (os.path.join(ROOT, 'configs_eta_equaless_20260728',
                                   'L*_snf_b1.12_chunk*.npz'), 'eq')):
        for p in sorted(glob.glob(pat)):
            base = os.path.basename(p)
            L = base.split('_')[0]
            meth = base.split('_')[1]
            key = f'{L}_{meth}' + ('_eq' if tag else '')
            cells.setdefault(key, []).append(p)
    return cells


def wrap(x):
    return (x + math.pi) % TWO_PI - math.pi


@torch.no_grad()
def angular_observables(theta):
    """theta (B, L, L) float32 on device -> dict of per-configuration scalars."""
    B, L, _ = theta.shape
    V = L * L
    dx = theta - torch.roll(theta, -1, dims=2)
    dy = theta - torch.roll(theta, -1, dims=1)
    Bx = torch.sin(dx).sum(dim=(1, 2))
    By = torch.sin(dy).sum(dim=(1, 2))
    Ax = torch.cos(dx).sum(dim=(1, 2))

    idx = torch.arange(L, device=theta.device, dtype=theta.dtype)
    ph = TWO_PI * idx / L
    e = torch.exp(1j * theta.to(torch.complex64))
    fx = (e * torch.exp(1j * ph.to(torch.complex64))[None, None, :]).sum(dim=(1, 2))
    fy = (e * torch.exp(1j * ph.to(torch.complex64))[None, :, None]).sum(dim=(1, 2))
    S_kmin = 0.5 * (fx.abs() ** 2 + fy.abs() ** 2) / V

    wdx, wdy = wrap(dx), wrap(dy)
    # per-line sums of wrapped differences are exact multiples of 2*pi.  Keeping
    # them unrounded measures smooth twist; rounding gives the integer winding
    # sector.  The two must be reported separately: they are different channels
    # and only the second is topological.
    lx = -wdx.sum(dim=2) / TWO_PI
    ly = -wdy.sum(dim=1) / TWO_PI
    twist_x, twist_y = lx.mean(dim=1), ly.mean(dim=1)
    wind_x = torch.round(lx).median(dim=1).values
    wind_y = torch.round(ly).median(dim=1).values

    q = wdx + torch.roll(wdy, -1, dims=2) - torch.roll(wdx, -1, dims=1) - wdy
    nv = (torch.round(q / TWO_PI).abs() > 0.5).sum(dim=(1, 2)).to(theta.dtype)

    return {'B2': (Bx ** 2 + By ** 2), 'Bx': Bx, 'By': By, 'Ax': Ax,
            'S_kmin': S_kmin,
            'twist2': twist_x ** 2 + twist_y ** 2,
            'wind2_int': wind_x ** 2 + wind_y ** 2,
            'nvort_recomputed': nv}


def stream_theta(path, batch, device):
    """Yield (batch, L, L) float32 tensors without materializing the member."""
    z = zipfile.ZipFile(path)
    name = [n for n in z.namelist() if n.startswith('theta')][0]
    with z.open(name) as fh:
        ver = np.lib.format.read_magic(fh)
        reader = {(1, 0): np.lib.format.read_array_header_1_0,
                  (2, 0): np.lib.format.read_array_header_2_0}[ver]
        shape, fortran, dtype = reader(fh)
        assert not fortran, name
        n, L1, L2 = shape
        itemsize = dtype.itemsize
        per = L1 * L2 * itemsize
        done = 0
        while done < n:
            m = min(batch, n - done)
            buf = fh.read(per * m)
            a = np.frombuffer(buf, dtype=dtype).reshape(m, L1, L2)
            yield torch.from_numpy(a.astype(np.float32)).to(device)
            done += m


def spearman(a, b):
    ra = np.argsort(np.argsort(a)).astype(np.float64)
    rb = np.argsort(np.argsort(b)).astype(np.float64)
    return float(np.corrcoef(ra, rb)[0, 1])


def partial_spearman(a, b, c):
    """Spearman of a and b after removing the linear effect of rank(c)."""
    ra = np.argsort(np.argsort(a)).astype(np.float64)
    rb = np.argsort(np.argsort(b)).astype(np.float64)
    rc = np.argsort(np.argsort(c)).astype(np.float64)
    A = np.vstack([np.ones_like(rc), rc]).T
    res = lambda y: y - A @ np.linalg.lstsq(A, y, rcond=None)[0]
    return float(np.corrcoef(res(ra), res(rb))[0, 1])


def block_boot_partial(W, x, E, block, n_boot, seed):
    """Error on the partial Spearman from resampling contiguous blocks.

    Trajectories are generated in order from a refreshed pool, so neighbours
    are not independent; the manuscript uses contiguous blocks of 128 and the
    same unit is used here.
    """
    n = len(W) // block
    if n < 8:
        return float('nan')
    idx = np.arange(n * block).reshape(n, block)
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n_boot):
        pick = idx[rng.integers(0, n, n)].ravel()
        out.append(partial_spearman(W[pick], x[pick], E[pick]))
    return float(np.std(out, ddof=1))


def tail_shift(x, w_logw, frac):
    """Standardized mean shift of x between the top-frac weights and the bulk."""
    k = max(1, int(round(frac * len(x))))
    order = np.argsort(w_logw)[::-1]
    tail, bulk = order[:k], order[k:]
    s = x.std(ddof=1)
    if s == 0:
        return float('nan')
    return float((x[tail].mean() - x[bulk].mean()) / s)


def unique_contributions(y, X, names):
    """Drop-one R^2 loss for each column of X, on standardized variables."""
    Z = (X - X.mean(0)) / X.std(0, ddof=1)
    yz = (y - y.mean()) / y.std(ddof=1)
    def r2(cols):
        A = np.hstack([np.ones((len(yz), 1)), Z[:, cols]])
        beta, *_ = np.linalg.lstsq(A, yz, rcond=None)
        r = yz - A @ beta
        return 1.0 - (r ** 2).sum() / (yz ** 2).sum()
    full = r2(list(range(Z.shape[1])))
    out = {'R2_full': float(full)}
    for i, nm in enumerate(names):
        cols = [j for j in range(Z.shape[1]) if j != i]
        out[f'dR2_{nm}'] = float(full - r2(cols))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--cells', type=str, default='')
    ap.add_argument('--chunks', type=int, default=1)
    ap.add_argument('--batch', type=int, default=2048)
    ap.add_argument('--ram_cap_gb', type=float, default=55.0)
    ap.add_argument('--min_free_mib', type=int, default=3000)
    ap.add_argument('--block', type=int, default=128)
    ap.add_argument('--n_boot', type=int, default=200)
    ap.add_argument('--seed', type=int, default=20260901)
    ap.add_argument('--force', action='store_true')
    ap.add_argument('--list', action='store_true')
    args = ap.parse_args()

    cells = find_cells()
    if args.list:
        for k, v in sorted(cells.items()):
            print(f'  {k:<16} {len(v)} file(s)')
        return
    os.makedirs(OUT_DIR, exist_ok=True)
    want = [c for c in args.cells.split(',') if c] or sorted(cells)
    um.wait_for_ram(args.ram_cap_gb, 2.0, tag=':start')
    device = um.require_gpu(args.min_free_mib)

    state = um.load_json(OUT_JSON, {})
    state.setdefault('meta', {
        'script': 'angular_modes.py',
        'observables': ['B2', 'S_kmin', 'nvort', 'w2'],
        'controls': 'every relation is reported marginally and after removing E',
        'note': 'marginal ranking alone mostly measures similarity to the energy'})
    state.setdefault('results', {})

    for cell in want:
        files = cells.get(cell, [])[:args.chunks]
        if not files:
            print(f'skip {cell}: no files', flush=True)
            continue
        if state['results'].get(cell, {}).get('done') and not args.force:
            print(f'skip {cell} (done)', flush=True)
            continue
        print(f'--- {cell}: {len(files)} file(s) ---', flush=True)
        acc = {}
        t0 = time.time()
        for fi, p in enumerate(files):
            um.wait_for_ram(args.ram_cap_gb, 2.0, tag=':chunk')
            z = np.load(p)
            base = {k: np.asarray(z[k], dtype=np.float64) for k in
                    ('W', 'E', 'M', 'vortex') if k in z.files}
            parts = []
            n = 0
            for tb in stream_theta(p, args.batch, device):
                o = um.oom_retry(angular_observables, tb, tag=':obs',
                                 min_free_mib=args.min_free_mib)
                parts.append({k: v.detach().float().cpu().numpy() for k, v in o.items()})
                n += tb.shape[0]
                del tb
            got = {k: np.concatenate([q[k] for q in parts]).astype(np.float64)
                   for k in parts[0]}
            got.update(base)
            for k, v in got.items():
                acc.setdefault(k, []).append(v)
            print(f'    [{fi+1}/{len(files)}] {os.path.basename(p)[:44]}  N={n}  '
                  f'{time.time()-t0:.0f}s', flush=True)
        D = {k: np.concatenate(v) for k, v in acc.items()}
        N = len(D['W'])

        W = D['W']
        logw = -(W - W.mean())          # larger = heavier weight
        E = D['E'] if 'E' in D else -D['Ax']
        names = ['B2', 'S_kmin', 'twist2', 'nvort', 'wind2_int']
        cols = {'B2': D['B2'], 'S_kmin': D['S_kmin'], 'twist2': D['twist2'],
                'nvort': D.get('vortex', D['nvort_recomputed']),
                'wind2_int': D['wind2_int']}

        rec = {'N': int(N), 'files': [os.path.basename(f) for f in files],
               'block': args.block,
               'marginal_spearman_W': {}, 'partial_spearman_W_given_E': {},
               'partial_spearman_err': {},
               'tail_shift_0p1pct': {}, 'tail_shift_1pct': {},
               'spearman_with_E': {},
               'wind_sector_fraction_nonzero':
                   float((cols['wind2_int'] > 0.5).mean())}
        for nm in names:
            x = cols[nm]
            rec['marginal_spearman_W'][nm] = spearman(W, x)
            rec['partial_spearman_W_given_E'][nm] = partial_spearman(W, x, E)
            rec['partial_spearman_err'][nm] = block_boot_partial(
                W, x, E, args.block, args.n_boot, args.seed)
            rec['spearman_with_E'][nm] = spearman(E, x)
            rec['tail_shift_0p1pct'][nm] = tail_shift(x, logw, 0.001)
            rec['tail_shift_1pct'][nm] = tail_shift(x, logw, 0.01)
        rec['joint_regression'] = unique_contributions(
            logw, np.vstack([E] + [cols[n] for n in names]).T, ['E'] + names)
        rec['done'] = True
        state['results'][cell] = rec

        npz = os.path.join(OUT_DIR, f'angular_{cell}.npz')
        np.savez_compressed(npz, W=W, E=E, **{k: cols[k] for k in names})
        um.atomic_json(um.guard_write(OUT_JSON, OUT_DIR), state)

        print(f'  N={N}   nonzero winding sector: {100*rec["wind_sector_fraction_nonzero"]:.2f}%')
        print('  %-10s %9s %17s %9s %9s %9s' % ('obs', 'rho(W,X)', 'given E',
                                                'rho(E,X)', 'tail0.1%', 'tail1%'))
        for nm in names:
            print('  %-10s %9.3f %9.3f+-%.3f %9.3f %9.2f %9.2f' % (
                nm, rec['marginal_spearman_W'][nm],
                rec['partial_spearman_W_given_E'][nm],
                rec['partial_spearman_err'][nm],
                rec['spearman_with_E'][nm],
                rec['tail_shift_0p1pct'][nm], rec['tail_shift_1pct'][nm]))
        jr = rec['joint_regression']
        print('  joint R2=%.4f   unique dR2: %s' % (
            jr['R2_full'], '  '.join('%s=%.4f' % (n, jr['dR2_' + n])
                                     for n in ['E'] + names)), flush=True)

    print('\nwrote', OUT_JSON, flush=True)


if __name__ == '__main__':
    main()
