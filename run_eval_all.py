#!/usr/bin/env python3
"""Run eval_physics-style evaluation across all O2 SNF ckpts produced by
matrix_o2.py and write a single consolidated JSON for the paper tables/figs.

For each (L, beta_tar, gap) cell we report:
  * NE-MCMC baseline and trained SNF
      - N_samples, ESS_frac (no err), <W>+/-err, var(W)+/-err
      - E/V, |m|, chi, Cv, rho_v each +/- bootstrap error
  * Wolff reference at beta_tar (single long chain, bootstrap errs)
  * pull = |snf - ref|/sqrt(snf_err^2 + ref_err^2) per observable

Defaults: 30 measurement passes x batch -> ~2000 samples (use --large
for 4000), 200 bootstrap resamples.  The Wolff pool is thermalized once
per (L, beta_tar) and cached.

Usage (one L at a time, save to per-L json):
    python run_eval_all.py --L 16 --ckpt_dir ckpts_matrix_L16 \
        --out eval_physics_L16.json

Then merge with merge_eval_jsons.py for the figures/tables.
"""
import argparse, glob, json, math, os, time
import numpy as np
import torch

from snf_xy.physics import (XYAction, magnetization, energy_density,
                              internal_energy_total, vortex_density)
from snf_xy.mc_local import init_update_local, local_thermalize, local_sweep
from snf_xy.montecarlo import checkerboard_masks
from snf_xy.smearing import XYStoutSmearing
from snf_xy.smearing_o2 import XYStoutSmearingO2
from snf_xy.wolff import wolff_sweep, wolff_thermalize
from snf_xy import flow as fw

from eval_physics import (snf_observables, wolff_reference,
                            load_flow_from_ckpt, _combine_obs)


def parse_ckpt_filename(path):
    """snf_O2_L16_bt0.800_g0.100.pt -> (16, 0.8, 0.1)"""
    name = os.path.basename(path).replace('.pt', '')
    toks = name.split('_')
    L = int(toks[2][1:])
    bt = float(toks[3][2:])
    g = float(toks[4][1:])
    return L, bt, g


def pull(a, ae, b, be):
    s = math.sqrt(ae * ae + be * be + 1e-30)
    return abs(a - b) / s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--device', type=str, default='cuda')
    ap.add_argument('--L', type=int, required=True)
    ap.add_argument('--ckpt_dir', type=str, required=True)
    ap.add_argument('--n_step', type=int, default=64)
    ap.add_argument('--smearing_steps', type=int, default=2)
    ap.add_argument('--n_or', type=int, default=2)
    # eval sample budget
    ap.add_argument('--batch', type=int, default=64)
    ap.add_argument('--pool', type=int, default=256)
    ap.add_argument('--n_meas', type=int, default=32,
                    help='passes; total samples per cell = n_meas*batch')
    ap.add_argument('--n_boot', type=int, default=200)
    # Wolff ref
    ap.add_argument('--wolff_pool', type=int, default=512)
    ap.add_argument('--wolff_n_meas', type=int, default=300)
    ap.add_argument('--out', type=str, required=True)
    ap.add_argument('--skip_existing', action='store_true',
                    help='if --out already exists, skip cells already in it')
    args = ap.parse_args()

    dtype = torch.float32; torch.set_default_dtype(dtype)
    device = args.device if torch.cuda.is_available() else 'cpu'
    L = args.L

    ckpts = sorted(glob.glob(os.path.join(args.ckpt_dir, '*.pt')))
    if not ckpts:
        raise SystemExit(f'no ckpts in {args.ckpt_dir}')
    print(f'\n=== eval physics: L={L}, {len(ckpts)} ckpts, '
          f'samples/cell = {args.n_meas * args.batch} ===\n')

    # Common modules
    action = XYAction(2)
    update = init_update_local(L, L, device, dtype, n_or=args.n_or)
    masks = checkerboard_masks(L, L, device, dtype)

    # Load existing output (skip-existing)
    if args.skip_existing and os.path.isfile(args.out):
        with open(args.out) as f:
            out = json.load(f)
    else:
        out = {'L': L, 'config': vars(args), 'cells': {}}

    # We will keep a prior pool *per beta0* (cells share pools if beta0 same)
    pool_cache = {}    # beta0 -> tensor pool
    wolff_cache = {}   # (beta_tar) -> wolff_reference dict

    t_start = time.time()
    for ck_idx, ckpt in enumerate(ckpts):
        Lp, bt, gap = parse_ckpt_filename(ckpt)
        if Lp != L:
            continue
        b0 = bt - gap
        cell_key = f'bt{bt:.3f}_g{gap:.3f}'
        if args.skip_existing and cell_key in out['cells']:
            print(f'[{ck_idx+1}/{len(ckpts)}] skip {cell_key} (already in out)')
            continue
        print(f'\n[{ck_idx+1}/{len(ckpts)}] cell={cell_key} '
              f'(beta {b0:.3f} -> {bt:.3f})')

        # prior pool at beta0
        if b0 not in pool_cache:
            print(f'  thermalize prior pool @ beta0={b0:.3f} ...', flush=True)
            tt = time.time()
            pool_cache[b0] = local_thermalize(args.pool, L, b0, 1.0, device, dtype,
                                              n_therm=max(800, 30 * L), n_or=2)
            print(f'    done in {time.time()-tt:.0f}s')
        pool = pool_cache[b0]
        delta0 = min(math.pi, 2.0 / max(b0, 0.2))
        refresh = lambda pl, b: local_sweep(pl, b, 1.0, delta0, masks, n_or=1)

        betas = torch.linspace(b0 + (bt - b0) / args.n_step, bt, args.n_step,
                                device=device, dtype=dtype)

        # Trained SNF
        flow_snf, sd = load_flow_from_ckpt(ckpt, action, betas, update,
                                              device, dtype)
        # NE baseline (same prior_pool, same betas, no smearing)
        flow_ne = fw.make_NED(betas, action, update, device)

        tt = time.time()
        res_ne, pool = snf_observables(flow_ne, pool, action, b0, bt,
                                          refresh, args.n_meas, args.batch,
                                          n_boot=args.n_boot)
        print(f'  NE   ESS={res_ne["ESS_frac"]:.4f}  '
              f'varW={res_ne["W_var"]:.3f}+/-{res_ne["W_var_err"]:.3f}  '
              f'({time.time()-tt:.0f}s)', flush=True)

        tt = time.time()
        res_snf, pool = snf_observables(flow_snf, pool, action, b0, bt,
                                            refresh, args.n_meas, args.batch,
                                            n_boot=args.n_boot)
        print(f'  SNF  ESS={res_snf["ESS_frac"]:.4f}  '
              f'varW={res_snf["W_var"]:.3f}+/-{res_snf["W_var_err"]:.3f}  '
              f'({time.time()-tt:.0f}s)', flush=True)
        pool_cache[b0] = pool

        # Wolff reference @ bt (cache: 1 per beta_tar)
        if bt not in wolff_cache:
            print(f'  Wolff ref @ beta_tar={bt:.3f} '
                  f'(pool={args.wolff_pool}, n_meas={args.wolff_n_meas}) ...',
                  flush=True)
            tt = time.time()
            wolff_cache[bt] = wolff_reference(L, bt, 1.0, device, dtype,
                                                pool=args.wolff_pool,
                                                n_meas=args.wolff_n_meas,
                                                n_boot=args.n_boot)
            print(f'    Wolff done in {time.time()-tt:.0f}s, '
                  f'N={wolff_cache[bt]["N_samples"]}', flush=True)
        ref = wolff_cache[bt]

        # Pulls
        pulls = {}
        for k in ['energy', 'mag', 'chi', 'cv', 'vortex']:
            pulls['pull_ne_' + k] = pull(res_ne[k], res_ne[k + '_err'],
                                         ref[k], ref[k + '_err'])
            pulls['pull_snf_' + k] = pull(res_snf[k], res_snf[k + '_err'],
                                          ref[k], ref[k + '_err'])

        out['cells'][cell_key] = {
            'L': L, 'beta_tar': bt, 'gap': gap, 'beta0': b0,
            'ckpt': ckpt,
            'NE': res_ne,
            'SNF': res_snf,
            'wolff_ref': ref,
            **pulls,
        }
        # incremental save
        with open(args.out, 'w') as f:
            json.dump(out, f, indent=2)
        print(f'  -> saved {args.out} ({len(out["cells"])} cells, '
              f'elapsed {(time.time()-t_start)/60:.1f} min)')

    print(f'\nDONE: L={L}, total elapsed {(time.time()-t_start)/60:.1f} min')
    print(f'output: {args.out}')


if __name__ == '__main__':
    main()
