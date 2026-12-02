#!/usr/bin/env python3
"""Recompute the L=128 physical-observable reference using a high-statistics
local Metropolis + overrelaxation chain instead of single-cluster Wolff.

Single-cluster Wolff is prohibitively slow at L=128 and, with a limited
thermalization budget, fails to order from a random start.  Local Metro+OR
is GPU-batched, orders reliably (it is the same kernel that thermalizes the
SNF prior pool, which gives the correct ordered-phase results), and is
unbiased up to autocorrelation.  We thermalize many independent chains and
measure decorrelated configurations, then bootstrap.

Patches wolff_ref (renamed conceptually to a local reference) and recomputes
the pulls in eval_physics_L128.json.
"""
import json, math, os, time
import numpy as np
import torch

from snf_xy.physics import (magnetization, energy_density,
                              internal_energy_total, vortex_density)
from snf_xy.mc_local import init_update_local, local_thermalize, local_sweep
from snf_xy.montecarlo import checkerboard_masks
from eval_physics import _combine_obs

HERE = os.path.dirname(os.path.abspath(__file__))


@torch.no_grad()
def local_reference(L, beta, J, device, dtype, batch=512, n_therm=None,
                     n_meas=16, n_skip=20, n_or=2, n_boot=400):
    if n_therm is None:
        n_therm = max(4000, 40 * L)
    masks = checkerboard_masks(L, L, device, dtype)
    delta = min(math.pi, 2.0 / max(beta, 0.2))
    # thermalize many independent chains from random start
    theta = local_thermalize(batch, L, beta, J, device, dtype,
                              n_therm=n_therm, n_or=n_or)
    V = L * L
    raw = {'energy': [], 'mag': [], 'vortex': [], '_M': [], '_E': []}
    for _ in range(n_meas):
        for _ in range(n_skip):
            theta = local_sweep(theta, beta, J, delta, masks, n_or=n_or)
        raw['energy'].append(energy_density(theta, J).cpu().numpy())
        raw['mag'].append(magnetization(theta).cpu().numpy())
        raw['vortex'].append(vortex_density(theta).cpu().numpy())
        raw['_M'].append(magnetization(theta).cpu().numpy())
        raw['_E'].append(internal_energy_total(theta, J).cpu().numpy())
    raw = {k: np.concatenate(v) for k, v in raw.items()}
    N = raw['_M'].size
    logw = np.zeros(N)
    central = _combine_obs(raw, logw, beta, V)
    boot = {k: [] for k in central}
    for _ in range(n_boot):
        bi = np.random.randint(0, N, N)
        b = _combine_obs(raw, logw, beta, V, idx=bi)
        for k in b: boot[k].append(b[k])
    errs = {k: float(np.std(boot[k])) for k in boot}
    return {'N_samples': int(N), 'reference_kernel': 'local Metropolis+OR',
            **central, **{k + '_err': errs[k] for k in central}}


def pull(a, ae, b, be):
    return abs(a - b) / math.sqrt(ae * ae + be * be + 1e-30)


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument('--L', type=int, default=128)
    args = ap.parse_args()
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    dtype = torch.float32; torch.set_default_dtype(dtype)
    L = args.L
    fp = os.path.join(HERE, f'eval_physics_L{L}.json')
    d = json.load(open(fp))

    # distinct beta_tar
    bts = sorted({c['beta_tar'] for c in d['cells'].values()})
    ref_cache = {}
    for bt in bts:
        print(f'local reference @ L=128, beta_tar={bt:.3f} ...', flush=True)
        t0 = time.time()
        ref_cache[bt] = local_reference(L, bt, 1.0, device, dtype)
        r = ref_cache[bt]
        print(f'  done {time.time()-t0:.0f}s  N={r["N_samples"]}  '
              f'E/V={r["energy"]:.4f} |m|={r["mag"]:.4f} '
              f'chi={r["chi"]:.3f} vortex={r["vortex"]:.5f}', flush=True)

    # patch cells
    for k, c in d['cells'].items():
        bt = c['beta_tar']
        ref = ref_cache[bt]
        c['wolff_ref'] = ref            # keep key name for downstream scripts
        for ob in ['energy', 'mag', 'chi', 'cv', 'vortex']:
            c[f'pull_ne_{ob}'] = pull(c['NE'][ob], c['NE'][ob + '_err'],
                                       ref[ob], ref[ob + '_err'])
            c[f'pull_snf_{ob}'] = pull(c['SNF'][ob], c['SNF'][ob + '_err'],
                                        ref[ob], ref[ob + '_err'])
    d['reference_note'] = (f'L={L} reference uses high-statistics annealed '
                           'local Metropolis+overrelaxation (single-cluster '
                           'Wolff under-thermalizes / is prohibitively slow at '
                           'this size); see fix_l128_reference.py')
    with open(fp, 'w') as f:
        json.dump(d, f, indent=2)
    print(f'\npatched -> {fp}')


if __name__ == '__main__':
    main()
