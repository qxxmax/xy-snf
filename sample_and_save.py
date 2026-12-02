#!/usr/bin/env python3
"""Production sampler: load a trained SNF, sample forward (this is the WHOLE
method -- no Wolff needed), and save EVERYTHING for reproducibility:

  <outdir>/<tag>/
      configs.npy        generated spin angles theta, shape (N, L, L), float32
      works.npy          non-equilibrium work W per sample, shape (N,)
      logw.npy           importance log-weights = -W  (for reweighting)
      obs_raw.npz        per-config observables (energy, mag, vortex, M, E_tot)
      meta.json          method description + reweighted observables w/ errors
                         + ESS + how every number was computed

The reweighted estimator for any observable O is
      <O> = sum_k w_k O_k ,   w_k = softmax(-W_k) = exp(-W_k)/sum_j exp(-W_j)
and the effective sample size fraction is
      ESS_frac = (sum_k w_k)^2 / (N sum_k w_k^2) .

This is the only thing needed at production time: a forward pass + the cheap
reweighting above.  The Wolff reference used elsewhere is for VALIDATION only.
"""
import argparse, json, math, os, time
import numpy as np
import torch

from snf_xy.physics import (XYAction, magnetization, energy_density,
                              internal_energy_total, vortex_density)
from snf_xy.mc_local import init_update_local, local_thermalize, local_sweep
from snf_xy.montecarlo import checkerboard_masks
from snf_xy import flow as fw
from eval_physics import load_flow_from_ckpt, _combine_obs


@torch.no_grad()
def sample_and_collect(flow, prior_pool, action, beta0, refresh, n_meas,
                        batch, refresh_every=4, J=1.0, save_configs=True):
    works, configs = [], []
    raw = {'energy': [], 'mag': [], 'vortex': [], '_M': [], '_E': []}
    pool = prior_pool
    for i in range(n_meas):
        if i % refresh_every == 0:
            pool = refresh(pool, beta0)
        idx = torch.randint(0, pool.shape[0], (batch,), device=pool.device)
        x = pool[idx]
        s0 = action(x, beta0)
        xo, w, *_ = flow(x, s0)
        works.append(w.detach().cpu().numpy())
        if save_configs:
            configs.append(xo.detach().cpu().numpy().astype(np.float32))
        raw['energy'].append(energy_density(xo, J).cpu().numpy())
        raw['mag'].append(magnetization(xo).cpu().numpy())
        raw['vortex'].append(vortex_density(xo).cpu().numpy())
        raw['_M'].append(magnetization(xo).cpu().numpy())
        raw['_E'].append(internal_energy_total(xo, J).cpu().numpy())
    W = np.concatenate(works)
    raw = {k: np.concatenate(v) for k, v in raw.items()}
    cfg = np.concatenate(configs) if save_configs else None
    return W, raw, cfg, pool


def reweight_summary(W, raw, beta_tar, V, n_boot=400):
    N = W.size
    logw = -W
    lw = logw - logw.max(); we = np.exp(lw); we /= we.sum()
    ess = float((we.sum() ** 2) / (we ** 2).sum() / N)
    central = _combine_obs(raw, logw, beta_tar, V)
    boot = {k: [] for k in central}
    bW_mean, bW_var = [], []
    for _ in range(n_boot):
        bi = np.random.randint(0, N, N)
        b = _combine_obs(raw, logw, beta_tar, V, idx=bi)
        for k in b: boot[k].append(b[k])
        bW_mean.append(float(W[bi].mean())); bW_var.append(float(W[bi].var()))
    errs = {k: float(np.std(boot[k])) for k in boot}
    return {
        'N_samples': int(N),
        'ESS_frac': ess,
        'W_mean': float(W.mean()), 'W_mean_err': float(np.std(bW_mean)),
        'W_var': float(W.var()), 'W_var_err': float(np.std(bW_var)),
        **central, **{k + '_err': errs[k] for k in central},
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--device', type=str, default='cuda')
    ap.add_argument('--ckpt', type=str, required=True)
    ap.add_argument('--L', type=int, required=True)
    ap.add_argument('--beta0', type=float, required=True)
    ap.add_argument('--beta_tar', type=float, required=True)
    ap.add_argument('--n_step', type=int, default=64)
    ap.add_argument('--n_or', type=int, default=2)
    ap.add_argument('--batch', type=int, default=64)
    ap.add_argument('--pool', type=int, default=256)
    ap.add_argument('--n_meas', type=int, default=40,
                    help='total samples = n_meas * batch')
    ap.add_argument('--n_boot', type=int, default=400)
    ap.add_argument('--outdir', type=str, default='samples_saved')
    ap.add_argument('--tag', type=str, default=None)
    ap.add_argument('--no_configs', action='store_true',
                    help='skip saving raw configs (saves disk)')
    args = ap.parse_args()

    dtype = torch.float32; torch.set_default_dtype(dtype)
    device = args.device if torch.cuda.is_available() else 'cpu'
    L, b0, bt = args.L, args.beta0, args.beta_tar
    V = L * L
    tag = args.tag or f'L{L}_bt{bt:.3f}_g{bt-b0:.3f}'
    out = os.path.join(args.outdir, tag)
    os.makedirs(out, exist_ok=True)

    action = XYAction(2)
    update = init_update_local(L, L, device, dtype, n_or=args.n_or)
    masks = checkerboard_masks(L, L, device, dtype)
    delta0 = min(math.pi, 2.0 / max(b0, 0.2))

    print(f'sampling {args.n_meas*args.batch} configs @ L={L}, '
          f'beta {b0:.3f}->{bt:.3f}', flush=True)
    t0 = time.time()
    pool = local_thermalize(args.pool, L, b0, 1.0, device, dtype,
                              n_therm=max(800, 30 * L), n_or=2)
    refresh = lambda pl, b: local_sweep(pl, b, 1.0, delta0, masks, n_or=1)
    betas = torch.linspace(b0 + (bt - b0) / args.n_step, bt, args.n_step,
                            device=device, dtype=dtype)
    flow, sd = load_flow_from_ckpt(args.ckpt, action, betas, update,
                                     device, dtype)
    print(f'  loaded {args.ckpt}, method={sd.get("method")} '
          f'shells={sd.get("shells")}', flush=True)

    W, raw, cfg, pool = sample_and_collect(
        flow, pool, action, b0, refresh, args.n_meas, args.batch,
        save_configs=not args.no_configs)
    summ = reweight_summary(W, raw, bt, V, n_boot=args.n_boot)
    dt = time.time() - t0

    # ---- save everything ----
    np.save(os.path.join(out, 'works.npy'), W)
    np.save(os.path.join(out, 'logw.npy'), -W)
    np.savez_compressed(os.path.join(out, 'obs_raw.npz'),
                          energy=raw['energy'], mag=raw['mag'],
                          vortex=raw['vortex'], M=raw['_M'], E_tot=raw['_E'])
    if cfg is not None:
        np.save(os.path.join(out, 'configs.npy'), cfg)

    meta = {
        'tag': tag, 'ckpt': args.ckpt,
        'method': 'Stochastic Normalizing Flow (forward pass) + Jarzynski '
                  'reweighting; w_k = softmax(-W_k)',
        'smearing': sd.get('method'), 'shells': sd.get('shells'),
        'L': L, 'V': V, 'beta0': b0, 'beta_tar': bt, 'n_step': args.n_step,
        'n_or': args.n_or, 'batch': args.batch, 'pool': args.pool,
        'n_meas': args.n_meas, 'n_boot': args.n_boot,
        'sample_time_s': dt,
        'files': {
            'configs.npy': 'generated spin angles theta (N,L,L) float32'
                           if cfg is not None else 'NOT SAVED (--no_configs)',
            'works.npy': 'non-equilibrium work W per sample (N,)',
            'logw.npy': 'importance log-weights = -W (N,)',
            'obs_raw.npz': 'per-config observables: energy(dens), mag(|m|), '
                           'vortex(dens), M(=|m|), E_tot(total energy)',
        },
        'estimator': {
            'weights': 'w_k = exp(-W_k - max(-W)) normalised to sum 1',
            'mean': '<O> = sum_k w_k O_k',
            'chi': 'beta*V*(<M^2>_w - <|M|>_w^2)',
            'cv': 'beta^2/V*(<E_tot^2>_w - <E_tot>_w^2)',
            'ESS_frac': '(sum w)^2 / (N sum w^2)',
            'errors': f'{args.n_boot}x bootstrap over sample index',
        },
        'results': summ,
    }
    with open(os.path.join(out, 'meta.json'), 'w') as f:
        json.dump(meta, f, indent=2)

    print(f'\n=== saved -> {out} ({dt:.0f}s) ===')
    print(f'  N={summ["N_samples"]}  ESS_frac={summ["ESS_frac"]:.4f}  '
          f'var(W)={summ["W_var"]:.3f}')
    for k, lab in [('energy', 'E/V'), ('mag', '|m|'), ('chi', 'chi'),
                    ('cv', 'Cv'), ('vortex', 'rho_v')]:
        print(f'  {lab:6s} = {summ[k]:.5f} +/- {summ[k+"_err"]:.5f}')
    if cfg is not None:
        print(f'  configs.npy: {cfg.shape} ({cfg.nbytes/1e6:.1f} MB)')


if __name__ == '__main__':
    main()
