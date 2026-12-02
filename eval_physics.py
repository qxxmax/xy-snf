#!/usr/bin/env python3
"""Physical observable evaluation of a trained SNF using LARGE sample size
(2000+) and bootstrap error bars; comparison against a long Wolff reference
at the target beta.

Observables (intensive, per V where extensive in V):
  E/V          : energy density
  |m|          : magnetization
  chi  = beta V (<M^2> - <|M|>^2)
  Cv   = beta^2 (<E^2> - <E>^2) / V
  rho_v        : vortex density

For each cell we report:
  * ESS_frac (from reweight)
  * var(W), <W>
  * Each observable: reweighted SNF estimate +/- bootstrap, Wolff reference
    +/- bootstrap, pull = |snf - ref|/sqrt(snf_err^2 + ref_err^2)

This is what gets quoted in the paper.
"""
import argparse, json, math, os, time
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


def _wmean(w, x): return float((w * x).sum())


def _combine_obs(raw, logw, beta, V, idx=None):
    if idx is not None:
        lw = logw[idx]; r = {k: v[idx] for k, v in raw.items()}
    else:
        lw = logw; r = raw
    lw = lw - lw.max()
    w = np.exp(lw); w = w / w.sum()
    M = r['_M']; E = r['_E']
    return {
        'energy': _wmean(w, r['energy']),
        'mag': _wmean(w, r['mag']),
        'vortex': _wmean(w, r['vortex']),
        'chi': beta * V * (_wmean(w, M * M) - _wmean(w, M) ** 2),
        'cv': beta ** 2 / V * (_wmean(w, E * E) - _wmean(w, E) ** 2),
    }


@torch.no_grad()
def snf_observables(flow, prior_pool, action, beta0, beta_tar, refresh, n_meas,
                     batch, refresh_every=4, n_boot=200, J=1.0):
    works = []
    raw = {'energy': [], 'mag': [], 'vortex': [], '_M': [], '_E': []}
    pool = prior_pool
    V = pool.shape[1] * pool.shape[2]
    for i in range(n_meas):
        if i % refresh_every == 0:
            pool = refresh(pool, beta0)
        idx = torch.randint(0, pool.shape[0], (batch,), device=pool.device)
        x = pool[idx]
        s0 = action(x, beta0)
        xo, w, *_ = flow(x, s0)
        works.append(w.detach().cpu().numpy())
        raw['energy'].append(energy_density(xo, J).cpu().numpy())
        raw['mag'].append(magnetization(xo).cpu().numpy())
        raw['vortex'].append(vortex_density(xo).cpu().numpy())
        raw['_M'].append(magnetization(xo).cpu().numpy())
        raw['_E'].append(internal_energy_total(xo, J).cpu().numpy())
    W = np.concatenate(works)
    raw = {k: np.concatenate(v) for k, v in raw.items()}
    N = W.size
    logw = -W
    lw = logw - logw.max(); we = np.exp(lw); we /= we.sum()
    ess = float((we.sum() ** 2) / (we ** 2).sum() / N)
    central = _combine_obs(raw, logw, beta_tar, V)
    # Bootstrap physical observables AND var(W), <W>
    boot = {k: [] for k in central}
    boot_Wmean = []
    boot_Wvar = []
    for _ in range(n_boot):
        bi = np.random.randint(0, N, N)
        b = _combine_obs(raw, logw, beta_tar, V, idx=bi)
        for k in b: boot[k].append(b[k])
        Wb = W[bi]
        boot_Wmean.append(float(Wb.mean()))
        boot_Wvar.append(float(Wb.var()))
    errs = {k: float(np.std(boot[k])) for k in boot}
    return {
        'N_samples': int(N), 'W_mean': float(W.mean()),
        'W_mean_err': float(np.std(boot_Wmean)),
        'W_var': float(W.var()),
        'W_var_err': float(np.std(boot_Wvar)),
        'ESS_frac': ess,
        **central, **{k + '_err': errs[k] for k in central},
    }, pool


@torch.no_grad()
def wolff_reference(L, beta, J, device, dtype, pool=512, n_therm=None,
                      n_meas=200, n_skip=2, n_boot=200):
    if n_therm is None:
        # Wolff has effectively no critical slowing down for XY (z<0.3); the
        # cluster sampler thermalizes very quickly.  Use a moderate budget
        # that scales mildly with L to be safe near beta_c.
        n_therm = max(500, 6 * L)
    theta = wolff_thermalize(pool, L, beta, J, device, dtype, n_therm=n_therm)
    V = L * L
    raw = {'energy': [], 'mag': [], 'vortex': [], '_M': [], '_E': []}
    for _ in range(n_meas):
        for _ in range(n_skip):
            theta = wolff_sweep(theta, beta, J)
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
    return {'N_samples': int(N),
              **central, **{k + '_err': errs[k] for k in central}}


@torch.no_grad()
def local_reference_inline(L, beta, J, device, dtype, pool=1024, n_therm=None,
                            n_meas=300, n_skip=2, n_boot=200, n_or=2):
    """Annealed local Metropolis+overrelaxation reference (reliable at all L,
    unlike single-cluster Wolff which fails to thermalize the ordered phase at
    large L). Same observable/bootstrap pipeline as wolff_reference."""
    if n_therm is None:
        n_therm = max(800, 30 * L)
    delta = min(math.pi, 2.0 / max(beta, 0.2))
    masks = checkerboard_masks(L, L, device, dtype)
    theta = local_thermalize(pool, L, beta, J, device, dtype, n_therm=n_therm, n_or=n_or)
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
        for k in b:
            boot[k].append(b[k])
    errs = {k: float(np.std(boot[k])) for k in boot}
    return {'N_samples': int(N), **central, **{k + '_err': errs[k] for k in central}}


def load_flow_from_ckpt(ckpt_path, action, betas, update, device, dtype):
    """Reconstruct a Flow from a saved ckpt (handles both NN1 and O2)."""
    sd = torch.load(ckpt_path, map_location=device, weights_only=False)
    L = sd['L']
    ms = sd['smearing_steps']
    rho_max = sd.get('rho_max', 0.24)
    method = sd.get('method', 'O2')
    if method == 'O2':
        shells = tuple(sd['shells'].split(','))
        def sf():
            return XYStoutSmearingO2(L, L, 2, device, dtype,
                                       smearing_steps=ms,
                                       shells=shells,
                                       rho_max_total=rho_max)
    else:
        def sf():
            return XYStoutSmearing(L, L, 2, device, dtype,
                                      smearing_steps=ms,
                                      rho_max=rho_max)
    flow = fw.make_SNF(betas, action, update, sf, device)
    flow.load_state_dict(sd['flow_state'])
    return flow, sd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--device', type=str, default='cuda')
    ap.add_argument('--ckpt', type=str, required=True)
    ap.add_argument('--L', type=int, required=True)
    ap.add_argument('--beta0', type=float, required=True)
    ap.add_argument('--beta_tar', type=float, required=True)
    ap.add_argument('--n_step', type=int, default=64)
    ap.add_argument('--smearing_steps', type=int, default=2)
    ap.add_argument('--n_or', type=int, default=2)
    ap.add_argument('--batch', type=int, default=64)
    ap.add_argument('--pool', type=int, default=256)
    ap.add_argument('--n_meas', type=int, default=40,
                    help='measurement passes; total samples = n_meas * batch')
    ap.add_argument('--wolff_pool', type=int, default=512)
    ap.add_argument('--wolff_n_meas', type=int, default=200)
    ap.add_argument('--ref_kind', type=str, default='wolff',
                    choices=['wolff', 'local'],
                    help='reference sampler: single-cluster Wolff (reliable for '
                         'L<=32) or annealed local Metro+OR (reliable for all L)')
    ap.add_argument('--ref_n_skip', type=int, default=2,
                    help='decorrelation sweeps between local-ref measurements '
                         '(use >=20 for reliable fluctuation observables at large L)')
    ap.add_argument('--ref_n_therm', type=int, default=0,
                    help='local-ref thermalization sweeps (0 = auto = max(800,30L))')
    ap.add_argument('--ref_n_or', type=int, default=4,
                    help='overrelaxation sub-sweeps per local-ref sweep; raises the '
                         'microcanonical decorrelation rate (use >=8 in the ordered '
                         'phase at large L to suppress chi overestimation)')
    ap.add_argument('--out', type=str, default=None)
    args = ap.parse_args()

    dtype = torch.float32; torch.set_default_dtype(dtype)
    device = args.device if torch.cuda.is_available() else 'cpu'
    L, b0, bt = args.L, args.beta0, args.beta_tar
    action = XYAction(2)
    update = init_update_local(L, L, device, dtype, n_or=args.n_or)
    masks = checkerboard_masks(L, L, device, dtype)
    delta0 = min(math.pi, 2.0 / max(b0, 0.2))

    print(f"\n=== Eval physics @ L={L}, beta {b0}->{bt}, target samples = "
          f"{args.n_meas * args.batch} ===\n")

    # Prior pool at beta0
    print("Thermalizing prior pool ...", flush=True); t0 = time.time()
    pool = local_thermalize(args.pool, L, b0, 1.0, device, dtype,
                              n_therm=max(800, 30 * L), n_or=2)
    refresh = lambda pl, b: local_sweep(pl, b, 1.0, delta0, masks, n_or=1)
    print(f"  ready in {time.time()-t0:.0f}s")
    betas = torch.linspace(b0 + (bt - b0) / args.n_step, bt, args.n_step,
                            device=device, dtype=dtype)

    # Load SNF
    flow_snf, sd = load_flow_from_ckpt(args.ckpt, action, betas, update,
                                          device, dtype)
    print(f"Loaded ckpt {args.ckpt}")
    print(f"  method={sd.get('method')}, shells={sd.get('shells')}")

    # NE-MCMC baseline
    flow_ne = fw.make_NED(betas, action, update, device)

    print("\nEval NE-MCMC ...", flush=True); t0 = time.time()
    res_ne, pool = snf_observables(flow_ne, pool, action, b0, bt,
                                       refresh, args.n_meas, args.batch)
    print(f"  ESS_frac={res_ne['ESS_frac']:.4f}  varW={res_ne['W_var']:.3f}  "
          f"N={res_ne['N_samples']}  ({time.time()-t0:.0f}s)")
    print(f"  E/V = {res_ne['energy']:.5f} +/- {res_ne['energy_err']:.5f}")
    print(f"  |m| = {res_ne['mag']:.5f} +/- {res_ne['mag_err']:.5f}")
    print(f"  chi = {res_ne['chi']:.4f} +/- {res_ne['chi_err']:.4f}")
    print(f"  Cv  = {res_ne['cv']:.4f} +/- {res_ne['cv_err']:.4f}")
    print(f"  rho_v = {res_ne['vortex']:.5f} +/- {res_ne['vortex_err']:.5f}")

    print("\nEval trained SNF ...", flush=True); t0 = time.time()
    res_snf, pool = snf_observables(flow_snf, pool, action, b0, bt,
                                        refresh, args.n_meas, args.batch)
    print(f"  ESS_frac={res_snf['ESS_frac']:.4f}  varW={res_snf['W_var']:.3f}  "
          f"N={res_snf['N_samples']}  ({time.time()-t0:.0f}s)")
    print(f"  E/V = {res_snf['energy']:.5f} +/- {res_snf['energy_err']:.5f}")
    print(f"  |m| = {res_snf['mag']:.5f} +/- {res_snf['mag_err']:.5f}")
    print(f"  chi = {res_snf['chi']:.4f} +/- {res_snf['chi_err']:.4f}")
    print(f"  Cv  = {res_snf['cv']:.4f} +/- {res_snf['cv_err']:.4f}")
    print(f"  rho_v = {res_snf['vortex']:.5f} +/- {res_snf['vortex_err']:.5f}")

    print(f"\n{args.ref_kind} reference @ beta_tar ...", flush=True); t0 = time.time()
    if args.ref_kind == 'local':
        ref = local_reference_inline(L, bt, 1.0, device, dtype,
                                      pool=args.wolff_pool, n_meas=args.wolff_n_meas,
                                      n_skip=args.ref_n_skip, n_or=args.ref_n_or,
                                      n_therm=(args.ref_n_therm or None))
    else:
        ref = wolff_reference(L, bt, 1.0, device, dtype,
                              pool=args.wolff_pool, n_meas=args.wolff_n_meas)
    print(f"  {args.ref_kind} ref N={ref['N_samples']}  ({time.time()-t0:.0f}s)")
    print(f"  E/V = {ref['energy']:.5f} +/- {ref['energy_err']:.5f}")
    print(f"  |m| = {ref['mag']:.5f} +/- {ref['mag_err']:.5f}")
    print(f"  chi = {ref['chi']:.4f} +/- {ref['chi_err']:.4f}")
    print(f"  Cv  = {ref['cv']:.4f} +/- {ref['cv_err']:.4f}")
    print(f"  rho_v = {ref['vortex']:.5f} +/- {ref['vortex_err']:.5f}")

    # Pull
    def pull(a, ae, b, be):
        s = math.sqrt(ae ** 2 + be ** 2 + 1e-30)
        return abs(a - b) / s
    print("\n=== Pull vs Wolff (sigma) ===")
    print(f"{'obs':<8s}{'NE-MCMC':>12s}{'SNF':>12s}")
    for k in ['energy', 'mag', 'chi', 'cv', 'vortex']:
        p_ne = pull(res_ne[k], res_ne[k + '_err'], ref[k], ref[k + '_err'])
        p_snf = pull(res_snf[k], res_snf[k + '_err'], ref[k], ref[k + '_err'])
        print(f"{k:<8s}{p_ne:>12.2f}{p_snf:>12.2f}")

    out_path = args.out or args.ckpt.replace('.pt', '_physics.json')
    out_data = {'L': L, 'beta0': b0, 'beta_tar': bt, 'n_step': args.n_step,
                  'ckpt': args.ckpt, 'n_meas': args.n_meas, 'batch': args.batch,
                  'ref_kind': args.ref_kind,
                  'NE': res_ne, 'SNF': res_snf, 'wolff_ref': ref}
    with open(out_path, 'w') as f:
        json.dump(out_data, f, indent=2)
    print(f"\nsaved -> {out_path}")


if __name__ == '__main__':
    main()
