#!/usr/bin/env python3
"""High-statistics precise BKT exponent (eta) determination, SNF vs NE-MCMC.

For each L at beta = beta_BKT = 1.12 we generate N_CONFIGS configurations with
BOTH samplers (one-shot Jarzynski reweighting):
  * SNF  : trained multi-shell O(2) flow (ckpt at beta_tar=1.12),
  * NE   : non-equilibrium MCMC baseline (same annealing schedule, no smearing).
We SAVE the configurations (theta as float16) plus the float32 observable/work
series, then estimate chi(L) and <|m|>(L) with block-bootstrap errors and fit
  chi    ~ L^{2-eta}        (-> eta_chi)
  <|m|>  ~ L^{-eta/2}       (-> eta_mag)
by weighted least squares, separately for SNF and NE.

Outputs:
  configs_eta/L{L}_{snf,ne}_b1.12.npz   (theta_f16, W, M, E, vortex, meta)
  eta_fixed_bkt.json                    (chi(L), |m|(L) +/- err, eta fits)
"""
import argparse, math, os, time, json
import numpy as np
import torch

from snf_xy.physics import XYAction, magnetization, internal_energy_total, vortex_density
from snf_xy.mc_local import init_update_local, local_thermalize, local_sweep
from snf_xy.montecarlo import checkerboard_masks
from snf_xy import flow as fw
from diag_paired import load_flow_from_ckpt


@torch.no_grad()
def generate(flow, pool0, action, b0, refresh, n_configs, batch, device, dtype,
             save_theta=True):
    """Annealed generation: returns theta(float16, optional), W, M, E, vortex."""
    n_pass = (n_configs + batch - 1) // batch
    N = n_pass * batch
    L = pool0.shape[1]
    th = np.empty((N, L, L), np.float16) if save_theta else None
    W = np.empty(N, np.float64); M = np.empty(N, np.float64)
    E = np.empty(N, np.float64); Vx = np.empty(N, np.float64)
    pool = pool0.clone()
    t0 = time.time()
    for p in range(n_pass):
        pool = refresh(pool, b0)
        idx = torch.randint(0, pool.shape[0], (batch,), device=device)
        x = pool[idx]; s0 = action(x, b0)
        xo, w, *_ = flow(x, s0)
        sl = slice(p * batch, (p + 1) * batch)
        W[sl] = w.detach().cpu().numpy()
        M[sl] = magnetization(xo).cpu().numpy()
        E[sl] = internal_energy_total(xo).cpu().numpy()
        Vx[sl] = vortex_density(xo).cpu().numpy()
        if save_theta:
            th[sl] = xo.detach().to(torch.float16).cpu().numpy()
    return th, W, M, E, Vx, n_pass, time.time() - t0


def reweighted_scalars(M, E, Vx, W, beta, V):
    """Self-normalized reweighted observables from work W (logw = -W)."""
    logw = -W
    w = np.exp(logw - logw.max()); w = w / w.sum()
    ess = 1.0 / np.sum(w * w) / len(w)
    mag = float(np.sum(w * M))
    chi = float(beta * V * (np.sum(w * M * M) - np.sum(w * M) ** 2))
    en = float(np.sum(w * E)) / V
    cv = float(beta ** 2 / V * (np.sum(w * E * E) - np.sum(w * E) ** 2))
    vor = float(np.sum(w * Vx))
    return dict(mag=mag, chi=chi, energy=en, cv=cv, vortex=vor, ess_frac=ess)


def block_bootstrap(M, E, Vx, W, beta, V, n_boot=400, n_block=64, rng=None):
    """Block-bootstrap over passes (rows) -> errors that respect residual
    inter-pass correlation. M,E,... are flat (N,); reshape into n_block blocks."""
    rng = rng or np.random.default_rng(0)
    N = len(W); bs = N // n_block
    Mb = M[:bs * n_block].reshape(n_block, bs)
    Eb = E[:bs * n_block].reshape(n_block, bs)
    Vb = Vx[:bs * n_block].reshape(n_block, bs)
    Wb = W[:bs * n_block].reshape(n_block, bs)
    keys = ['mag', 'chi', 'energy', 'cv', 'vortex']
    boot = {k: [] for k in keys}
    for _ in range(n_boot):
        sel = rng.integers(0, n_block, n_block)
        r = reweighted_scalars(Mb[sel].ravel(), Eb[sel].ravel(),
                               Vb[sel].ravel(), Wb[sel].ravel(), beta, V)
        for k in keys:
            boot[k].append(r[k])
    return {k: float(np.std(boot[k])) for k in keys}


def fit_eta(Ls, y, yerr, mode):
    """mode='chi': y~L^{2-eta} -> eta=2-slope; mode='mag': y~L^{-eta/2} -> eta=-2*slope.
    Weighted least squares on log y. Returns eta, eta_err (from slope cov)."""
    L = np.asarray(Ls, float); y = np.asarray(y); ye = np.asarray(yerr)
    lnL = np.log(L); lny = np.log(y); w = (y / np.maximum(ye, 1e-30)) ** 2
    A = np.vstack([lnL, np.ones_like(lnL)]).T
    Wm = np.diag(w)
    cov = np.linalg.inv(A.T @ Wm @ A)
    coef = cov @ (A.T @ Wm @ lny)
    slope, slope_err = coef[0], math.sqrt(cov[0, 0])
    if mode == 'chi':
        return 2.0 - slope, slope_err
    return -2.0 * slope, 2.0 * slope_err


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--Ls', default='16,32,64,128')
    ap.add_argument('--beta', type=float, default=1.12)
    ap.add_argument('--gap', type=float, default=0.10)
    ap.add_argument('--n_step', type=int, default=64)
    ap.add_argument('--smearing_steps', type=int, default=2)
    ap.add_argument('--n_or', type=int, default=2)
    ap.add_argument('--batch', type=int, default=512)
    ap.add_argument('--pool', type=int, default=1024)
    ap.add_argument('--n_configs', type=int, default=100000)
    ap.add_argument('--rho_max', type=float, default=0.24)
    ap.add_argument('--shells', default='NN1,NN4')
    ap.add_argument('--ckpt_tmpl',
                    default='ckpts_matrix_L{L}/snf_O2_L{L}_bt{bt:.3f}_g{gap:.3f}.pt')
    ap.add_argument('--save_dir', default='configs_eta')
    ap.add_argument('--out', default='eta_fixed_bkt.json')
    ap.add_argument('--seed', type=int, default=20260628)
    ap.add_argument('--device', default='cuda')
    args = ap.parse_args()

    dtype = torch.float32; torch.set_default_dtype(dtype)
    device = args.device if torch.cuda.is_available() else 'cpu'
    os.makedirs(args.save_dir, exist_ok=True)
    action = XYAction(2)

    results = {}
    if os.path.exists(args.out):
        try:
            results = json.load(open(args.out))
        except Exception:
            results = {}

    for L in [int(x) for x in args.Ls.split(',')]:
        torch.manual_seed(args.seed + L)
        b0 = args.beta - args.gap; V = L * L
        delta0 = min(math.pi, 2.0 / max(b0, 0.2))
        masks = checkerboard_masks(L, L, device, dtype)
        pool0 = local_thermalize(args.pool, L, b0, 1.0, device, dtype,
                                 n_therm=max(1000, 40 * L), n_or=2)
        refresh = lambda pl, b: local_sweep(pl, b, 1.0, delta0, masks, n_or=1)
        betas = torch.linspace(b0 + args.gap / args.n_step, args.beta,
                               args.n_step, device=device, dtype=dtype)
        update = init_update_local(L, L, device, dtype, n_or=args.n_or)

        # SNF ckpt at beta_tar=beta (gap 0.10 for L>=32; L16 only has g0.40)
        gap_use = args.gap
        ckpt = args.ckpt_tmpl.format(L=L, bt=args.beta, gap=gap_use)
        if not os.path.exists(ckpt):
            ckpt = args.ckpt_tmpl.format(L=L, bt=args.beta, gap=0.40)
        flow_snf = load_flow_from_ckpt(ckpt, action, betas, update, device, dtype)
        flow_ne = fw.make_NED(betas, action, update, device)
        print(f"L={L}: SNF ckpt {ckpt}", flush=True)

        L_res = {'L': L, 'beta': args.beta, 'V': V}
        for name, flow in [('snf', flow_snf), ('ne', flow_ne)]:
            f_npz = os.path.join(args.save_dir, f'L{L}_{name}_b{args.beta:.2f}.npz')
            if os.path.exists(f_npz):
                d = np.load(f_npz)
                W, M, E, Vx = d['W'], d['M'], d['E'], d['vortex']
                print(f"  {name}: loaded existing {f_npz} (N={len(W)})", flush=True)
            else:
                th, W, M, E, Vx, npass, dt = generate(
                    flow, pool0, action, b0, refresh, args.n_configs, args.batch,
                    device, dtype, save_theta=True)
                np.savez_compressed(f_npz, theta_f16=th, W=W, M=M, E=E, vortex=Vx,
                                    L=L, beta=args.beta, n_pass=npass, batch=args.batch)
                print(f"  {name}: generated N={len(W)} in {dt:.0f}s -> {f_npz} "
                      f"({os.path.getsize(f_npz)/1e9:.2f}GB)", flush=True)
            central = reweighted_scalars(M, E, Vx, W, args.beta, V)
            errs = block_bootstrap(M, E, Vx, W, args.beta, V)
            L_res[name] = {**central, **{k + '_err': errs[k] for k in errs},
                           'N': int(len(W))}
            print(f"    {name}: chi={central['chi']:.4f}+/-{errs['chi']:.4f}  "
                  f"|m|={central['mag']:.5f}+/-{errs['mag']:.5f}  "
                  f"ess={central['ess_frac']:.3f}", flush=True)
        results[str(L)] = L_res
        json.dump(results, open(args.out, 'w'), indent=2)

    # ---- eta fits (after all L) ----
    Ls = sorted(int(k) for k in results if str(k).isdigit())
    fit_out = {}
    for name in ['snf', 'ne']:
        if not all(name in results[str(L)] for L in Ls):
            continue
        chi = [results[str(L)][name]['chi'] for L in Ls]
        chie = [results[str(L)][name]['chi_err'] for L in Ls]
        mag = [results[str(L)][name]['mag'] for L in Ls]
        mage = [results[str(L)][name]['mag_err'] for L in Ls]
        eta_chi, eta_chi_e = fit_eta(Ls, chi, chie, 'chi')
        eta_mag, eta_mag_e = fit_eta(Ls, mag, mage, 'mag')
        fit_out[name] = {'eta_chi': eta_chi, 'eta_chi_err': eta_chi_e,
                         'eta_mag': eta_mag, 'eta_mag_err': eta_mag_e}
        print(f"[{name}] eta_chi={eta_chi:.3f}+/-{eta_chi_e:.3f}  "
              f"eta_mag={eta_mag:.3f}+/-{eta_mag_e:.3f}  (BKT: 0.25)", flush=True)
    results['_eta_fits'] = fit_out
    json.dump(results, open(args.out, 'w'), indent=2)
    print('saved ->', args.out, flush=True)


if __name__ == '__main__':
    main()
