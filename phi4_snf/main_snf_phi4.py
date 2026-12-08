#!/usr/bin/env python3
"""
SNF for 2D phi^4: train an SNF that flows from kappa0 (broken-symmetry side,
e.g. 0.24 high m) through to kappa_target across the critical region
(kappa_c ~ 0.27 for lambda=0.022 in 2D).

Goal: compare ESS gain (SNF vs NE-MCMC) for phi^4 vs the same comparison for
XY -- to test the hypothesis that smearing is a stronger lever for scalar
fields than for compact U(1) angles.

Pipeline:
  prior: HMC pool thermalized at kappa0
  flow : alternating [Phi4Smearing] + [NED layer using HMC kernel] x n_step
  work : W = S(kappa_target) - S(kappa0) - sum Q - sum logJ
  train: minimize <W>
  eval : reweight observables (m, <phi^2>, susceptibility, action density)
"""
import argparse, json, math, time, os
import numpy as np
import torch

from snf_phi4.physics import Phi4Action, magnetization, magnetization_abs, \
    phi_squared_mean, energy_density
from snf_phi4.hmc import hmc_step, hmc_thermalize, init_hmc_kernel
from snf_phi4.smearing import Phi4Smearing
from snf_phi4.flow import make_NED_phi4, make_SNF_phi4


def measure_with_weights(phi, logw, kappa, lam=0.022):
    V = phi.shape[1] * phi.shape[2]
    lw = logw - logw.max()
    w = torch.exp(lw); w = w / w.sum()
    m_signed = magnetization(phi)
    m_abs = magnetization_abs(phi)
    e = energy_density(phi, kappa, lam=lam)
    p2 = phi_squared_mean(phi)
    out = {
        'mag_signed': (w * m_signed).sum().item(),
        'mag_abs': (w * m_abs).sum().item(),
        'phi2': (w * p2).sum().item(),
        'energy': (w * e).sum().item(),
        # connected susceptibility built from |m| (works in both symmetric and
        # broken phase, intensive per site -> divide by V here, multiply by V
        # via the V factor to give chi_intensive = V * Var(|m|)/V = ... wait,
        # standard definition: chi = V * (<m^2> - <m>^2) gives extensive in V
        # for symmetric phase (<m> -> 0, <m^2> -> chi/V); to keep intensive we
        # use chi = V * Var(|m|).
        'chi_abs': (V * ((w * m_abs * m_abs).sum()
                          - (w * m_abs).sum() ** 2)).item(),
        # Binder cumulant U4 = 1 - <m^4>/(3<m^2>^2)
        'binder': (1.0 - (w * m_signed.pow(4)).sum().item() /
                   max((w * m_signed.pow(2)).sum().item() ** 2 * 3.0, 1e-30)),
    }
    return out


def evaluate(flow, prior_pool, action, kappa0, kappa_tar, nmeas, batch,
             refresh, refresh_every=4, n_boot=120):
    """Reweight-based observables + ESS over `nmeas` passes of `batch` size."""
    works, raw = [], {'mag_signed': [], 'mag_abs': [], 'phi2': [],
                       'energy': [], '_m4': [], '_m2': []}
    pool = prior_pool
    for i in range(nmeas):
        if i % refresh_every == 0:
            with torch.no_grad():
                pool = refresh(pool, kappa0)
        idx = torch.randint(0, pool.shape[0], (batch,), device=pool.device)
        x = pool[idx]
        s0 = action(x, kappa0)
        xo, w, st, q, lj = flow(x, s0)
        works.append(w)
        ms = magnetization(xo); ma = magnetization_abs(xo)
        raw['mag_signed'].append(ms); raw['mag_abs'].append(ma)
        raw['phi2'].append(phi_squared_mean(xo))
        raw['energy'].append(energy_density(xo, kappa_tar))
        raw['_m4'].append(ms.pow(4)); raw['_m2'].append(ms.pow(2))
    W = torch.cat(works)
    raw = {k: torch.cat(v) for k, v in raw.items()}
    N = W.numel()
    logw = -W
    lw = logw - logw.max()
    w = torch.exp(lw); w_norm = w / w.sum()
    ess = ((w.sum() ** 2) / (w * w).sum()).item()
    V = xo.shape[1] * xo.shape[2]

    def combine(idx=None):
        if idx is not None:
            lwl = (logw[idx] - logw[idx].max())
            wl = torch.exp(lwl); wl = wl / wl.sum()
            d = {k: v[idx] for k, v in raw.items()}
        else:
            wl = w_norm; d = raw
        ma2 = (wl * d['mag_abs'] * d['mag_abs']).sum()
        ma1 = (wl * d['mag_abs']).sum()
        m2 = (wl * d['_m2']).sum()
        m4 = (wl * d['_m4']).sum()
        return {
            'mag_signed': (wl * d['mag_signed']).sum().item(),
            'mag_abs': ma1.item(),
            'phi2': (wl * d['phi2']).sum().item(),
            'energy': (wl * d['energy']).sum().item(),
            'chi_abs': (V * (ma2 - ma1 * ma1)).item(),
            'binder': float(1.0 - m4.item() / max(3.0 * m2.item() ** 2, 1e-30)),
        }
    central = combine()
    boot = {k: [] for k in central}
    for _ in range(n_boot):
        idx = torch.randint(0, N, (N,), device=W.device)
        b = combine(idx)
        for k in b:
            boot[k].append(b[k])
    errs = {k: float(torch.tensor(boot[k]).std()) for k in boot}
    return {'ESS': ess, 'ESS_frac': ess / N, 'work_mean': W.mean().item(),
            'work_var': W.var().item(),
            **central, **{k + '_err': errs[k] for k in central}}, pool


def hmc_reference(L, kappa, device, dtype, pool=2048, n_therm=200, n_meas=100,
                   n_skip=2, n_leap=10, dt=0.1, lam=0.022, n_boot=200):
    """Direct HMC measurement (no reweighting)."""
    phi, acc = hmc_thermalize(pool, L, kappa, device, dtype, n_therm=n_therm,
                              n_leap=n_leap, dt=dt, lam=lam)
    V = L * L
    samples = {'mag_signed': [], 'mag_abs': [], 'phi2': [], 'energy': [],
               '_m4': [], '_m2': []}
    for _ in range(n_meas):
        for _ in range(n_skip):
            phi, _ = hmc_step(phi, kappa, n_leap=n_leap, dt=dt, lam=lam)
        ms = magnetization(phi); ma = magnetization_abs(phi)
        samples['mag_signed'].append(ms); samples['mag_abs'].append(ma)
        samples['phi2'].append(phi_squared_mean(phi))
        samples['energy'].append(energy_density(phi, kappa, lam=lam))
        samples['_m4'].append(ms.pow(4)); samples['_m2'].append(ms.pow(2))
    samples = {k: torch.cat(v) for k, v in samples.items()}
    N = samples['_m2'].numel()
    def stats(d, idx=None):
        if idx is not None:
            d = {k: v[idx] for k, v in d.items()}
        ma1 = d['mag_abs'].mean(); ma2 = (d['mag_abs'] ** 2).mean()
        m2 = d['_m2'].mean(); m4 = d['_m4'].mean()
        return {
            'mag_signed': float(d['mag_signed'].mean()),
            'mag_abs': float(ma1),
            'phi2': float(d['phi2'].mean()),
            'energy': float(d['energy'].mean()),
            'chi_abs': float(V * (ma2 - ma1 * ma1)),
            'binder': float(1.0 - m4 / max(3.0 * m2 ** 2, 1e-30)),
        }
    central = stats(samples)
    boot = {k: [] for k in central}
    for _ in range(n_boot):
        idx = torch.randint(0, N, (N,), device=phi.device)
        b = stats(samples, idx)
        for k in b:
            boot[k].append(b[k])
    errs = {k: float(torch.tensor(boot[k]).std()) for k in boot}
    out = {**central, **{k + '_err': errs[k] for k in central},
           'acc_rate': acc, 'n_meas': N}
    return out


def train(flow, prior_pool, action, kappa0, refresh, optimizer, scheduler,
           N_era, N_epoch, batch, refresh_every=4, log_every=20):
    history = {'loss': [], 'ESS': [], 'varW': []}
    pool = prior_pool
    t0 = time.time(); step = 0
    for era in range(N_era):
        for _ in range(N_epoch):
            if step % refresh_every == 0:
                with torch.no_grad():
                    pool = refresh(pool, kappa0)
            idx = torch.randint(0, pool.shape[0], (batch,), device=pool.device)
            x = pool[idx]
            s0 = action(x, kappa0).detach()
            optimizer.zero_grad()
            xo, w, st, q, lj = flow(x, s0)
            loss = w.mean()
            loss.backward()
            optimizer.step()
            if scheduler is not None:
                scheduler.step(loss.item())
            history['loss'].append(loss.item())
            _, ess = flow.compute_metrics(w)
            history['ESS'].append(ess.item())
            history['varW'].append(w.var().item())
            step += 1
        if era % log_every == 0 or era == N_era - 1:
            print(f"  [era {era:3d}/{N_era}] <W>={history['loss'][-1]:.3f} "
                  f"varW={history['varW'][-1]:.3f} ESS={history['ESS'][-1]:.4f} "
                  f"lr={optimizer.param_groups[0]['lr']:.1e} "
                  f"{time.time()-t0:.0f}s", flush=True)
    return history, pool


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--device', type=str, default='cuda')
    ap.add_argument('--dtype', type=str, default='float32')
    ap.add_argument('--L', type=int, default=16)
    ap.add_argument('--lam', type=float, default=0.022)
    ap.add_argument('--kappa0', type=float, default=0.24)
    ap.add_argument('--kappa_tar', type=float, default=0.30)
    ap.add_argument('--n_step', type=int, default=16)
    ap.add_argument('--smearing_steps', type=int, default=2)
    ap.add_argument('--n_leap', type=int, default=10)
    ap.add_argument('--dt', type=float, default=0.1)
    ap.add_argument('--batch', type=int, default=256)
    ap.add_argument('--pool', type=int, default=1024)
    ap.add_argument('--N_era', type=int, default=80)
    ap.add_argument('--N_epoch', type=int, default=6)
    ap.add_argument('--base_lr', type=float, default=4e-3)
    ap.add_argument('--nmeas', type=int, default=80)
    ap.add_argument('--out', type=str, default='phi4_snf_results.json')
    ap.add_argument('--ckpt_dir', type=str, default='ckpts_phi4')
    args = ap.parse_args()

    dtype = torch.float64 if args.dtype == 'float64' else torch.float32
    torch.set_default_dtype(dtype)
    device = args.device if torch.cuda.is_available() else 'cpu'
    os.makedirs(args.ckpt_dir, exist_ok=True)

    L = args.L; k0, kt = args.kappa0, args.kappa_tar
    action = Phi4Action(lam=args.lam)
    hmc_kernel = init_hmc_kernel(n_leap=args.n_leap, dt=args.dt, lam=args.lam)

    print(f"\n=== phi^4 SNF: L={L}, lam={args.lam}, kappa {k0}->{kt}, "
          f"n_step={args.n_step}, smearing_steps={args.smearing_steps} ===\n",
          flush=True)

    print(f"Reference HMC @ kappa_tar={kt}...", flush=True)
    t0 = time.time()
    ref = hmc_reference(L, kt, device, dtype, pool=2048, n_therm=300,
                         n_meas=120, n_leap=args.n_leap, dt=args.dt, lam=args.lam)
    print(f"  ready in {time.time()-t0:.0f}s. "
          f"|m|={ref['mag_abs']:.4f}+/-{ref['mag_abs_err']:.4f}  "
          f"<phi^2>={ref['phi2']:.4f}+/-{ref['phi2_err']:.4f}  "
          f"chi={ref['chi_abs']:.3f}+/-{ref['chi_abs_err']:.3f}  "
          f"U4={ref['binder']:.4f}+/-{ref['binder_err']:.4f}  "
          f"acc={ref['acc_rate']:.2f}\n", flush=True)

    print(f"Prior pool: HMC @ kappa0={k0}...", flush=True)
    t0 = time.time()
    phi0, acc0 = hmc_thermalize(args.pool, L, k0, device, dtype, n_therm=300,
                                 n_leap=args.n_leap, dt=args.dt, lam=args.lam)
    print(f"  ready in {time.time()-t0:.0f}s, acc={acc0:.3f}", flush=True)
    def refresh(pl, kappa):
        return hmc_kernel(pl, kappa)

    kappas = torch.linspace(k0 + (kt - k0) / args.n_step, kt, args.n_step,
                            device=device, dtype=dtype)

    # ---- NE-MCMC baseline ----
    print("Eval NE-MCMC (no smearing)...", flush=True)
    flow_ne = make_NED_phi4(kappas, action, hmc_kernel, device)
    t0 = time.time()
    res_ne, phi0 = evaluate(flow_ne, phi0, action, k0, kt, args.nmeas, args.batch,
                            refresh, refresh_every=4)
    print(f"  ESS_frac={res_ne['ESS_frac']:.4f}  varW={res_ne['work_var']:.3f}  "
          f"|m|={res_ne['mag_abs']:.4f}+/-{res_ne['mag_abs_err']:.4f}  "
          f"chi={res_ne['chi_abs']:.3f}+/-{res_ne['chi_abs_err']:.3f}  "
          f"({time.time()-t0:.0f}s)", flush=True)

    # ---- Trained SNF ----
    print("\nTraining SNF...", flush=True)
    def sf():
        return Phi4Smearing(L, device, dtype, smearing_steps=args.smearing_steps,
                            rho_init=0.01, a_init=0.0)
    flow_snf = make_SNF_phi4(kappas, action, hmc_kernel, sf, device)
    opt = torch.optim.Adam(flow_snf.parameters(), lr=args.base_lr)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, 'min', factor=0.85,
                                                       patience=40, min_lr=1e-5)
    _, phi0 = train(flow_snf, phi0, action, k0, refresh, opt, sched,
                    args.N_era, args.N_epoch, args.batch, refresh_every=4,
                    log_every=10)
    res_snf, phi0 = evaluate(flow_snf, phi0, action, k0, kt, args.nmeas,
                             args.batch, refresh, refresh_every=4)
    gain = res_snf['ESS_frac'] / max(res_ne['ESS_frac'], 1e-12)
    print(f"\nSNF: ESS_frac={res_snf['ESS_frac']:.4f}  varW={res_snf['work_var']:.3f}  "
          f"|m|={res_snf['mag_abs']:.4f}+/-{res_snf['mag_abs_err']:.4f}  "
          f"chi={res_snf['chi_abs']:.3f}+/-{res_snf['chi_abs_err']:.3f}  "
          f"  ESS gain x{gain:.2f}", flush=True)

    # Save weights + results
    torch.save({'flow_state': flow_snf.state_dict(),
                'kappas': kappas.cpu(), 'args': vars(args)},
               os.path.join(args.ckpt_dir, f'snf_phi4_L{L}_ns{args.n_step}.pt'))
    out_data = {'L': L, 'kappa0': k0, 'kappa_tar': kt,
                'n_step': args.n_step, 'smearing_steps': args.smearing_steps,
                'ref': ref, 'ne_mcmc': res_ne, 'snf': res_snf,
                'ess_gain': gain}
    with open(args.out, 'w') as f:
        json.dump(out_data, f, indent=2)
    print(f"\nsaved -> {args.out}", flush=True)

    # Quick pull table
    print("\n  obs           NE-MCMC          SNF           Reference (HMC)")
    for k in ['mag_abs', 'phi2', 'energy', 'chi_abs', 'binder']:
        ne_v, ne_e = res_ne[k], res_ne[k + '_err']
        snf_v, snf_e = res_snf[k], res_snf[k + '_err']
        ref_v, ref_e = ref[k], ref[k + '_err']
        print(f"  {k:<12s}  {ne_v:>8.4f}+/-{ne_e:<7.4f}  "
              f"{snf_v:>8.4f}+/-{snf_e:<7.4f}  {ref_v:>8.4f}+/-{ref_e:<7.4f}")


if __name__ == '__main__':
    main()
