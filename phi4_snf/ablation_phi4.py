#!/usr/bin/env python3
"""
Comprehensive phi^4 component ablation, mirroring xy_snf/ablation_components.py.

Switches:
  P1) prior:         HMC pool   vs   SW-cluster + HMC pool (Wolff analogue)
  P2) NED kernel:    HMC only   vs   SW-cluster + HMC
  P3) anneal layer:  NE-MCMC (no smearing) vs trained SNF (with Phi4Smearing)
  P4) reweighting:   one-shot AIS vs SMC (incremental + resampling)

We collapse (P1, P2) into a single "kernel" switch (HMC / Cluster), because
the relevant question is whether the embedded cluster move is in the
machine.  That gives a 2x2x2 = 8 cell ablation.

For each cell we measure ESS_frac, time/pass, max pull vs HMC reference,
and SAVE the full forward work distribution for the cell to a .npz so we
can plot P_F(W) afterwards.

Also: saves a *single* SNF checkpoint per training run.
"""
import argparse, json, math, time, os
import numpy as np
import torch

from snf_phi4.physics import (Phi4Action, magnetization, magnetization_abs,
                                phi_squared_mean, energy_density)
from snf_phi4.hmc import hmc_step, hmc_thermalize, init_hmc_kernel
from snf_phi4.sw_cluster import (cluster_thermalize, cluster_hmc_sweep,
                                   init_cluster_kernel)
from snf_phi4.smearing import Phi4Smearing
from snf_phi4.flow import make_NED_phi4, make_SNF_phi4

OBS = ['mag_abs', 'phi2', 'energy', 'chi_abs', 'binder']


def measure_with_weights(phi, log_w, kappa, lam=0.022):
    V = phi.shape[1] * phi.shape[2]
    lw = log_w - log_w.max()
    w = torch.exp(lw); w = w / w.sum()
    ms = magnetization(phi); ma = magnetization_abs(phi)
    e = energy_density(phi, kappa, lam=lam)
    p2 = phi_squared_mean(phi)
    m1 = (w * ma).sum().item(); m2 = (w * ma * ma).sum().item()
    sm2 = (w * ms * ms).sum().item(); sm4 = (w * ms.pow(4)).sum().item()
    return {
        'mag_abs': m1,
        'phi2': (w * p2).sum().item(),
        'energy': (w * e).sum().item(),
        'chi_abs': V * (m2 - m1 ** 2),
        'binder': 1.0 - sm4 / max(3.0 * sm2 ** 2, 1e-30),
    }


@torch.no_grad()
def hmc_reference(L, kappa, device, dtype, pool=2048, n_therm=400, n_meas=200,
                   n_skip=2, lam=0.022, n_boot=200):
    phi, acc = hmc_thermalize(pool, L, kappa, device, dtype, n_therm=n_therm,
                              lam=lam)
    V = L * L
    sm, ms, sm2, sm4, p2s, en = [], [], [], [], [], []
    for _ in range(n_meas):
        for _ in range(n_skip):
            phi, _ = hmc_step(phi, kappa, lam=lam)
        ms.append(magnetization_abs(phi))
        sm.append(magnetization(phi))
        sm2.append(magnetization(phi).pow(2))
        sm4.append(magnetization(phi).pow(4))
        p2s.append(phi_squared_mean(phi))
        en.append(energy_density(phi, kappa, lam=lam))
    ms = torch.cat(ms); sm = torch.cat(sm); sm2 = torch.cat(sm2); sm4 = torch.cat(sm4)
    p2s = torch.cat(p2s); en = torch.cat(en); N = ms.numel()
    def stats(idx=None):
        if idx is None: idx = torch.arange(N, device=ms.device)
        m1 = ms[idx].mean(); m2 = (ms[idx] ** 2).mean()
        sm22 = sm2[idx].mean(); sm44 = sm4[idx].mean()
        return {
            'mag_abs': float(m1),
            'phi2': float(p2s[idx].mean()),
            'energy': float(en[idx].mean()),
            'chi_abs': float(V * (m2 - m1 ** 2)),
            'binder': float(1.0 - sm44 / max(3.0 * sm22 ** 2, 1e-30)),
        }
    central = stats()
    boot = {k: [] for k in central}
    for _ in range(n_boot):
        idx = torch.randint(0, N, (N,), device=ms.device)
        b = stats(idx)
        for k in b: boot[k].append(b[k])
    errs = {k: float(torch.tensor(boot[k]).std()) for k in boot}
    out = {**central, **{k + '_err': errs[k] for k in central},
           'acc_rate': acc, 'n_meas': N}
    return out


@torch.no_grad()
def smc_or_ais_pass(flow, pool, action, kappa0, kappa_tar, kappas, update,
                     batch, resample, ess_thresh=0.5, lam=0.022):
    """One pass.  If resample=True -> SMC; else one-shot AIS via the existing
    Flow.  Returns observables at kappa_tar + ESS_frac + work distribution
    (only for the one-shot AIS path; for SMC we return the per-block min ESS).
    """
    device = pool.device
    idx = torch.randint(0, pool.shape[0], (batch,), device=device)
    x = pool[idx].clone()
    if not resample:
        s0 = action(x, kappa0)
        xo, w, st, q, lj = flow(x, s0)
        log_w = -w
        out = measure_with_weights(xo, log_w, kappa_tar, lam=lam)
        out['ess_frac'] = float(((log_w.exp().sum() ** 2) / (log_w.exp() ** 2).sum())
                                 .item() / batch) if False else \
            float(((torch.exp(log_w - log_w.max()).sum() ** 2)
                    / (torch.exp(log_w - log_w.max()) ** 2).sum()).item() / batch)
        out['work_var'] = float(w.var().item())
        out['W'] = w.detach().cpu().numpy()  # store W
        return out
    # ---- SMC ----
    log_w = torch.zeros(batch, device=device, dtype=x.dtype)
    prev = kappa0
    ess_min = 1.0
    obs_acc = {}
    V = x.shape[1] * x.shape[2]
    for kl in kappas:
        kl = float(kl)
        log_w = log_w + (-(action(x, kl) - action(x, prev)))
        lw = log_w - log_w.max()
        w = torch.exp(lw); w = w / w.sum()
        ess = float(((w.sum() ** 2) / (w * w).sum()).item() / batch)
        if ess < ess_min: ess_min = ess
        if abs(kl - kappa_tar) < 1e-6:
            obs_acc = measure_with_weights(x, log_w, kl, lam=lam)
        x = update(x, kl)
        prev = kl
        if ess < ess_thresh:
            sel = torch.multinomial(w, batch, replacement=True)
            x = x[sel]
            log_w = torch.zeros(batch, device=device, dtype=x.dtype)
    obs_acc['ess_frac'] = ess_min
    obs_acc['work_var'] = float('nan')
    obs_acc['W'] = np.array([])
    return obs_acc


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
    ap.add_argument('--batch', type=int, default=256)
    ap.add_argument('--pool', type=int, default=768)
    ap.add_argument('--N_era', type=int, default=60)
    ap.add_argument('--N_epoch', type=int, default=6)
    ap.add_argument('--base_lr', type=float, default=3e-3)
    ap.add_argument('--n_pass', type=int, default=6)
    ap.add_argument('--out', type=str, default='ablation_phi4.json')
    ap.add_argument('--out_W', type=str, default='ablation_phi4_W.npz')
    ap.add_argument('--ckpt_dir', type=str, default='ckpts_phi4')
    args = ap.parse_args()

    dtype = torch.float64 if args.dtype == 'float64' else torch.float32
    torch.set_default_dtype(dtype)
    device = args.device if torch.cuda.is_available() else 'cpu'
    os.makedirs(args.ckpt_dir, exist_ok=True)
    action = Phi4Action(lam=args.lam)
    L, k0, kt = args.L, args.kappa0, args.kappa_tar
    hmc_kernel = init_hmc_kernel(lam=args.lam)
    cluster_kernel = init_cluster_kernel(lam=args.lam)

    # Reference
    print(f"\nReference HMC @ kappa_tar={kt}, L={L}...", flush=True)
    t0 = time.time()
    ref = hmc_reference(L, kt, device, dtype, pool=2048, n_meas=200,
                         lam=args.lam)
    print(f"  ready in {time.time()-t0:.0f}s. |m|={ref['mag_abs']:.4f}+/-{ref['mag_abs_err']:.4f}"
          f"  chi={ref['chi_abs']:.3f}+/-{ref['chi_abs_err']:.3f}\n", flush=True)

    kappas = torch.linspace(k0 + (kt - k0) / args.n_step, kt, args.n_step,
                            device=device, dtype=dtype)

    # ---- Train two SNFs: one with HMC kernel, one with Cluster kernel ----
    flow_snfs = {}
    for kernel_name, kernel in [('hmc', hmc_kernel), ('cluster', cluster_kernel)]:
        print(f"Training SNF (kernel={kernel_name}, n_step={args.n_step}, "
              f"smearing_steps={args.smearing_steps})...", flush=True)
        # Prior pool aligned with the kernel
        if kernel_name == 'hmc':
            pool, _ = hmc_thermalize(args.pool, L, k0, device, dtype, n_therm=300,
                                      lam=args.lam)
        else:
            pool = cluster_thermalize(args.pool, L, k0, device, dtype, n_therm=300,
                                       lam=args.lam)
        def sf():
            return Phi4Smearing(L, device, dtype, smearing_steps=args.smearing_steps)
        flow_snf = make_SNF_phi4(kappas, action, kernel, sf, device)
        opt = torch.optim.Adam(flow_snf.parameters(), lr=args.base_lr)
        sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, 'min', factor=0.85,
                                                            patience=40, min_lr=1e-5)
        t0 = time.time(); step = 0
        hist = []
        for era in range(args.N_era):
            for _ in range(args.N_epoch):
                if step % 4 == 0:
                    with torch.no_grad():
                        pool = kernel(pool, k0)
                bi = torch.randint(0, pool.shape[0], (args.batch,), device=device)
                x = pool[bi]; s0 = action(x, k0).detach()
                opt.zero_grad()
                xo, w, st, q, lj = flow_snf(x, s0)
                loss = w.mean()
                if not torch.isfinite(loss):
                    # skip NaN steps to prevent parameter corruption
                    opt.zero_grad(); step += 1
                    hist.append((float('nan'), float('nan')))
                    continue
                loss.backward()
                torch.nn.utils.clip_grad_norm_(flow_snf.parameters(),
                                                 max_norm=5.0)
                opt.step(); sched.step(loss.item())
                hist.append((loss.item(), w.var().item()))
                step += 1
            if era % 10 == 0 or era == args.N_era - 1:
                df, ess = flow_snf.compute_metrics(w)
                print(f"    era {era:3d}: <W>={hist[-1][0]:.3f} varW={hist[-1][1]:.3f} "
                      f"ESS={ess.item():.4f} {time.time()-t0:.0f}s", flush=True)
        ckpt_path = os.path.join(args.ckpt_dir,
                                  f'snf_phi4_{kernel_name}_L{L}_ns{args.n_step}.pt')
        torch.save({'flow_state': flow_snf.state_dict(),
                    'kappas': kappas.cpu(),
                    'history': hist,
                    'kernel': kernel_name,
                    'config': vars(args)},
                   ckpt_path)
        print(f"  saved -> {ckpt_path}", flush=True)
        flow_snfs[kernel_name] = (flow_snf, pool)

    # ---- Run the 2x2x2 cells ----
    cells = []
    W_store = {}
    for kernel_name, kernel in [('hmc', hmc_kernel), ('cluster', cluster_kernel)]:
        flow_snf, pool = flow_snfs[kernel_name]
        flow_ne = make_NED_phi4(kappas, action, kernel, device)
        for snf_on, flow in [(False, flow_ne), (True, flow_snf)]:
            for resample in [False, True]:
                name = f"{kernel_name}+{'SNF' if snf_on else 'NE'}+{'SMC' if resample else 'AIS'}"
                obs_runs = []
                W_runs = []
                t0 = time.time()
                for r in range(args.n_pass):
                    out = smc_or_ais_pass(flow, pool, action, k0, kt, kappas,
                                            kernel, args.batch, resample,
                                            lam=args.lam)
                    if 'W' in out:
                        W_runs.append(out.pop('W'))
                    obs_runs.append(out)
                t_pass = (time.time() - t0) / args.n_pass
                agg = {k: [r[k] for r in obs_runs] for k in obs_runs[0]}
                cell = {'name': name, 'kernel': kernel_name, 'snf': snf_on,
                        'resample': resample, 'time_per_pass_s': t_pass}
                for k, vs in agg.items():
                    vs = np.array(vs)
                    cell[k] = float(vs.mean())
                    cell[k + '_err'] = float(vs.std() / math.sqrt(max(len(vs), 1)))
                pulls = []
                for k in OBS:
                    sig = math.sqrt(cell[k + '_err'] ** 2 + ref[k + '_err'] ** 2 + 1e-30)
                    pulls.append(abs(cell[k] - ref[k]) / sig)
                cell['maxpull'] = float(max(pulls))
                cell['eta_eff'] = cell['ess_frac'] / max(t_pass, 1e-6)
                cells.append(cell)
                if W_runs:
                    W_store[name] = np.concatenate(W_runs)
                print(f"  [{name:<22s}] ESS={cell['ess_frac']:.4f}+/-{cell['ess_frac_err']:.4f}"
                      f"  t/pass={t_pass:.2f}s  eta={cell['eta_eff']:.2e}"
                      f"  maxpull={cell['maxpull']:.1f}sigma", flush=True)

    out_data = {'L': L, 'kappa0': k0, 'kappa_tar': kt, 'n_step': args.n_step,
                'reference': ref, 'cells': cells}
    with open(args.out, 'w') as f:
        json.dump(out_data, f, indent=2)
    np.savez(args.out_W, **W_store)

    print("\n" + "=" * 92)
    print(f"{'cell':<28s}{'ESSf':>10s}{'t/p (s)':>10s}{'eta':>11s}{'maxpull (sigma)':>17s}")
    print("=" * 92)
    for c in sorted(cells, key=lambda c: -c['eta_eff']):
        print(f"{c['name']:<28s}{c['ess_frac']:>10.4f}{c['time_per_pass_s']:>10.2f}"
              f"{c['eta_eff']:>11.2e}{c['maxpull']:>17.2f}")
    print("=" * 92)
    print(f"saved cells -> {args.out}")
    print(f"saved W distributions -> {args.out_W}")


if __name__ == '__main__':
    main()
