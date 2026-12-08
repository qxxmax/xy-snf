#!/usr/bin/env python3
"""phi^4 analogue of xy_snf/matrix_o2.py.

Train a Z2-equivariant SNF over a grid of (kappa_tar, Delta_kappa) cells that
anneal kappa0 -> kappa_tar across the symmetric/broken transition
(kappa_c ~ 0.27 for lam=0.022 in 2D), comparing two inner MC kernels:

  --kernel hmc      : HMC (the "local" baseline kernel, analogue of XY local M+OR)
  --kernel cluster  : Brower-Tamayo / Swendsen-Wang embedded cluster + HMC
                      (the phi^4 analogue of the XY single-cluster Wolff kernel)

The deterministic transport is the Z2-equivariant masked-affine Phi4Smearing
(phi' = (1+a) phi + rho * sum_nn phi, a homogeneous linear -> Z2-equivariant map).

With --full_metrics each cell additionally records, exactly like matrix_o2.py:
  * training time and sampling time (+ throughput),
  * inner-kernel tau_int (energy & |m|) measured as a Markov chain,
  * SNF-output tau_int (energy & |m|),
  * the weight (work) evolution along the anneal + a full W-array dump.

Results are written incrementally to JSON so partial progress is preserved.
"""
import argparse, math, os, time, json
import numpy as np
import torch

from snf_phi4.physics import (Phi4Action, magnetization_abs, phi_squared_mean,
                              energy_density)
from snf_phi4.hmc import init_hmc_kernel, hmc_thermalize
from snf_phi4.sw_cluster import init_cluster_kernel, cluster_thermalize
from snf_phi4.smearing import Phi4Smearing
from snf_phi4.flow import make_NED_phi4, make_SNF_phi4, NEDPhi4


def make_kernel(kind, args):
    if kind == 'cluster':
        return init_cluster_kernel(n_leap=args.n_leap, dt=args.dt,
                                   lam=args.lam, n_cluster=1)
    return init_hmc_kernel(n_leap=args.n_leap, dt=args.dt, lam=args.lam)


def thermalize_prior(kind, n, L, kappa, device, dtype, args):
    n_therm = max(400, 8 * L)
    if kind == 'cluster':
        return cluster_thermalize(n, L, kappa, device, dtype, n_therm=n_therm,
                                  n_leap=args.n_leap, dt=args.dt, lam=args.lam)
    phi, _ = hmc_thermalize(n, L, kappa, device, dtype, n_therm=n_therm,
                            n_leap=args.n_leap, dt=args.dt, lam=args.lam)
    return phi


@torch.no_grad()
def collect_W(flow, pool, action, k0, refresh, n_meas, batch, refresh_every=4):
    Ws = []
    for i in range(n_meas):
        if i % refresh_every == 0:
            pool = refresh(pool, k0)
        idx = torch.randint(0, pool.shape[0], (batch,), device=pool.device)
        x = pool[idx]
        s0 = action(x, k0)
        xo, w, *_ = flow(x, s0)
        Ws.append(w.detach().cpu().numpy())
    return np.concatenate(Ws), pool


def ess_from_W(W):
    lw = -W; lw -= lw.max()
    wn = np.exp(lw); wn /= wn.sum()
    return float((wn.sum() ** 2) / (wn ** 2).sum() / len(W))


def smearing_weight_summary(flow):
    """Compact summary of the learnable Phi4 (Z2-equivariant) smearing weights
    across all layers, to track how the model weights evolve during training."""
    layers = [l for l in flow.layers if hasattr(l, 'print_parameters')]
    if not layers:
        return None
    scales, rhos = [], []
    for l in layers:
        for (s, r) in l.print_parameters():
            scales.append(s); rhos.append(r)
    scales = np.asarray(scales); rhos = np.asarray(rhos)
    return {'scale_mean': float(scales.mean()), 'rho_mean': float(rhos.mean()),
            'rho_abs_mean': float(np.abs(rhos).mean()),
            'n_smearing_layers': len(layers)}


def tau_int_from_series(series, c=6.0):
    """Integrated autocorrelation time via Sokal automatic windowing.
    series: (T, B) -> tau_int (>=0.5) averaged over time and B replicas."""
    series = np.asarray(series, dtype=np.float64)
    T, B = series.shape
    x = series - series.mean(axis=0, keepdims=True)
    var = float(np.mean(x * x))
    if not np.isfinite(var) or var <= 0.0:
        return 0.5
    tau = 0.5
    for t in range(1, T - 1):
        g = float(np.mean(x[:T - t] * x[t:]))
        tau += g / var
        if t >= c * tau:
            break
    return float(max(tau, 0.5))


@torch.no_grad()
def kernel_autocorr(update, kappa, L, device, dtype, n_sweeps, n_chains, args):
    """tau_int of the inner MC kernel run as a Markov chain at coupling kappa.
    Neutral, well-mixed start (HMC-thermalised) shared by every kernel -> fair."""
    x, _ = hmc_thermalize(n_chains, L, kappa, device, dtype,
                          n_therm=max(300, 6 * L), n_leap=args.n_leap,
                          dt=args.dt, lam=args.lam)
    x = x.clone()
    e_series = np.empty((n_sweeps, n_chains), dtype=np.float64)
    m_series = np.empty((n_sweeps, n_chains), dtype=np.float64)
    for t in range(n_sweeps):
        x = update(x, kappa)
        e_series[t] = energy_density(x, kappa, lam=args.lam).detach().cpu().numpy()
        m_series[t] = magnetization_abs(x).detach().cpu().numpy()
    return {'tau_energy': tau_int_from_series(e_series),
            'tau_mag': tau_int_from_series(m_series),
            'n_sweeps': int(n_sweeps), 'n_chains': int(n_chains)}


@torch.no_grad()
def snf_output_autocorr(flow, pool, action, k0, kt, refresh, n_seq, batch,
                        device, lam):
    """tau_int of the SNF output stream: advance the prior by one refresh sweep
    between successive draws, measure the generated configs."""
    pool = pool.clone()
    e_series = np.empty((n_seq, batch), dtype=np.float64)
    m_series = np.empty((n_seq, batch), dtype=np.float64)
    for t in range(n_seq):
        pool = refresh(pool, k0)
        idx = torch.randint(0, pool.shape[0], (batch,), device=device)
        x = pool[idx]; s0 = action(x, k0)
        xo, w, *_ = flow(x, s0)
        e_series[t] = energy_density(xo, kt, lam=lam).detach().cpu().numpy()
        m_series[t] = magnetization_abs(xo).detach().cpu().numpy()
    return {'tau_energy': tau_int_from_series(e_series),
            'tau_mag': tau_int_from_series(m_series),
            'n_seq': int(n_seq), 'batch': int(batch)}, pool


def train_eval(method, action, pool, kappas, k0, refresh, args, device, dtype, L,
               kernel_kind, ckpt_dir=None, cell_key=None):
    kt = float(kappas[-1].detach().cpu())
    kernel = make_kernel(kernel_kind, args)
    if method == 'NE':
        flow = make_NED_phi4(kappas, action, kernel, device)
    elif method == 'SNF':
        def sf():
            return Phi4Smearing(L, device, dtype,
                                smearing_steps=args.smearing_steps,
                                a_max=args.a_max, rho_max=args.rho_max)
        flow = make_SNF_phi4(kappas, action, kernel, sf, device)
    else:
        raise ValueError(method)

    if method != 'NE':
        opt = torch.optim.Adam(flow.parameters(), lr=args.base_lr)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(
            opt, T_max=args.N_era * args.N_epoch, eta_min=args.base_lr * 0.05)
        t0 = time.time(); step = 0
        train_history = []
        for era in range(args.N_era):
            last_loss = float('nan'); last_var = float('nan')
            for _ in range(args.N_epoch):
                if step % 4 == 0:
                    pool = refresh(pool, k0)
                idx = torch.randint(0, pool.shape[0], (args.batch,), device=device)
                x = pool[idx]; s0 = action(x, k0).detach()
                opt.zero_grad()
                xo, w, *_ = flow(x, s0)
                loss = w.mean()
                if not torch.isfinite(loss):
                    opt.zero_grad(); sched.step(); step += 1; continue
                loss.backward()
                torch.nn.utils.clip_grad_norm_(flow.parameters(), 5.0)
                opt.step(); sched.step(); step += 1
                last_loss = float(loss.detach().cpu()); last_var = float(w.var().detach().cpu())
            train_history.append({'era': era, 'loss': last_loss, 'W_var': last_var,
                                  'lr': float(opt.param_groups[0]['lr']),
                                  'weights': smearing_weight_summary(flow)})
        train_t = time.time() - t0
    else:
        train_t = 0.0
        train_history = []

    if ckpt_dir is not None and method != 'NE':
        os.makedirs(ckpt_dir, exist_ok=True)
        torch.save({'flow_state': flow.state_dict(), 'method': method, 'L': L,
                    'kappa0': k0, 'kappa_tar': kt, 'kernel': kernel_kind,
                    'n_step': args.n_step, 'smearing_steps': args.smearing_steps,
                    'train_history': train_history},
                   os.path.join(ckpt_dir, f'snf_phi4_{method}_{kernel_kind}_L{L}_{cell_key}.pt'))

    if device.startswith('cuda'):
        torch.cuda.synchronize()
    t_s = time.time()
    W, pool = collect_W(flow, pool, action, k0, refresh, args.n_meas, args.batch)
    if device.startswith('cuda'):
        torch.cuda.synchronize()
    sample_t = time.time() - t_s
    n_samples = int(W.shape[0])
    res = {
        'ESS_frac': ess_from_W(W), 'W_var': float(W.var()), 'W_mean': float(W.mean()),
        'train_time_s': train_t, 'sample_time_s': sample_t, 'n_samples': n_samples,
        'samples_per_s': float(n_samples / sample_t) if sample_t > 0 else None,
        'train_history': train_history,
    }

    if getattr(args, 'full_metrics', False):
        K = max(2, args.work_evo_points)
        idx = torch.randint(0, pool.shape[0], (args.batch,), device=device)
        x = pool[idx]; s0 = action(x, k0).detach()
        with torch.no_grad():
            xo, Q, logJ, int_obs = flow.forward_obs(x, s0, int_meas=K)
        cum_work = int_obs[:, :, 0].detach().cpu().numpy()
        coupling = int_obs[:, :, 4].detach().cpu().numpy().mean(axis=0)
        res['work_evo'] = {
            'coupling': coupling.tolist(),
            'W_mean': cum_work.mean(axis=0).tolist(),
            'W_std': cum_work.std(axis=0).tolist(),
        }
        if method != 'NE':
            update_k = make_kernel(kernel_kind, args)
            res['kernel_tau'] = kernel_autocorr(
                update_k, kt, L, device, dtype,
                args.autocorr_sweeps, args.autocorr_chains, args)
            snf_tau, pool = snf_output_autocorr(
                flow, pool, action, k0, kt, refresh,
                args.autocorr_seq, args.batch, device, args.lam)
            res['snf_tau'] = snf_tau
        if args.wdump_dir is not None and cell_key is not None:
            os.makedirs(args.wdump_dir, exist_ok=True)
            np.savez_compressed(
                os.path.join(args.wdump_dir,
                             f'W_{method}_{kernel_kind}_L{L}_{cell_key}.npz'),
                W=W.astype(np.float32),
                work_evo_coupling=coupling.astype(np.float32),
                work_evo_mean=cum_work.mean(axis=0).astype(np.float32),
                work_evo_std=cum_work.std(axis=0).astype(np.float32))

    return res, pool


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--device', type=str, default='cuda')
    ap.add_argument('--dtype', type=str, default='float32')
    ap.add_argument('--L', type=int, default=32)
    ap.add_argument('--lam', type=float, default=0.022)
    ap.add_argument('--kappa_tars', type=str, default='0.27,0.30,0.33',
                    help='target kappa values to scan (across kappa_c~0.27)')
    ap.add_argument('--gaps', type=str, default='0.06',
                    help='Delta kappa values: kappa0 = kappa_tar - gap')
    ap.add_argument('--n_step', type=int, default=64)
    ap.add_argument('--smearing_steps', type=int, default=2)
    ap.add_argument('--n_leap', type=int, default=10)
    ap.add_argument('--dt', type=float, default=0.1)
    ap.add_argument('--batch', type=int, default=64)
    ap.add_argument('--pool', type=int, default=256)
    ap.add_argument('--n_meas', type=int, default=20)
    ap.add_argument('--N_era', type=int, default=20)
    ap.add_argument('--N_epoch', type=int, default=6)
    ap.add_argument('--base_lr', type=float, default=3e-3)
    ap.add_argument('--a_max', type=float, default=0.2)
    ap.add_argument('--rho_max', type=float, default=0.05)
    ap.add_argument('--methods', type=str, default='SNF',
                    help='which methods to run (NE,SNF)')
    ap.add_argument('--kernel', type=str, default='hmc',
                    choices=['hmc', 'cluster'],
                    help='inner MC kernel: HMC (local) or SW/Wolff cluster+HMC')
    ap.add_argument('--out', type=str, default='matrix_phi4.json')
    ap.add_argument('--ckpt_dir', type=str, default=None)
    ap.add_argument('--full_metrics', action='store_true')
    ap.add_argument('--autocorr_sweeps', type=int, default=2000)
    ap.add_argument('--autocorr_chains', type=int, default=64)
    ap.add_argument('--autocorr_seq', type=int, default=400)
    ap.add_argument('--work_evo_points', type=int, default=16)
    ap.add_argument('--wdump_dir', type=str, default=None)
    args = ap.parse_args()

    # Default-on checkpointing: persist every trained SNF (derive dir from out).
    if args.ckpt_dir is None:
        args.ckpt_dir = 'ckpts_' + os.path.splitext(os.path.basename(args.out))[0]

    dtype = torch.float64 if args.dtype == 'float64' else torch.float32
    torch.set_default_dtype(dtype)
    device = args.device if torch.cuda.is_available() else 'cpu'
    L = args.L
    action = Phi4Action(lam=args.lam)
    methods = args.methods.split(',')
    kappa_tars = [float(x) for x in args.kappa_tars.split(',')]
    gaps = [float(x) for x in args.gaps.split(',')]

    print(f"\n=== phi^4 matrix @ L={L}, lam={args.lam}, n_step={args.n_step}, "
          f"kernel={args.kernel}, methods={methods} ===")
    print(f"kappa_tars: {kappa_tars}\ngaps: {gaps}\n", flush=True)
    print(f"{'kap_tar':>9s}{'gap':>7s}{'kap0':>7s}  ", end='')
    for m in methods:
        print(f"{m+' varW':>10s}{m+' ESS':>11s}", end='  ')
    print('time', flush=True)

    cells = {}
    out_data = {'L': L, 'lam': args.lam, 'n_step': args.n_step,
                'kernel': args.kernel, 'config': vars(args), 'cells': cells}

    for kt in kappa_tars:
        for gap in gaps:
            k0 = kt - gap
            if k0 < 0.05:
                continue
            pool = thermalize_prior(args.kernel, args.pool, L, k0,
                                    device, dtype, args)
            kernel = make_kernel(args.kernel, args)
            refresh = lambda pl, k: kernel(pl, k)
            kappas = torch.linspace(k0 + gap / args.n_step, kt, args.n_step,
                                    device=device, dtype=dtype)

            cell_key = f"kt{kt:.3f}_g{gap:.3f}"
            cell_res = {'kappa_tar': kt, 'gap': gap, 'kappa0': k0}
            t_total = time.time()
            for m in methods:
                res, pool = train_eval(m, action, pool, kappas, k0, refresh,
                                       args, device, dtype, L, args.kernel,
                                       ckpt_dir=args.ckpt_dir, cell_key=cell_key)
                cell_res[m] = res
            t_total = time.time() - t_total

            cells[cell_key] = cell_res
            line = f"{kt:>9.3f}{gap:>7.3f}{k0:>7.3f}  "
            for m in methods:
                line += f"{cell_res[m]['W_var']:>10.3f}{cell_res[m]['ESS_frac']:>11.5f}  "
            line += f"{t_total:>5.0f}s"
            if args.full_metrics:
                lm = methods[-1]; r = cell_res[lm]
                line += (f"  [{lm} train={r['train_time_s']:.0f}s "
                         f"samp={r['sample_time_s']:.1f}s")
                if 'kernel_tau' in r:
                    line += (f" tauK(E)={r['kernel_tau']['tau_energy']:.2f}"
                             f" tauSNF(E)={r['snf_tau']['tau_energy']:.2f}")
                line += "]"
            print(line, flush=True)
            with open(args.out, 'w') as f:
                json.dump(out_data, f, indent=2)

    print(f"\nsaved -> {args.out}", flush=True)


if __name__ == '__main__':
    main()
