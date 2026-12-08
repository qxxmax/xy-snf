#!/usr/bin/env python3
"""Complete experiment matrix: train multi-shell O(2) SNF over a 2D grid
of (beta_tar, Delta_beta).  Focus on the critical region.

Outputs ESS_frac, var(W), gain SNF/NE, and timing for each cell, written
incrementally to JSON so partial progress is preserved.
"""
import argparse, math, os, time, json
import numpy as np
import torch
from snf_xy.physics import XYAction, energy_density, magnetization
from snf_xy.mc_local import (init_update_local, local_thermalize, local_sweep,
                              metropolis_sweep, overrelax_sweep)
from snf_xy.montecarlo import checkerboard_masks, init_update as init_update_heatbath
from snf_xy.smearing import XYStoutSmearing
from snf_xy.smearing_o2 import XYStoutSmearingO2
from snf_xy.wolff import wolff_sweep
from snf_xy import flow as fw


def init_wolff_kernel(L, device, dtype, n_local=1, n_or=1):
    """Inner kernel = 1 single-cluster Wolff sweep + n_local local Metro+OR
    sweeps (both detailed-balance, so the composition is a valid NED kernel).
    Used to test whether a stronger cluster kernel raises the trained ESS."""
    masks = checkerboard_masks(L, L, device, dtype)

    def update(cfgs, beta, device=None):
        cfgs = wolff_sweep(cfgs, float(beta), 1.0)
        delta = min(math.pi, 2.0 / max(float(beta), 0.2))
        for _ in range(n_local):
            cfgs = metropolis_sweep(cfgs, beta, 1.0, delta, masks)
            for _ in range(n_or):
                cfgs = overrelax_sweep(cfgs, masks)
        return cfgs

    return update


def make_kernel(kind, L, device, dtype, n_or):
    if kind == 'wolff':
        return init_wolff_kernel(L, device, dtype, n_local=1, n_or=n_or)
    if kind == 'heatbath':
        return init_update_heatbath(L, L, 2, n_or, device, dtype)
    return init_update_local(L, L, device, dtype, n_or=n_or)


@torch.no_grad()
def collect_W(flow, pool, action, b0, refresh, n_meas, batch, refresh_every=4):
    Ws = []
    for i in range(n_meas):
        if i % refresh_every == 0:
            pool = refresh(pool, b0)
        idx = torch.randint(0, pool.shape[0], (batch,), device=pool.device)
        x = pool[idx]
        s0 = action(x, b0)
        xo, w, *_ = flow(x, s0)
        Ws.append(w.detach().cpu().numpy())
    return np.concatenate(Ws), pool


def ess_from_W(W):
    lw = -W; lw -= lw.max()
    wn = np.exp(lw); wn /= wn.sum()
    return float((wn.sum() ** 2) / (wn ** 2).sum() / len(W))


def smearing_weight_summary(flow):
    """Compact summary of the learnable O(2)-smearing couplings across all
    layers (one per anneal step), so we can track how the model weights evolve
    during training. Returns per-shell mean rho_k and the mean |rho|."""
    layers = [l for l in flow.layers if hasattr(l, 'rho_per_shell')]
    if not layers:
        return None
    allp = []
    for l in layers:
        for sm in range(l.smearing_steps):
            for eo in range(2):
                allp.append(l.rho_per_shell(sm, eo).detach().cpu().numpy())
    arr = np.asarray(allp)  # (n_layer*steps*2, n_sh)
    return {'rho_mean_per_shell': arr.mean(axis=0).tolist(),
            'rho_abs_mean': float(np.abs(arr).mean()),
            'rho_max_abs': float(np.abs(arr).max()),
            'n_smearing_layers': len(layers)}


def tau_int_from_series(series, c=6.0):
    """Integrated autocorrelation time via Sokal automatic windowing.

    series: array (T, B) of an observable over T sequential steps for B
    independent replicas (chains). Autocovariances are averaged over both time
    and the B replicas, giving a low-variance estimate. Returns tau_int in units
    of one step (>= 0.5; 0.5 == perfectly decorrelated)."""
    series = np.asarray(series, dtype=np.float64)
    T, B = series.shape
    x = series - series.mean(axis=0, keepdims=True)
    var = float(np.mean(x * x))                       # gamma(0)
    if not np.isfinite(var) or var <= 0.0:
        return 0.5
    tau = 0.5
    for t in range(1, T - 1):
        g = float(np.mean(x[:T - t] * x[t:]))         # gamma(t), avg over time+chains
        tau += g / var
        if t >= c * tau:
            break
    return float(max(tau, 0.5))


@torch.no_grad()
def kernel_autocorr(update, beta, L, device, dtype, n_sweeps, n_chains):
    """tau_int of the *inner MC kernel* run as a Markov chain at coupling beta.

    Starts from a locally-thermalised ensemble (same for every kernel -> fair),
    then applies `update` n_sweeps times, measuring energy density and |m| each
    sweep. Decouples the kernel's decorrelation power from the SNF transport."""
    x = local_thermalize(n_chains, L, beta, 1.0, device, dtype,
                         n_therm=max(400, 20 * L), n_or=2).clone()
    e_series = np.empty((n_sweeps, n_chains), dtype=np.float64)
    m_series = np.empty((n_sweeps, n_chains), dtype=np.float64)
    for t in range(n_sweeps):
        x = update(x, beta)
        e_series[t] = energy_density(x).detach().cpu().numpy()
        m_series[t] = magnetization(x).detach().cpu().numpy()
    return {'tau_energy': tau_int_from_series(e_series),
            'tau_mag': tau_int_from_series(m_series),
            'n_sweeps': int(n_sweeps), 'n_chains': int(n_chains)}


@torch.no_grad()
def snf_output_autocorr(flow, pool, action, b0, refresh, n_seq, batch, device):
    """tau_int of the SNF *output* stream: advance the prior pool by one refresh
    sweep between successive draws and measure the observable of the generated
    configs. Reflects how correlated consecutive SNF productions are (driven by
    the prior-refresh decorrelation)."""
    pool = pool.clone()
    e_series = np.empty((n_seq, batch), dtype=np.float64)
    m_series = np.empty((n_seq, batch), dtype=np.float64)
    for t in range(n_seq):
        pool = refresh(pool, b0)
        idx = torch.randint(0, pool.shape[0], (batch,), device=device)
        x = pool[idx]; s0 = action(x, b0)
        xo, w, *_ = flow(x, s0)
        e_series[t] = energy_density(xo).detach().cpu().numpy()
        m_series[t] = magnetization(xo).detach().cpu().numpy()
    return {'tau_energy': tau_int_from_series(e_series),
            'tau_mag': tau_int_from_series(m_series),
            'n_seq': int(n_seq), 'batch': int(batch)}, pool


def train_eval(method, action, pool, betas, b0, refresh, args, device, dtype, L,
                ckpt_dir=None, cell_key=None):
    """Train one SNF (NE-MCMC, NN1-only, or O2 multi-shell) and return metrics.

    method in {'NE', 'NN1', 'O2'}
    If ckpt_dir is given, the trained flow state is saved there.
    """
    kernel_kind = getattr(args, 'kernel', 'local')
    if method == 'NE':
        flow = fw.make_NED(betas, action,
                            make_kernel(kernel_kind, L, device, dtype, args.n_or),
                            device)
    else:
        update = make_kernel(kernel_kind, L, device, dtype, args.n_or)
        if method == 'NN1':
            def sf():
                return XYStoutSmearing(L, L, 2, device, dtype,
                                          smearing_steps=args.smearing_steps,
                                          rho_max=args.rho_max)
        elif method == 'O2':
            shells = tuple(args.shells.split(','))
            def sf():
                return XYStoutSmearingO2(L, L, 2, device, dtype,
                                            smearing_steps=args.smearing_steps,
                                            shells=shells,
                                            rho_max_total=args.rho_max)
        else:
            raise ValueError(method)
        flow = fw.make_SNF(betas, action, update, sf, device)

    if method != 'NE':
        opt = torch.optim.Adam(flow.parameters(), lr=args.base_lr)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt,
                            T_max=args.N_era * args.N_epoch,
                            eta_min=args.base_lr * 0.05)
        t0 = time.time(); step = 0
        train_history = []
        for era in range(args.N_era):
            last_loss = float('nan'); last_var = float('nan')
            for _ in range(args.N_epoch):
                if step % 4 == 0:
                    pool = refresh(pool, b0)
                idx = torch.randint(0, pool.shape[0], (args.batch,), device=device)
                x = pool[idx]; s0 = action(x, b0).detach()
                opt.zero_grad()
                xo, w, *_ = flow(x, s0)
                loss = w.mean()
                if not torch.isfinite(loss):
                    opt.zero_grad(); sched.step(); step += 1; continue
                loss.backward()
                torch.nn.utils.clip_grad_norm_(flow.parameters(), 5.0)
                opt.step(); sched.step(); step += 1
                last_loss = float(loss.detach().cpu()); last_var = float(w.var().detach().cpu())
            # Record the per-era training trajectory + smearing-weight snapshot.
            train_history.append({'era': era, 'loss': last_loss, 'W_var': last_var,
                                  'lr': float(opt.param_groups[0]['lr']),
                                  'weights': smearing_weight_summary(flow)})
        train_t = time.time() - t0
    else:
        train_t = 0.0
        train_history = []

    # Save ckpt (default-on: persist every trained SNF so it can be reused).
    if ckpt_dir is not None and method != 'NE':
        os.makedirs(ckpt_dir, exist_ok=True)
        ckpt_path = os.path.join(ckpt_dir, f'snf_{method}_{kernel_kind}_L{L}_{cell_key}.pt')
        torch.save({'flow_state': flow.state_dict(),
                     'method': method, 'kernel': kernel_kind, 'L': L, 'beta0': b0,
                     'beta_tar': float(betas[-1].cpu()),
                     'n_step': args.n_step,
                     'smearing_steps': args.smearing_steps,
                     'shells': args.shells, 'rho_max': args.rho_max,
                     'train_history': train_history},
                    ckpt_path)

    # ---- Sampling (timed separately from training) ----
    if device.startswith('cuda'):
        torch.cuda.synchronize()
    t_s = time.time()
    W, pool = collect_W(flow, pool, action, b0, refresh, args.n_meas, args.batch)
    if device.startswith('cuda'):
        torch.cuda.synchronize()
    sample_t = time.time() - t_s
    n_samples = int(W.shape[0])
    var_W = float(W.var()); mean_W = float(W.mean())
    ess = ess_from_W(W)

    res = {
        'ESS_frac': ess, 'W_var': var_W, 'W_mean': mean_W,
        'train_time_s': train_t,
        'sample_time_s': sample_t,
        'n_samples': n_samples,
        'samples_per_s': float(n_samples / sample_t) if sample_t > 0 else None,
        'train_history': train_history,
    }

    if getattr(args, 'full_metrics', False):
        beta_tar = float(betas[-1].detach().cpu())
        # ---- Weight (work) evolution along the annealing path ----
        K = max(2, args.work_evo_points)
        idx = torch.randint(0, pool.shape[0], (args.batch,), device=device)
        x = pool[idx]; s0 = action(x, b0).detach()
        with torch.no_grad():
            xo, w_e, st, Q, logJ, int_obs = flow(x, s0, int_meas=K)
        cum_work = int_obs[:, :, 0].detach().cpu().numpy()          # (batch, K)
        coupling = int_obs[:, :, 4].detach().cpu().numpy().mean(axis=0)
        res['work_evo'] = {
            'coupling': coupling.tolist(),
            'W_mean': cum_work.mean(axis=0).tolist(),
            'W_std': cum_work.std(axis=0).tolist(),
        }
        # ---- Autocorrelation: inner kernel and SNF output ----
        if method != 'NE':
            update_k = make_kernel(kernel_kind, L, device, dtype, args.n_or)
            res['kernel_tau'] = kernel_autocorr(
                update_k, beta_tar, L, device, dtype,
                args.autocorr_sweeps, args.autocorr_chains)
            snf_tau, pool = snf_output_autocorr(
                flow, pool, action, b0, refresh,
                args.autocorr_seq, args.batch, device)
            res['snf_tau'] = snf_tau
        # ---- Dump full weight array for distribution analysis ----
        if args.wdump_dir is not None and cell_key is not None:
            os.makedirs(args.wdump_dir, exist_ok=True)
            np.savez_compressed(
                os.path.join(args.wdump_dir, f'W_{method}_L{L}_{cell_key}.npz'),
                W=W.astype(np.float32),
                work_evo_coupling=coupling.astype(np.float32),
                work_evo_mean=cum_work.mean(axis=0).astype(np.float32),
                work_evo_std=cum_work.std(axis=0).astype(np.float32))

    return res, pool


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--device', type=str, default='cuda')
    ap.add_argument('--L', type=int, default=32)
    ap.add_argument('--beta_tars', type=str,
                    default='0.80,1.00,1.10,1.12,1.15,1.25,1.40',
                    help='target beta values to scan')
    ap.add_argument('--gaps', type=str, default='0.40,0.30,0.20,0.10',
                    help='Delta beta values to scan')
    ap.add_argument('--n_step', type=int, default=64)
    ap.add_argument('--smearing_steps', type=int, default=2)
    ap.add_argument('--n_or', type=int, default=2)
    ap.add_argument('--batch', type=int, default=96)
    ap.add_argument('--pool', type=int, default=384)
    ap.add_argument('--n_meas', type=int, default=30)
    ap.add_argument('--N_era', type=int, default=25)
    ap.add_argument('--N_epoch', type=int, default=6)
    ap.add_argument('--base_lr', type=float, default=3e-3)
    ap.add_argument('--rho_max', type=float, default=0.24)
    ap.add_argument('--shells', type=str, default='NN1,NN4',
                    help='shells for O2 smearing')
    ap.add_argument('--methods', type=str, default='NE,NN1,O2',
                    help='which methods to run')
    ap.add_argument('--kernel', type=str, default='local',
                    choices=['local', 'wolff', 'heatbath'],
                    help='inner MC kernel: local Metro+OR, Wolff cluster + local, or exact heatbath+OR')
    ap.add_argument('--out', type=str, default='matrix_o2.json')
    ap.add_argument('--ckpt_dir', type=str, default=None)
    ap.add_argument('--full_metrics', action='store_true',
                    help='also measure sampling time, kernel/SNF tau_int, and '
                         'weight (work) evolution + dump full W arrays')
    ap.add_argument('--autocorr_sweeps', type=int, default=2000,
                    help='inner-kernel Markov-chain length for tau_int')
    ap.add_argument('--autocorr_chains', type=int, default=64,
                    help='number of independent chains for kernel tau_int')
    ap.add_argument('--autocorr_seq', type=int, default=400,
                    help='SNF-output sequence length for tau_int')
    ap.add_argument('--work_evo_points', type=int, default=16,
                    help='number of measurement points along the annealing path')
    ap.add_argument('--wdump_dir', type=str, default=None,
                    help='directory to dump full per-cell weight arrays (.npz)')
    args = ap.parse_args()

    # Default-on checkpointing: persist every trained SNF (derive dir from the
    # output name) so models can be reloaded/updated later.
    if args.ckpt_dir is None:
        args.ckpt_dir = 'ckpts_' + os.path.splitext(os.path.basename(args.out))[0]

    dtype = torch.float32; torch.set_default_dtype(dtype)
    device = args.device if torch.cuda.is_available() else 'cpu'
    L = args.L
    action = XYAction(2)
    methods = args.methods.split(',')
    beta_tars = [float(x) for x in args.beta_tars.split(',')]
    gaps = [float(x) for x in args.gaps.split(',')]
    print(f"\n=== Matrix experiment @ L={L}, n_step={args.n_step}, "
          f"shells={args.shells}, methods={methods} ===")
    print(f"beta_tars: {beta_tars}\ngaps: {gaps}\n")

    # Print column header
    print(f"{'beta_tar':>9s}{'gap':>7s}{'beta0':>7s}  ", end='')
    for m in methods:
        print(f"{m+' varW':>10s}{m+' ESS':>11s}", end='  ')
    print('time')

    cells = {}
    out_data = {'L': L, 'n_step': args.n_step, 'shells': args.shells,
                  'config': vars(args), 'cells': cells}

    for bt in beta_tars:
        for gap in gaps:
            b0 = bt - gap
            if b0 < 0.1: continue
            delta0 = min(math.pi, 2.0 / max(b0, 0.2))
            masks = checkerboard_masks(L, L, device, dtype)
            # Thermalise prior
            pool = local_thermalize(args.pool, L, b0, 1.0, device, dtype,
                                      n_therm=max(800, 30 * L), n_or=2)
            refresh = lambda pl, b: local_sweep(pl, b, 1.0, delta0, masks, n_or=1)
            betas = torch.linspace(b0 + gap / args.n_step, bt, args.n_step,
                                    device=device, dtype=dtype)

            cell_key = f"bt{bt:.3f}_g{gap:.3f}"
            cell_res = {'beta_tar': bt, 'gap': gap, 'beta0': b0}
            t_total = time.time()
            for m in methods:
                # Re-thermalise pool between methods to avoid leakage
                # (we can use the same pool because beta0 is the same)
                res, pool = train_eval(m, action, pool, betas, b0, refresh,
                                          args, device, dtype, L,
                                          ckpt_dir=args.ckpt_dir,
                                          cell_key=cell_key)
                cell_res[m] = res
            t_total = time.time() - t_total

            cells[cell_key] = cell_res
            line = f"{bt:>9.3f}{gap:>7.3f}{b0:>7.3f}  "
            for m in methods:
                line += f"{cell_res[m]['W_var']:>10.3f}{cell_res[m]['ESS_frac']:>11.5f}  "
            line += f"{t_total:>5.0f}s"
            if args.full_metrics:
                lm = methods[-1]
                r = cell_res[lm]
                extra = f"  [{lm} train={r['train_time_s']:.0f}s samp={r['sample_time_s']:.1f}s"
                if 'kernel_tau' in r:
                    extra += (f" tauK(E)={r['kernel_tau']['tau_energy']:.2f}"
                              f" tauSNF(E)={r['snf_tau']['tau_energy']:.2f}")
                extra += "]"
                line += extra
            print(line, flush=True)
            with open(args.out, 'w') as f:
                json.dump(out_data, f, indent=2)

    print(f"\nsaved -> {args.out}")


if __name__ == '__main__':
    main()
