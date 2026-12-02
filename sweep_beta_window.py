#!/usr/bin/env python3
"""Scan SNF performance vs the absolute beta window (NOT vs Delta beta).

At fixed L=64, n_step=64, Delta_beta=0.40, train+evaluate SNFs whose
flow lives in different absolute beta windows:

  high-T   :  beta_0 = 0.40,  beta_tar = 0.80    (deep paramagnetic)
  trans-1  :  beta_0 = 0.60,  beta_tar = 1.00    (still para -> BKT shoulder)
  trans-2  :  beta_0 = 0.85,  beta_tar = 1.25    (paramagnetic -> low-T QLRO)
                                                  (the window we have been using)
  low-T    :  beta_0 = 1.20,  beta_tar = 1.60    (deep ordered)
  cold     :  beta_0 = 1.50,  beta_tar = 1.90    (very ordered)

The hypothesis: SNF should train more easily at smaller absolute beta,
because at low beta the field has more local entropy and the smearing
layer's local affine map mixes neighbours less violently than at large
beta where configurations are nearly aligned.

We report NE-MCMC ESS, trained SNF ESS, var(W), and gain at each window.
"""
import argparse, math, os, time, json
import numpy as np
import torch
from snf_xy.physics import XYAction
from snf_xy.mc_local import init_update_local, local_thermalize, local_sweep
from snf_xy.montecarlo import checkerboard_masks
from snf_xy.smearing import XYStoutSmearing
from snf_xy import flow as fw


@torch.no_grad()
def collect_W(flow, pool, action, beta0, refresh, n_meas, batch,
               refresh_every=4):
    Ws = []
    for i in range(n_meas):
        if i % refresh_every == 0:
            pool = refresh(pool, beta0)
        idx = torch.randint(0, pool.shape[0], (batch,), device=pool.device)
        x = pool[idx]
        s0 = action(x, beta0)
        xo, w, *_ = flow(x, s0)
        Ws.append(w.detach().cpu().numpy())
    return np.concatenate(Ws), pool


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--device', type=str, default='cuda')
    ap.add_argument('--L', type=int, default=64)
    ap.add_argument('--gap', type=float, default=0.40,
                    help='fixed Delta_beta = beta_tar - beta_0')
    ap.add_argument('--beta0_list', type=str,
                    default='0.40,0.60,0.85,1.20,1.50',
                    help='comma-separated beta_0 values to scan')
    ap.add_argument('--n_step', type=int, default=64)
    ap.add_argument('--smearing_steps', type=int, default=2)
    ap.add_argument('--n_or', type=int, default=2)
    ap.add_argument('--batch', type=int, default=32)
    ap.add_argument('--pool', type=int, default=128)
    ap.add_argument('--n_meas', type=int, default=30)
    ap.add_argument('--N_era', type=int, default=30)
    ap.add_argument('--N_epoch', type=int, default=6)
    ap.add_argument('--base_lr', type=float, default=3e-3)
    ap.add_argument('--out', type=str, default='sweep_beta_window.json')
    ap.add_argument('--ckpt_dir', type=str, default='ckpts_window')
    args = ap.parse_args()

    dtype = torch.float32; torch.set_default_dtype(dtype)
    device = args.device if torch.cuda.is_available() else 'cpu'
    os.makedirs(args.ckpt_dir, exist_ok=True)
    L = args.L
    action = XYAction(2)
    update = init_update_local(L, L, device, dtype, n_or=args.n_or)
    masks = checkerboard_masks(L, L, device, dtype)
    print(f"\n=== Beta-window sweep @ L={L}, n_step={args.n_step}, gap={args.gap} ===")
    print(f"{'beta0':>7s} {'beta_t':>7s}  {'NE varW':>10s}  {'NE ESS':>9s}"
          f"  {'SNF varW':>10s}  {'SNF ESS':>9s}  {'gain':>7s}  {'time':>6s}")
    results = {'L': L, 'n_step': args.n_step, 'gap': args.gap, 'rows': {}}

    for b0_s in args.beta0_list.split(','):
        b0 = float(b0_s); bt = b0 + args.gap
        delta0 = min(math.pi, 2.0 / max(b0, 0.2))
        deltat = min(math.pi, 2.0 / max(bt, 0.2))
        # Thermalise prior at beta0; for very low beta we need fewer sweeps,
        # but use a generous recipe.
        pool = local_thermalize(args.pool, L, b0, 1.0, device, dtype,
                                  n_therm=max(800, 30 * L), n_or=2)
        refresh = lambda pl, b: local_sweep(pl, b, 1.0, delta0, masks, n_or=1)
        betas = torch.linspace(b0 + args.gap / args.n_step, bt, args.n_step,
                                device=device, dtype=dtype)

        # NE-MCMC baseline
        flow_ne = fw.make_NED(betas, action, update, device)
        W_ne, pool = collect_W(flow_ne, pool, action, b0, refresh,
                                 args.n_meas, args.batch)
        ne_var = float(W_ne.var()); ne_mean = float(W_ne.mean())
        lw = -W_ne; lw -= lw.max()
        wn = np.exp(lw); wn /= wn.sum()
        ne_ess = float((wn.sum() ** 2) / (wn ** 2).sum() / len(W_ne))

        # Train SNF
        def sf():
            return XYStoutSmearing(L, L, 2, device, dtype,
                                      smearing_steps=args.smearing_steps)
        flow_snf = fw.make_SNF(betas, action, update, sf, device)
        opt = torch.optim.Adam(flow_snf.parameters(), lr=args.base_lr)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt,
                            T_max=args.N_era * args.N_epoch,
                            eta_min=args.base_lr * 0.05)
        t0 = time.time()
        step = 0; best = -1.0
        for era in range(args.N_era):
            for _ in range(args.N_epoch):
                if step % 4 == 0:
                    pool = refresh(pool, b0)
                idx = torch.randint(0, pool.shape[0], (args.batch,), device=device)
                x = pool[idx]; s0 = action(x, b0).detach()
                opt.zero_grad()
                xo, w, *_ = flow_snf(x, s0)
                loss = w.mean()
                if not torch.isfinite(loss):
                    opt.zero_grad(); sched.step(); step += 1; continue
                loss.backward()
                torch.nn.utils.clip_grad_norm_(flow_snf.parameters(), 5.0)
                opt.step(); sched.step(); step += 1
        train_t = time.time() - t0

        # Eval SNF
        W_snf, pool = collect_W(flow_snf, pool, action, b0, refresh,
                                  args.n_meas, args.batch)
        snf_var = float(W_snf.var()); snf_mean = float(W_snf.mean())
        lw = -W_snf; lw -= lw.max()
        wn = np.exp(lw); wn /= wn.sum()
        snf_ess = float((wn.sum() ** 2) / (wn ** 2).sum() / len(W_snf))
        gain = snf_ess / max(ne_ess, 1e-12)

        ckpt = os.path.join(args.ckpt_dir, f'snf_window_b{b0:.2f}_L{L}.pt')
        torch.save({'flow_state': flow_snf.state_dict(), 'L': L,
                     'beta0': b0, 'beta_tar': bt, 'n_step': args.n_step,
                     'smearing_steps': args.smearing_steps,
                     'kernel': 'local'}, ckpt)
        print(f"{b0:>7.3f} {bt:>7.3f}  {ne_var:>10.3f}  {ne_ess:>9.5f}"
              f"  {snf_var:>10.3f}  {snf_ess:>9.5f}  {gain:>6.2f}x"
              f"  {train_t:>5.0f}s",
              flush=True)
        results['rows'][b0_s] = {'beta0': b0, 'beta_tar': bt,
                                    'NE_varW': ne_var, 'NE_ESS': ne_ess,
                                    'SNF_varW': snf_var, 'SNF_ESS': snf_ess,
                                    'gain': gain, 'train_time_s': train_t,
                                    'ckpt': ckpt}
        with open(args.out, 'w') as f:
            json.dump(results, f, indent=2)

    print(f"\nsaved -> {args.out}")


if __name__ == '__main__':
    main()
