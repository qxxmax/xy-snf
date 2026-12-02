#!/usr/bin/env python3
"""Sweep beta-gap experiment: at fixed L, n_step, and target_beta range,
vary the prior coupling beta0 to make the gap narrower or wider.  Plot
var(W) and ESS_frac of NE-MCMC and trained SNF vs Delta_beta.

The point: per the second-cumulant expansion, var(W) ~ (Delta beta)^2 V
/ n_step.  Narrowing the gap quadratically reduces dissipation -- the
cheapest way to push ESS up if you only need to sample near beta_tar.

Reports a single JSON with the per-Delta_beta NE-MCMC and SNF metrics.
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
    ap.add_argument('--beta_tar', type=float, default=1.25)
    ap.add_argument('--gaps', type=str, default='0.40,0.20,0.10,0.05',
                    help='Delta_beta = beta_tar - beta0 values to scan')
    ap.add_argument('--n_step', type=int, default=64)
    ap.add_argument('--smearing_steps', type=int, default=2)
    ap.add_argument('--n_or', type=int, default=2)
    ap.add_argument('--batch', type=int, default=64)
    ap.add_argument('--pool', type=int, default=128)
    ap.add_argument('--n_meas', type=int, default=30)
    ap.add_argument('--N_era', type=int, default=30)
    ap.add_argument('--N_epoch', type=int, default=6)
    ap.add_argument('--base_lr', type=float, default=3e-3)
    ap.add_argument('--out', type=str, default='sweep_beta_gap.json')
    args = ap.parse_args()

    dtype = torch.float32; torch.set_default_dtype(dtype)
    device = args.device if torch.cuda.is_available() else 'cpu'
    L = args.L
    action = XYAction(2)
    update = init_update_local(L, L, device, dtype, n_or=args.n_or)
    masks = checkerboard_masks(L, L, device, dtype)
    bt = args.beta_tar
    print(f"\n=== Beta-gap sweep @ L={L}, n_step={args.n_step}, "
          f"beta_tar={bt} ===")
    print(f"{'Dbeta':>7s}  {'beta0':>7s}  {'NE varW':>10s}  {'NE ESS':>9s}"
          f"  {'SNF varW':>10s}  {'SNF ESS':>9s}  {'gain':>7s}")
    results = {'L': L, 'n_step': args.n_step, 'beta_tar': bt, 'rows': {}}
    for gap_s in args.gaps.split(','):
        gap = float(gap_s)
        b0 = bt - gap
        delta0 = min(math.pi, 2.0 / max(b0, 0.2))
        # Thermalise prior at beta0 - use generous n_therm
        pool = local_thermalize(args.pool, L, b0, 1.0, device, dtype,
                                  n_therm=max(800, 30 * L), n_or=2)
        refresh = lambda pl, b: local_sweep(pl, b, 1.0, delta0, masks, n_or=1)
        betas = torch.linspace(b0 + gap / args.n_step, bt, args.n_step,
                                device=device, dtype=dtype)

        # NE-MCMC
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
        step = 0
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

        # Eval SNF
        W_snf, pool = collect_W(flow_snf, pool, action, b0, refresh,
                                  args.n_meas, args.batch)
        snf_var = float(W_snf.var()); snf_mean = float(W_snf.mean())
        lw = -W_snf; lw -= lw.max()
        wn = np.exp(lw); wn /= wn.sum()
        snf_ess = float((wn.sum() ** 2) / (wn ** 2).sum() / len(W_snf))
        gain = snf_ess / max(ne_ess, 1e-12)

        print(f"{gap:>7.3f}  {b0:>7.3f}  {ne_var:>10.3f}  {ne_ess:>9.5f}"
              f"  {snf_var:>10.3f}  {snf_ess:>9.5f}  {gain:>6.2f}x",
              flush=True)
        results['rows'][gap_s] = {'gap': gap, 'beta0': b0,
                                    'NE_varW': ne_var, 'NE_ESS': ne_ess,
                                    'SNF_varW': snf_var, 'SNF_ESS': snf_ess,
                                    'gain': gain,
                                    'NE_meanW': ne_mean,
                                    'SNF_meanW': snf_mean}
        with open(args.out, 'w') as f:
            json.dump(results, f, indent=2)
    print(f"\nsaved -> {args.out}")


if __name__ == '__main__':
    main()
