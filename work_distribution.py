#!/usr/bin/env python3
"""
Collect and save the FULL forward work distribution P_F(W) of the SNF (and
NE-MCMC) flow, plus all the canonical diagnostics:

  <W>, var(W), Delta F = -log <e^{-W}>, ESS_frac = 1 / <e^{-2(W - <W>)}>,
  W histogram.

These are the standard SNF/Jarzynski plots (Crooks reverse-overlap is not
trivially available with masked stout layers; we omit it here).

Saves work_distribution_<tag>.npz and produces a comparison plot of:

  P_F(W)  histogram for NE-MCMC  vs  trained SNF  vs  (optional) NE-MCMC with
  more n_step.
"""
import argparse, json, math, os, time
import numpy as np
import torch

from snf_xy.physics import XYAction
from snf_xy.mc_local import (init_update_local, local_thermalize, local_sweep)
from snf_xy.montecarlo import checkerboard_masks
from snf_xy.smearing import XYStoutSmearing
from snf_xy import flow as fw


@torch.no_grad()
def collect_W(flow, pool, action, beta0, nmeas, batch, refresh_every, refresh):
    Ws = []
    for i in range(nmeas):
        if i % refresh_every == 0:
            pool = refresh(pool, beta0)
        idx = torch.randint(0, pool.shape[0], (batch,), device=pool.device)
        x = pool[idx]
        s0 = action(x, beta0)
        xo, w, st, q, lj, _ = flow(x, s0)
        Ws.append(w.detach().cpu().numpy())
    W = np.concatenate(Ws)
    diag = {
        'W_mean': float(W.mean()),
        'W_var': float(W.var()),
        'W_std': float(W.std()),
        'dF': float(-(np.log(np.mean(np.exp(-(W - W.mean()))))) + W.mean()),
    }
    # ESS frac via the standard expression
    lw = -W
    lw = lw - lw.max()
    w_is = np.exp(lw)
    diag['ESS_frac'] = float((w_is.sum() ** 2) / (w_is ** 2).sum() / len(W))
    return W, diag


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--device', type=str, default='cuda')
    ap.add_argument('--dtype', type=str, default='float32')
    ap.add_argument('--L', type=int, default=16)
    ap.add_argument('--beta0', type=float, default=0.85)
    ap.add_argument('--beta_tar', type=float, default=1.25)
    ap.add_argument('--n_step', type=int, default=32)
    ap.add_argument('--smearing_steps', type=int, default=2)
    ap.add_argument('--n_or', type=int, default=2)
    ap.add_argument('--batch', type=int, default=512)
    ap.add_argument('--pool', type=int, default=1536)
    ap.add_argument('--nmeas', type=int, default=80)
    ap.add_argument('--N_era', type=int, default=80)
    ap.add_argument('--N_epoch', type=int, default=6)
    ap.add_argument('--base_lr', type=float, default=4e-3)
    ap.add_argument('--ckpt', type=str, default='',
                    help='if given, load a pre-trained SNF; otherwise train one')
    ap.add_argument('--out', type=str, default='work_distribution_xy.npz')
    ap.add_argument('--ckpt_save', type=str, default='ckpts/snf_wdist.pt')
    args = ap.parse_args()

    dtype = torch.float64 if args.dtype == 'float64' else torch.float32
    torch.set_default_dtype(dtype)
    device = args.device if torch.cuda.is_available() else 'cpu'
    L, b0, bt = args.L, args.beta0, args.beta_tar
    action = XYAction(2)
    update = init_update_local(L, L, device, dtype, n_or=args.n_or)
    masks = checkerboard_masks(L, L, device, dtype)
    delta0 = min(math.pi, 2.0 / max(b0, 0.2))

    pool = local_thermalize(args.pool, L, b0, 1.0, device, dtype,
                            n_therm=max(400, 15 * L), n_or=2)
    refresh = lambda pl, b: local_sweep(pl, b, 1.0, delta0, masks, n_or=1)

    betas = torch.linspace(b0 + (bt - b0) / args.n_step, bt, args.n_step,
                           device=device, dtype=dtype)

    # ---- NE-MCMC ----
    flow_ne = fw.make_NED(betas, action, update, device)
    print(f"Collecting W for NE-MCMC (n_step={args.n_step})...", flush=True)
    t0 = time.time()
    W_ne, d_ne = collect_W(flow_ne, pool, action, b0, args.nmeas, args.batch,
                            4, refresh)
    print(f"  N={len(W_ne)}  <W>={d_ne['W_mean']:.3f}  var(W)={d_ne['W_var']:.3f}"
          f"  dF={d_ne['dF']:.3f}  ESS_frac={d_ne['ESS_frac']:.4f}"
          f"  ({time.time()-t0:.0f}s)", flush=True)

    # ---- SNF (load or train) ----
    def sf():
        return XYStoutSmearing(L, L, 2, device, dtype, smearing_steps=args.smearing_steps)
    flow_snf = fw.make_SNF(betas, action, update, sf, device)

    if args.ckpt and os.path.isfile(args.ckpt):
        sd = torch.load(args.ckpt, map_location=device)
        flow_snf.load_state_dict(sd['flow_state'])
        print(f"Loaded SNF checkpoint from {args.ckpt}", flush=True)
    else:
        print(f"Training SNF (smearing_steps={args.smearing_steps})...", flush=True)
        from snf_xy.runners import train_pooled
        opt = torch.optim.Adam(flow_snf.parameters(), lr=args.base_lr)
        sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, 'min', factor=0.85,
                                                            patience=40, min_lr=5e-5)
        _, pool = train_pooled(flow_snf, pool, action, b0, opt, sched,
                                args.N_era, args.N_epoch, args.batch,
                                refresh_every=4, device=device, log_every=20,
                                refresh_sweep=lambda pl, b, j: refresh(pl, b))
        os.makedirs(os.path.dirname(args.ckpt_save) or '.', exist_ok=True)
        torch.save({'flow_state': flow_snf.state_dict(),
                    'L': L, 'beta0': b0, 'beta_tar': bt,
                    'n_step': args.n_step,
                    'smearing_steps': args.smearing_steps},
                   args.ckpt_save)
        print(f"  saved -> {args.ckpt_save}", flush=True)

    print(f"Collecting W for SNF...", flush=True)
    t0 = time.time()
    W_snf, d_snf = collect_W(flow_snf, pool, action, b0, args.nmeas, args.batch,
                              4, refresh)
    print(f"  N={len(W_snf)}  <W>={d_snf['W_mean']:.3f}  var(W)={d_snf['W_var']:.3f}"
          f"  dF={d_snf['dF']:.3f}  ESS_frac={d_snf['ESS_frac']:.4f}"
          f"  ({time.time()-t0:.0f}s)", flush=True)

    np.savez(args.out, W_ne=W_ne, W_snf=W_snf,
             diag_ne=np.array([d_ne], dtype=object),
             diag_snf=np.array([d_snf], dtype=object),
             config=np.array([{'L': L, 'beta0': b0, 'beta_tar': bt,
                                'n_step': args.n_step}], dtype=object))
    print(f"\nsaved -> {args.out}", flush=True)


if __name__ == '__main__':
    main()
