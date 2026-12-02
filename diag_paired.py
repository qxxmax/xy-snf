#!/usr/bin/env python3
"""Paired SNF vs NE-MCMC diagnostic sampler for the 2D XY model.

Produces TIME-ORDERED per-pass data under an IDENTICAL annealing schedule and
SHARED prior batches (same seed -> same pool refresh + same draw indices), so
that everything Hartmut asked for can be derived downstream from one set of
dumps:
  * autocorrelation / tau_int of each observable, and of the reweighted
    contribution  w_i (O_i - <O>_w)   [pyerrors or snf_xy.uwerr],
  * block-jackknife errors and the error ratio  R_O = sigma_SNF / sigma_NE,
  * cost-normalized efficiency  C_O = GPU_hours * sigma_O^2,
  * timing decomposition (train vs sampling).

XY observables (analogues of plaquette / Polyakov / fluctuation):
  energy density E/V, magnetization |m|, vortex density rho_v;
  chi is built downstream from the |m| series ( chi = beta V Var(|m|) ).

Output per L: diag_paired_L{L}.npz  with, for method in {NE, SNF}:
  <m>_W, <m>_logw, <m>_energy, <m>_mag, <m>_vortex  of shape (n_pass, batch),
  <m>_wall (n_pass,), <m>_sample_wall_s, plus meta (L, beta0, beta_tar, batch,
  n_pass, n_gpu, train_time_s).
"""
import argparse, math, os, time
import numpy as np
import torch

from snf_xy.physics import XYAction, energy_density, magnetization, vortex_density
from snf_xy.mc_local import init_update_local, local_thermalize, local_sweep
from snf_xy.montecarlo import checkerboard_masks
from snf_xy.smearing import XYStoutSmearing
from snf_xy.smearing_o2 import XYStoutSmearingO2
from snf_xy import flow as fw


def load_flow_from_ckpt(ckpt_path, action, betas, update, device, dtype):
    sd = torch.load(ckpt_path, map_location=device, weights_only=False)
    L = sd['L']; ms = sd['smearing_steps']; rho_max = sd.get('rho_max', 0.24)
    method = sd.get('method', 'O2')
    if method == 'O2':
        shells = tuple(sd['shells'].split(','))
        def sf():
            return XYStoutSmearingO2(L, L, 2, device, dtype, smearing_steps=ms,
                                     shells=shells, rho_max_total=rho_max)
    else:
        def sf():
            return XYStoutSmearing(L, L, 2, device, dtype, smearing_steps=ms,
                                   rho_max=rho_max)
    flow = fw.make_SNF(betas, action, update, sf, device)
    flow.load_state_dict(sd['flow_state'])
    return flow


def train_snf(action, betas, b0, update, refresh, pool0, L, device, dtype, args):
    shells = tuple(args.shells.split(','))
    def sf():
        return XYStoutSmearingO2(L, L, 2, device, dtype,
                                 smearing_steps=args.smearing_steps,
                                 shells=shells, rho_max_total=args.rho_max)
    flow = fw.make_SNF(betas, action, update, sf, device)
    opt = torch.optim.Adam(flow.parameters(), lr=args.base_lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, T_max=args.N_era * args.N_epoch, eta_min=args.base_lr * 0.05)
    pool = pool0.clone(); step = 0; t0 = time.time()
    for era in range(args.N_era):
        for _ in range(args.N_epoch):
            if step % 4 == 0:
                pool = refresh(pool, b0)
            idx = torch.randint(0, pool.shape[0], (args.batch,), device=device)
            x = pool[idx]; s0 = action(x, b0).detach()
            opt.zero_grad()
            xo, w, *_ = flow(x, s0)
            loss = w.mean()
            if torch.isfinite(loss):
                loss.backward()
                torch.nn.utils.clip_grad_norm_(flow.parameters(), 5.0)
                opt.step()
            sched.step(); step += 1
    return flow, time.time() - t0


@torch.no_grad()
def run_stream(flow, pool0, action, b0, refresh, n_pass, batch, device, seed):
    """Time-ordered stream: advance the shared prior by one refresh sweep per
    pass (induces the inter-pass autocorrelation), draw a batch, push it through
    `flow`, record per-trajectory observables and work. The seed reset makes the
    pool-refresh and draw indices identical across methods (paired prior)."""
    torch.manual_seed(seed)
    pool = pool0.clone()
    W = np.empty((n_pass, batch), np.float64)
    E = np.empty_like(W); M = np.empty_like(W); Vx = np.empty_like(W)
    wall = np.empty(n_pass, np.float64); t0 = time.time()
    for p in range(n_pass):
        pool = refresh(pool, b0)
        idx = torch.randint(0, pool.shape[0], (batch,), device=device)
        x = pool[idx]; s0 = action(x, b0)
        xo, w, *_ = flow(x, s0)
        W[p] = w.detach().cpu().numpy()
        E[p] = energy_density(xo).cpu().numpy()
        M[p] = magnetization(xo).cpu().numpy()
        Vx[p] = vortex_density(xo).cpu().numpy()
        wall[p] = time.time() - t0
    return dict(W=W, logw=-W, energy=E, mag=M, vortex=Vx, wall=wall)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--Ls', default='16,32,64,128')
    ap.add_argument('--beta_tar', type=float, default=1.12)
    ap.add_argument('--gap', type=float, default=0.10)
    ap.add_argument('--n_step', type=int, default=64)
    ap.add_argument('--smearing_steps', type=int, default=2)
    ap.add_argument('--n_or', type=int, default=2)
    ap.add_argument('--batch', type=int, default=64)
    ap.add_argument('--pool', type=int, default=256)
    ap.add_argument('--n_pass', type=int, default=400,
                    help='number of time-ordered passes (trajectories) per method')
    ap.add_argument('--N_era', type=int, default=20)
    ap.add_argument('--N_epoch', type=int, default=6)
    ap.add_argument('--base_lr', type=float, default=3e-3)
    ap.add_argument('--rho_max', type=float, default=0.24)
    ap.add_argument('--shells', default='NN1,NN4')
    ap.add_argument('--ckpt_tmpl',
                    default='ckpts_matrix_L{L}/snf_O2_L{L}_bt{bt:.3f}_g{gap:.3f}.pt',
                    help='if the ckpt exists it is loaded; otherwise SNF is trained')
    ap.add_argument('--n_gpu', type=int, default=1, help='for GPU-hours bookkeeping')
    ap.add_argument('--seed', type=int, default=1234)
    ap.add_argument('--device', default='cuda')
    ap.add_argument('--out_tmpl', default='diag_paired_L{L}.npz')
    args = ap.parse_args()

    dtype = torch.float32; torch.set_default_dtype(dtype)
    device = args.device if torch.cuda.is_available() else 'cpu'
    action = XYAction(2)

    for L in [int(x) for x in args.Ls.split(',')]:
        b0 = args.beta_tar - args.gap
        delta0 = min(math.pi, 2.0 / max(b0, 0.2))
        masks = checkerboard_masks(L, L, device, dtype)
        pool0 = local_thermalize(args.pool, L, b0, 1.0, device, dtype,
                                 n_therm=max(800, 30 * L), n_or=2)
        refresh = lambda pl, b: local_sweep(pl, b, 1.0, delta0, masks, n_or=1)
        betas = torch.linspace(b0 + args.gap / args.n_step, args.beta_tar,
                               args.n_step, device=device, dtype=dtype)
        update = init_update_local(L, L, device, dtype, n_or=args.n_or)

        ckpt = args.ckpt_tmpl.format(L=L, bt=args.beta_tar, gap=args.gap)
        if os.path.exists(ckpt):
            flow_snf = load_flow_from_ckpt(ckpt, action, betas, update, device, dtype)
            train_t = float('nan')
            print(f"L={L}: loaded SNF ckpt {ckpt}", flush=True)
        else:
            flow_snf, train_t = train_snf(action, betas, b0, update, refresh,
                                          pool0, L, device, dtype, args)
            print(f"L={L}: trained SNF in {train_t:.0f}s (no ckpt found)", flush=True)
        flow_ne = fw.make_NED(betas, action, update, device)

        res = {}
        for name, flow in [('NE', flow_ne), ('SNF', flow_snf)]:
            t0 = time.time()
            d = run_stream(flow, pool0, action, b0, refresh,
                           args.n_pass, args.batch, device, args.seed)
            d['sample_wall_s'] = time.time() - t0
            res[name] = d
            print(f"  {name}: n_pass={args.n_pass} batch={args.batch} "
                  f"sample={d['sample_wall_s']:.0f}s", flush=True)

        out = args.out_tmpl.format(L=L)
        np.savez_compressed(
            out, L=L, beta0=b0, beta_tar=args.beta_tar, gap=args.gap,
            batch=args.batch, n_pass=args.n_pass, n_gpu=args.n_gpu,
            train_time_s=train_t,
            **{f'{name}_{k}': res[name][k]
               for name in ('NE', 'SNF')
               for k in ('W', 'logw', 'energy', 'mag', 'vortex', 'wall',
                         'sample_wall_s')})
        print(f"  saved -> {out}", flush=True)


if __name__ == '__main__':
    main()
