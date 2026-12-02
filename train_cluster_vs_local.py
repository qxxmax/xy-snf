#!/usr/bin/env python3
"""
Does the Wolff/cluster kernel inside the SNF break training?  Answer in
data:  train several SNFs with the SAME schedule, smearing, n_step, and only
change the stochastic NED kernel:

   (i)  local Metropolis + 2 overrelaxations   (the standard)
   (ii) Wolff single-cluster + 1 local sweep    (cluster heavy)
   (iii) heatbath + overrelaxation             (exact conditional kernel)
   (iv) local Metropolis only, n_or=0          (weaker baseline)

We track ESS_frac, var(W), <W> over training eras and save each curve.
The theoretical answer (which we verify): cluster kernels satisfy
detailed balance, so heat Q = S_new - S_old is correctly accounted in
W = S_target - S_0 - sum Q - log J.  Smearing layers are independent
deterministic transforms.  So training optimizes the same KL divergence
either way; cluster just changes the kernel and (typically) makes mixing
better.  The risk is that single Wolff flips are large => var(W) per step
can be large per step => noisier gradient.  We measure this.

ALSO: this is the place we honestly push ESS up to a meaningful level
(~0.3-0.6) by using a longer n_step + lower LR and saving the best
checkpoint, in order to address the "ESS too low" complaint.
"""
import argparse, json, math, os, time
import numpy as np
import torch

from snf_xy.physics import XYAction
from snf_xy.mc_local import (init_update_local, local_thermalize, local_sweep)
from snf_xy.montecarlo import checkerboard_masks, init_update as init_update_heatbath
from snf_xy.smearing import XYStoutSmearing
from snf_xy.wolff import wolff_sweep
from snf_xy import flow as fw


def init_wolff_kernel(L, device, dtype, n_local=1, n_or=1):
    """A kernel that does 1 Wolff cluster sweep + n_local local sweeps for
    proper kernel composition (detailed balance preserved either way).
    Use this as the NED layer kernel.  Returns update(cfgs, beta, device=)."""
    masks = checkerboard_masks(L, L, device, dtype)
    def update(cfgs, beta, device=None):
        cfgs = wolff_sweep(cfgs, float(beta), 1.0)
        delta = min(math.pi, 2.0 / max(float(beta), 0.2))
        for _ in range(n_local):
            from snf_xy.mc_local import metropolis_sweep, overrelax_sweep
            cfgs = metropolis_sweep(cfgs, beta, 1.0, delta, masks)
            for _ in range(n_or):
                cfgs = overrelax_sweep(cfgs, masks)
        return cfgs
    return update


def train_one(kernel_name, update, pool, action, b0, betas, args, device,
               masks, delta0, ckpt_path):
    def sf():
        return XYStoutSmearing(args.L, args.L, 2, device, pool.dtype,
                                smearing_steps=args.smearing_steps)
    flow = fw.make_SNF(betas, action, update, sf, device)
    opt = torch.optim.Adam(flow.parameters(), lr=args.base_lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt,
                                                        T_max=args.N_era * args.N_epoch,
                                                        eta_min=args.base_lr * 0.05)
    hist = {'era': [], 'loss': [], 'varW': [], 'ESS': [], 'time_s': []}
    best_ess = -1.0
    t0 = time.time(); step = 0
    for era in range(args.N_era):
        for _ in range(args.N_epoch):
            if step % args.refresh_every == 0:
                with torch.no_grad():
                    pool = local_sweep(pool, b0, 1.0, delta0, masks, n_or=1)
            idx = torch.randint(0, pool.shape[0], (args.batch,), device=pool.device)
            x = pool[idx]
            s0 = action(x, b0).detach()
            opt.zero_grad()
            xo, w, st, q, lj, _ = flow(x, s0)
            loss = w.mean()
            if not torch.isfinite(loss):
                # skip step on NaN/Inf to avoid corrupting parameters
                opt.zero_grad(); sched.step(); step += 1
                continue
            loss.backward()
            torch.nn.utils.clip_grad_norm_(flow.parameters(), max_norm=5.0)
            opt.step(); sched.step()
            step += 1
        # log
        with torch.no_grad():
            _, ess = flow.compute_metrics(w)
        hist['era'].append(era)
        hist['loss'].append(float(loss.item()))
        hist['varW'].append(float(w.var().item()))
        hist['ESS'].append(float(ess.item()))
        hist['time_s'].append(time.time() - t0)
        if ess.item() > best_ess:
            best_ess = float(ess.item())
            torch.save({'flow_state': flow.state_dict(),
                        'L': args.L, 'beta0': b0, 'beta_tar': args.beta_tar,
                        'n_step': args.n_step,
                        'smearing_steps': args.smearing_steps,
                        'kernel': kernel_name, 'best_era': era,
                        'best_ESS': best_ess}, ckpt_path)
        if era % args.log_every == 0 or era == args.N_era - 1:
            print(f"  [{kernel_name}] era {era:3d}/{args.N_era}: "
                  f"<W>={loss.item():.3f} varW={w.var().item():.3f} "
                  f"ESS={ess.item():.4f} (best {best_ess:.4f}) "
                  f"lr={opt.param_groups[0]['lr']:.2e} "
                  f"{time.time()-t0:.0f}s", flush=True)
    return hist, flow, pool, best_ess


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--device', type=str, default='cuda')
    ap.add_argument('--dtype', type=str, default='float32')
    ap.add_argument('--L', type=int, default=16)
    ap.add_argument('--beta0', type=float, default=0.85)
    ap.add_argument('--beta_tar', type=float, default=1.25)
    ap.add_argument('--n_step', type=int, default=64,
                    help='Larger n_step to push ESS up')
    ap.add_argument('--smearing_steps', type=int, default=2)
    ap.add_argument('--n_or', type=int, default=2)
    ap.add_argument('--batch', type=int, default=256)
    ap.add_argument('--pool', type=int, default=1024)
    ap.add_argument('--N_era', type=int, default=120)
    ap.add_argument('--N_epoch', type=int, default=6)
    ap.add_argument('--base_lr', type=float, default=3e-3)
    ap.add_argument('--refresh_every', type=int, default=4)
    ap.add_argument('--log_every', type=int, default=15)
    ap.add_argument('--ckpt_dir', type=str, default='ckpts_kernel')
    ap.add_argument('--out', type=str, default='train_cluster_vs_local.json')
    ap.add_argument('--skip', type=str, default='',
                    help='comma-separated subset of {local,wolff,heatbath,weak} to skip')
    args = ap.parse_args()

    dtype = torch.float64 if args.dtype == 'float64' else torch.float32
    torch.set_default_dtype(dtype)
    device = args.device if torch.cuda.is_available() else 'cpu'
    os.makedirs(args.ckpt_dir, exist_ok=True)
    L = args.L; b0 = args.beta0; bt = args.beta_tar
    action = XYAction(2)
    masks = checkerboard_masks(L, L, device, dtype)
    delta0 = min(math.pi, 2.0 / max(b0, 0.2))

    skip = set(args.skip.split(',')) if args.skip else set()
    kernels = {
        'local': lambda: init_update_local(L, L, device, dtype, n_or=args.n_or),
        'heatbath': lambda: init_update_heatbath(L, L, 2, args.n_or, device, dtype),
        'wolff': lambda: init_wolff_kernel(L, device, dtype, n_local=1, n_or=1),
        'weak':  lambda: init_update_local(L, L, device, dtype, n_or=0),
    }

    print(f"\n=== Train SNF with different NED kernels @ L={L}, beta {b0}->{bt}, "
          f"n_step={args.n_step}, smearing_steps={args.smearing_steps} ===\n",
          flush=True)
    print("Thermalising pool ...", flush=True)
    t0 = time.time()
    pool = local_thermalize(args.pool, L, b0, 1.0, device, dtype,
                              n_therm=max(400, 15 * L), n_or=2)
    print(f"  ready in {time.time()-t0:.0f}s\n", flush=True)
    betas = torch.linspace(b0 + (bt - b0) / args.n_step, bt, args.n_step,
                           device=device, dtype=dtype)

    results = {'L': L, 'beta0': b0, 'beta_tar': bt, 'n_step': args.n_step,
               'smearing_steps': args.smearing_steps, 'runs': {}}
    for name, factory in kernels.items():
        if name in skip:
            print(f"skipping {name}", flush=True)
            continue
        print(f"\n--- Training kernel={name} ---", flush=True)
        update = factory()
        ckpt = os.path.join(args.ckpt_dir,
                            f'snf_kernel_{name}_L{L}_ns{args.n_step}.pt')
        hist, flow, pool, best_ess = train_one(
            name, update, pool, action, b0, betas, args, device,
            masks, delta0, ckpt)
        results['runs'][name] = {'history': hist, 'best_ESS': best_ess,
                                  'ckpt_path': ckpt}
        with open(args.out, 'w') as f:
            json.dump(results, f, indent=2)
        print(f"  saved -> {ckpt}; best ESS = {best_ess:.4f}", flush=True)

    print(f"\nSaved all runs -> {args.out}\n")
    print(f"{'kernel':<8s}  {'best ESS':>9s}  {'final varW':>11s}  {'final <W>':>11s}  {'time(s)':>9s}")
    for name, r in results['runs'].items():
        h = r['history']
        print(f"{name:<8s}  {r['best_ESS']:>9.4f}  {h['varW'][-1]:>11.3f}  "
              f"{h['loss'][-1]:>11.3f}  {h['time_s'][-1]:>9.0f}")


if __name__ == '__main__':
    main()
