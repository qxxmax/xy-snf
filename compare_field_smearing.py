#!/usr/bin/env python3
"""Compare three smearing variants at fixed (L, beta_window):
  (1) NN1-only single-shell
  (2) Multi-shell O(2)         (XYStoutSmearingO2)
  (3) Multi-shell field-dep    (XYStoutSmearingO2Field, rho_k(R))
"""
import argparse, math, time, os, json
import numpy as np
import torch
from snf_xy.physics import XYAction
from snf_xy.mc_local import init_update_local, local_thermalize, local_sweep
from snf_xy.montecarlo import checkerboard_masks
from snf_xy.smearing import XYStoutSmearing
from snf_xy.smearing_o2 import XYStoutSmearingO2
from snf_xy.smearing_o2_field import XYStoutSmearingO2Field
from snf_xy import flow as fw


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


def train_one(label, factory, action, pool, betas, b0, refresh, args, device):
    flow = factory()
    n_params = sum(p.numel() for p in flow.parameters())
    opt = torch.optim.Adam(flow.parameters(), lr=args.base_lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt,
                        T_max=args.N_era * args.N_epoch,
                        eta_min=args.base_lr * 0.05)
    t0 = time.time(); step = 0
    history = {'era': [], 'loss': [], 'varW': [], 'ESS': []}
    for era in range(args.N_era):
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
        with torch.no_grad():
            df, ess = flow.compute_metrics(w)
        history['era'].append(era); history['loss'].append(loss.item())
        history['varW'].append(w.var().item()); history['ESS'].append(ess.item())
        if era % args.log_every == 0 or era == args.N_era - 1:
            print(f"  [{label}] era {era:3d}: <W>={loss.item():.3f} "
                  f"varW={w.var().item():.3f} ESS={ess.item():.4f} "
                  f"{time.time()-t0:.0f}s", flush=True)
    train_t = time.time() - t0
    W, pool = collect_W(flow, pool, action, b0, refresh, args.n_meas, args.batch)
    var_W = float(W.var()); mean_W = float(W.mean())
    lw = -W; lw -= lw.max()
    wn = np.exp(lw); wn /= wn.sum()
    ess = float((wn.sum() ** 2) / (wn ** 2).sum() / len(W))
    return {'history': history, 'eval_W_mean': mean_W, 'eval_W_var': var_W,
            'eval_ESS_frac': ess, 'train_time_s': train_t,
            'n_params': n_params}, pool


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--device', type=str, default='cuda')
    ap.add_argument('--L', type=int, default=32)
    ap.add_argument('--beta0', type=float, default=1.20)
    ap.add_argument('--beta_tar', type=float, default=1.60)
    ap.add_argument('--n_step', type=int, default=64)
    ap.add_argument('--smearing_steps', type=int, default=2)
    ap.add_argument('--n_or', type=int, default=2)
    ap.add_argument('--batch', type=int, default=96)
    ap.add_argument('--pool', type=int, default=384)
    ap.add_argument('--N_era', type=int, default=30)
    ap.add_argument('--N_epoch', type=int, default=6)
    ap.add_argument('--base_lr', type=float, default=3e-3)
    ap.add_argument('--n_meas', type=int, default=30)
    ap.add_argument('--log_every', type=int, default=5)
    ap.add_argument('--shells', type=str, default='NN1,NN4')
    ap.add_argument('--rho_max', type=float, default=0.24)
    ap.add_argument('--hidden', type=int, default=8)
    ap.add_argument('--out', type=str, default='compare_field.json')
    args = ap.parse_args()

    dtype = torch.float32; torch.set_default_dtype(dtype)
    device = args.device if torch.cuda.is_available() else 'cpu'
    L, b0, bt = args.L, args.beta0, args.beta_tar
    print(f"\n=== 3-way smearing comparison @ L={L}, beta {b0}->{bt}, "
          f"ms={args.smearing_steps}, shells={args.shells} ===")
    action = XYAction(2)
    update = init_update_local(L, L, device, dtype, n_or=args.n_or)
    masks = checkerboard_masks(L, L, device, dtype)
    delta0 = min(math.pi, 2.0 / max(b0, 0.2))
    pool = local_thermalize(args.pool, L, b0, 1.0, device, dtype,
                              n_therm=max(800, 30 * L), n_or=2)
    refresh = lambda pl, b: local_sweep(pl, b, 1.0, delta0, masks, n_or=1)
    betas = torch.linspace(b0 + (bt - b0) / args.n_step, bt, args.n_step,
                            device=device, dtype=dtype)
    shells_t = tuple(args.shells.split(','))

    out = {'L': L, 'beta0': b0, 'beta_tar': bt, 'n_step': args.n_step,
            'methods': {}}
    print("\n[1] NN1 single-shell ...")
    def f1():
        def sf():
            return XYStoutSmearing(L, L, 2, device, dtype,
                                      smearing_steps=args.smearing_steps,
                                      rho_max=args.rho_max)
        return fw.make_SNF(betas, action, update, sf, device)
    out['methods']['NN1'], pool = train_one('NN1', f1, action, pool, betas, b0,
                                                refresh, args, device)
    print("\n[2] Multi-shell O(2) const-rho ...")
    def f2():
        def sf():
            return XYStoutSmearingO2(L, L, 2, device, dtype,
                                        smearing_steps=args.smearing_steps,
                                        shells=shells_t,
                                        rho_max_total=args.rho_max)
        return fw.make_SNF(betas, action, update, sf, device)
    out['methods']['O2_const'], pool = train_one('O2', f2, action, pool, betas,
                                                      b0, refresh, args, device)
    print("\n[3] Multi-shell O(2) field-dep rho(R) ...")
    def f3():
        def sf():
            return XYStoutSmearingO2Field(L, L, 2, device, dtype,
                                              smearing_steps=args.smearing_steps,
                                              shells=shells_t,
                                              rho_max_total=args.rho_max,
                                              hidden=args.hidden)
        return fw.make_SNF(betas, action, update, sf, device)
    out['methods']['O2_field'], pool = train_one('O2-f', f3, action, pool, betas,
                                                       b0, refresh, args, device)

    print("\n=== summary ===")
    print(f"{'method':<12s}  {'n_params':>9s}  {'varW':>9s}  {'ESS_frac':>9s}  {'time':>7s}")
    for name, r in out['methods'].items():
        print(f"{name:<12s}  {r['n_params']:>9d}  {r['eval_W_var']:>9.3f}  "
              f"{r['eval_ESS_frac']:>9.5f}  {r['train_time_s']:>6.0f}s")
    with open(args.out, 'w') as f:
        json.dump(out, f, indent=2)
    print(f"\nsaved -> {args.out}")


if __name__ == '__main__':
    main()
