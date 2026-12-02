#!/usr/bin/env python3
"""
Weight (rho) scaling law for the XY SNF, a la Bulgarelli-Cellini-Nada Fig.1.

At FIXED L, train SNFs for several n_step using the FAST local NED kernel
(Metropolis+overrelaxation), so each flow converges quickly. Extract the
per-block smearing parameter rho^(n) and test whether rho^(n) collapses when
rescaled by n_step and plotted against n/n_step (i.e. rho^(n) ~ g(n/n_step)/n_step).

Saves weights to ckpts_rho/ and profiles to rho_scaling.json.
"""
import argparse, json, math, os, time
import torch
from snf_xy.physics import XYAction
from snf_xy.smearing import XYStoutSmearing
from snf_xy.mc_local import init_update_local, local_thermalize, local_sweep
from snf_xy.montecarlo import checkerboard_masks
from snf_xy import flow as fw


def rho_profile(flow):
    prof = []
    for layer in flow.layers:
        if isinstance(layer, XYStoutSmearing):
            v = layer.print_parameters()
            prof.append(float(sum(v) / len(v)))
    return prof


def train_one(flow, pool, action, beta0, masks, delta0, opt, sched,
              n_era, n_epoch, batch, refresh_every=4, log_every=40):
    t0 = time.time(); step = 0; hist = []
    for era in range(n_era):
        for ep in range(n_epoch):
            if step % refresh_every == 0:
                with torch.no_grad():
                    pool = local_sweep(pool, beta0, 1.0, delta0, masks, n_or=1)
            idx = torch.randint(0, pool.shape[0], (batch,), device=pool.device)
            x = pool[idx]; s0 = action(x, beta0).detach()
            opt.zero_grad()
            xo, w, st, q, lj, _ = flow(x, s0)
            loss = w.mean(); loss.backward(); opt.step()
            sched.step(loss.item())
            hist.append((loss.item(), w.var().item()))
            step += 1
        if era % log_every == 0 or era == n_era - 1:
            df, ess = flow.compute_metrics(w)
            print(f"    era {era:3d}: <W>={hist[-1][0]:.3f} varW={hist[-1][1]:.3f} "
                  f"ESS={ess.item():.4f} lr={opt.param_groups[0]['lr']:.1e} "
                  f"{time.time()-t0:.0f}s", flush=True)
    return pool, hist


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--device', type=str, default='cuda')
    p.add_argument('--dtype', type=str, default='float32')
    p.add_argument('--L', type=int, default=16)
    p.add_argument('--steps', type=str, default='8,16,32,64,128')
    p.add_argument('--beta0', type=float, default=0.9)
    p.add_argument('--beta_tar', type=float, default=1.1)
    p.add_argument('--n_or', type=int, default=1)
    p.add_argument('--batch', type=int, default=256)
    p.add_argument('--pool', type=int, default=1024)
    p.add_argument('--N_era', type=int, default=150)
    p.add_argument('--N_epoch', type=int, default=6)
    p.add_argument('--base_lr', type=float, default=6e-3)
    p.add_argument('--ckpt_dir', type=str, default='ckpts_rho')
    p.add_argument('--out', type=str, default='rho_scaling.json')
    args = p.parse_args()

    dtype = torch.float64 if args.dtype == 'float64' else torch.float32
    torch.set_default_dtype(dtype)
    device = args.device if torch.cuda.is_available() else 'cpu'
    os.makedirs(args.ckpt_dir, exist_ok=True)
    action = XYAction(2)
    L, b0, bt = args.L, args.beta0, args.beta_tar
    steps = [int(x) for x in args.steps.split(',')]
    masks = checkerboard_masks(L, L, device, dtype)
    delta0 = min(math.pi, 2.0 / max(b0, 0.2))

    print(f"rho-scaling @ L={L}: beta {b0}->{bt}, local kernel (n_or={args.n_or}), "
          f"n_step in {steps}", flush=True)
    pool = local_thermalize(args.pool, L, b0, 1.0, device, dtype,
                            n_therm=max(400, 15 * L), n_or=2)

    data = {}
    update = init_update_local(L, L, device, dtype, n_or=args.n_or)
    for ns in steps:
        betas = torch.linspace(b0 + (bt - b0) / ns, bt, ns, device=device, dtype=dtype)

        def sf():
            return XYStoutSmearing(L, L, 2, device, dtype, smearing_steps=1)
        flow = fw.make_SNF(betas, action, update, sf, device)
        opt = torch.optim.Adam(flow.parameters(), lr=args.base_lr)
        sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, 'min', factor=0.7,
                                                           patience=25, min_lr=1e-6)
        print(f"\n--- n_step={ns} ({sum(p.numel() for p in flow.parameters())} params) ---", flush=True)
        t0 = time.time()
        pool, hist = train_one(flow, pool, action, b0, masks, delta0, opt, sched,
                               args.N_era, args.N_epoch, args.batch)
        prof = rho_profile(flow)
        # final ESS
        with torch.no_grad():
            idx = torch.randint(0, pool.shape[0], (args.batch,), device=device)
            x = pool[idx]; s0 = action(x, b0)
            xo, w, st, q, lj, _ = flow(x, s0)
            _, ess = flow.compute_metrics(w)
        data[ns] = {'n_step': ns, 'rho': prof, 'ESS_frac': ess.item() / 1.0}
        torch.save({'flow_state': flow.state_dict(), 'rho_profile': prof,
                    'L': L, 'n_step': ns, 'beta0': b0, 'beta_tar': bt},
                   os.path.join(args.ckpt_dir, f'snf_L{L}_ns{ns}.pt'))
        with open(args.out, 'w') as f:
            json.dump({str(k): v for k, v in data.items()}, f, indent=2)
        print(f"  done {time.time()-t0:.0f}s  rho mid={prof[len(prof)//2]:.5f} "
              f"rho*ns={prof[len(prof)//2]*ns:.4f}  ESS={data[ns]['ESS_frac']:.3f}", flush=True)

    # ---- collapse table ----
    print("\n==== rho^(n) scaling: rho*n_step at fixed x=n/n_step ====")
    xs = [0.1, 0.25, 0.5, 0.75, 0.9]
    hdr = "x=n/ns".ljust(9) + "".join(f"ns={ns:<9}" for ns in steps)
    print(hdr)
    for x in xs:
        row = f"{x:<9.2f}"
        for ns in steps:
            rho = data[ns]['rho']; idx = min(ns - 1, max(0, int(round(x * ns)) - 1))
            row += f"{rho[idx]*ns:<12.4f}"
        print(row)
    print("(collapse => rows ~constant across n_step, i.e. rho ~ 1/n_step)")
    print("raw rho mid: " + "  ".join(f"ns{ns}:{data[ns]['rho'][ns//2]:.5f}" for ns in steps))
    print("ESS_frac:    " + "  ".join(f"ns{ns}:{data[ns]['ESS_frac']:.3f}" for ns in steps))


if __name__ == '__main__':
    main()
