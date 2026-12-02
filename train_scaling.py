#!/usr/bin/env python3
"""
Train SNFs across a grid of (L, n_step), SAVE model weights, record the learned
smearing-parameter profile rho^(n), and evaluate ESS + observables.

Two studies (both produced by one grid):
  * rho scaling law (a la Bulgarelli-Cellini-Nada Fig.1): at FIXED L, vary
    n_step; the per-block rho^(n) should collapse onto one curve when plotted
    against n/n_step (analyze with analyze_rho.py).
  * size scaling: increase L (as large as feasible), n_step grows with V.

Checkpoints -> ckpts/snf_L{L}_ns{n}.pt ; rho profiles -> rho_profiles.json.
"""
import argparse, json, os, time, math
import torch
from snf_xy.physics import XYAction
from snf_xy.montecarlo import init_update
from snf_xy.smearing import XYStoutSmearing
from snf_xy.wolff import wolff_thermalize
from snf_xy import flow as fw
from snf_xy import runners

OBS = ['energy', 'mag', 'hel', 'vortex', 'chi', 'cv']


def rho_profile(flow):
    """Per-block rho^(n) (averaged over the two checkerboard sublattices)."""
    prof = []
    for layer in flow.layers:
        if isinstance(layer, XYStoutSmearing):
            vals = layer.print_parameters()  # [rho(sm,eo) ...] length smearing_steps*2
            prof.append(float(sum(vals) / len(vals)))
    return prof


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--device', type=str, default='cuda')
    p.add_argument('--dtype', type=str, default='float32')
    p.add_argument('--Ls', type=str, default='16')
    p.add_argument('--steps', type=str, default='8,16,32,64')
    p.add_argument('--auto_steps', action='store_true',
                   help="scale n_step by (L/L0)^2 across L")
    p.add_argument('--beta0', type=float, default=0.9)
    p.add_argument('--beta_tar', type=float, default=1.1)
    p.add_argument('--orsteps', type=int, default=1)
    p.add_argument('--smearing_steps', type=int, default=1)
    p.add_argument('--batch', type=int, default=256)
    p.add_argument('--pool', type=int, default=1024)
    p.add_argument('--N_era', type=int, default=120)
    p.add_argument('--N_epoch', type=int, default=6)
    p.add_argument('--base_lr', type=float, default=5e-3)
    p.add_argument('--refresh_every', type=int, default=4)
    p.add_argument('--nmeas', type=int, default=40)
    p.add_argument('--do_ref', action='store_true', help="also compute Wolff reference")
    p.add_argument('--ckpt_dir', type=str, default='ckpts')
    p.add_argument('--rho_json', type=str, default='rho_profiles.json')
    args = p.parse_args()

    dtype = torch.float64 if args.dtype == 'float64' else torch.float32
    torch.set_default_dtype(dtype)
    device = args.device if torch.cuda.is_available() else 'cpu'
    os.makedirs(args.ckpt_dir, exist_ok=True)

    action = XYAction(2)
    b0, bt = args.beta0, args.beta_tar
    Ls = [int(x) for x in args.Ls.split(',')]
    base_steps = [int(x) for x in args.steps.split(',')]
    L0 = Ls[0]

    rho_data = {}
    if os.path.exists(args.rho_json):
        with open(args.rho_json) as f:
            rho_data = json.load(f)

    for L in Ls:
        V = L * L
        steps = ([s * (L // L0) ** 2 for s in base_steps] if args.auto_steps else base_steps)
        nth = max(400, 12 * L)
        print(f"\n########## L={L} (V={V}) ##########  thermalizing prior pool "
              f"(beta0={b0}, n_therm={nth}) ...", flush=True)
        t0 = time.time()
        pool = wolff_thermalize(args.pool, L, b0, 1.0, device, dtype, n_therm=nth)
        print(f"  pool ready ({time.time()-t0:.0f}s)", flush=True)

        ref = None
        if args.do_ref:
            ref = runners.wolff_reference(L, bt, 1.0, device, dtype, pool=args.pool)
            print(f"  Wolff ref: E={ref['energy']:.4f} |m|={ref['mag']:.4f} "
                  f"chi={ref['chi']:.3f} cv={ref['cv']:.3f}", flush=True)

        for ns in steps:
            betas = torch.linspace(b0 + (bt - b0) / ns, bt, ns, device=device, dtype=dtype)
            update = init_update(L, L, 2, args.orsteps, device, dtype)

            def sf():
                return XYStoutSmearing(L, L, 2, device, dtype,
                                       smearing_steps=args.smearing_steps)
            flow = fw.make_SNF(betas, action, update, sf, device)
            opt = torch.optim.Adam(flow.parameters(), lr=args.base_lr)
            sched = torch.optim.lr_scheduler.ReduceLROnPlateau(
                opt, 'min', factor=0.8, patience=30, min_lr=1e-6)

            print(f"\n--- L={L} n_step={ns} : training "
                  f"({sum(p.numel() for p in flow.parameters())} params) ---", flush=True)
            t0 = time.time()
            hist, pool = runners.train_pooled(
                flow, pool, action, b0, opt, sched,
                args.N_era, args.N_epoch, args.batch, refresh_every=args.refresh_every,
                device=device)
            res, pool = runners.evaluate_pooled(
                flow, pool, action, b0, bt, args.nmeas, args.batch)

            prof = rho_profile(flow)
            line = (f"  done {time.time()-t0:.0f}s  ESS_frac={res['ESS_frac']:.4f} "
                    f"var(W)={res['work_var']:.3f}  E={res['energy']:.4f} "
                    f"|m|={res['mag']:.4f} chi={res['chi']:.3f} cv={res['cv']:.3f}")
            if ref is not None:
                mp = max(abs(res[k] - ref[k]) /
                         math.sqrt(res[k + '_err'] ** 2 + ref[k + '_err'] ** 2 + 1e-30)
                         for k in OBS)
                line += f"  maxpull={mp:.1f}"
            print(line, flush=True)
            print(f"  rho^(n) (first/mid/last): {prof[0]:.4f} / "
                  f"{prof[len(prof)//2]:.4f} / {prof[-1]:.4f}", flush=True)

            ckpt = os.path.join(args.ckpt_dir, f"snf_L{L}_ns{ns}.pt")
            torch.save({'flow_state': flow.state_dict(), 'rho_profile': prof,
                        'L': L, 'n_step': ns, 'beta0': b0, 'beta_tar': bt,
                        'smearing_steps': args.smearing_steps,
                        'ESS_frac': res['ESS_frac'], 'observables': {k: res[k] for k in OBS},
                        'history': hist}, ckpt)
            rho_data[f"L{L}_ns{ns}"] = {'L': L, 'n_step': ns, 'rho': prof,
                                        'ESS_frac': res['ESS_frac']}
            with open(args.rho_json, 'w') as f:
                json.dump(rho_data, f, indent=2)
            print(f"  saved {ckpt}", flush=True)

    print(f"\nAll done. rho profiles -> {args.rho_json}, weights -> {args.ckpt_dir}/")


if __name__ == '__main__':
    main()
