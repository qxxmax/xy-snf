#!/usr/bin/env python3
"""
Clean SNF-effectiveness ablation: at FIXED n_step, same prior, same MC kernel
(fast local Metropolis+overrelax), same protocol, compare
    NE-MCMC  (no learnable layers)   vs   SNF (trained masked-stout smearing).
If ESS_SNF > ESS_NE at equal n_step AND both reweight to the same (unbiased)
observables as a direct local-MC reference, the SNF/smearing is doing real work.
"""
import argparse, math, time, torch
from snf_xy.physics import XYAction
from snf_xy import physics as P
from snf_xy.smearing import XYStoutSmearing
from snf_xy.mc_local import init_update_local, local_thermalize, local_sweep, local_reference
from snf_xy.montecarlo import checkerboard_masks
from snf_xy import flow as fw
from snf_xy import runners

OBS = ['energy', 'mag', 'chi', 'cv', 'vortex']


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--device', type=str, default='cuda')
    p.add_argument('--dtype', type=str, default='float32')
    p.add_argument('--L', type=int, default=16)
    p.add_argument('--beta0', type=float, default=0.85)
    p.add_argument('--beta_tar', type=float, default=1.25)
    p.add_argument('--steps', type=str, default='6,8,12')
    p.add_argument('--smearing_steps', type=int, default=3)
    p.add_argument('--n_or', type=int, default=1)
    p.add_argument('--batch', type=int, default=384)
    p.add_argument('--pool', type=int, default=1536)
    p.add_argument('--N_era', type=int, default=120)
    p.add_argument('--N_epoch', type=int, default=6)
    p.add_argument('--base_lr', type=float, default=4e-3)
    p.add_argument('--nmeas', type=int, default=60)
    args = p.parse_args()

    dtype = torch.float64 if args.dtype == 'float64' else torch.float32
    torch.set_default_dtype(dtype)
    device = args.device if torch.cuda.is_available() else 'cpu'
    action = XYAction(2)
    L, b0, bt = args.L, args.beta0, args.beta_tar
    steps = [int(x) for x in args.steps.split(',')]
    update = init_update_local(L, L, device, dtype, n_or=args.n_or)

    print(f"SNF ablation @ L={L}: beta {b0}->{bt}, local kernel(n_or={args.n_or}), "
          f"smearing_steps={args.smearing_steps}")
    pool = local_thermalize(args.pool, L, b0, 1.0, device, dtype,
                            n_therm=max(400, 15 * L), n_or=2)
    ref = local_reference(L, bt, 1.0, device, dtype, pool=2048)
    print(f"local-MC ref @ beta_tar: E={ref['energy']:.4f} |m|={ref['mag']:.4f} "
          f"chi={ref['chi']:.3f} cv={ref['cv']:.3f}\n")
    print(f"{'nstep':>6}{'method':>9}{'ESSf':>8}{'var(W)':>9}{'E':>9}{'|m|':>8}"
          f"{'chi':>8}{'cv':>8}{'maxpull':>8}")

    for ns in steps:
        betas = torch.linspace(b0 + (bt - b0) / ns, bt, ns, device=device, dtype=dtype)

        # --- NE-MCMC (no smearing) ---
        flow_ne = fw.make_NED(betas, action, update, device)
        res_ne, pool = runners.evaluate_pooled(flow_ne, pool, action, b0, bt,
                                                args.nmeas, args.batch)
        mp_ne = max(abs(res_ne[k] - ref[k]) /
                    math.sqrt(res_ne[k+'_err']**2 + ref[k+'_err']**2 + 1e-30) for k in OBS)
        print(f"{ns:>6}{'NE-MCMC':>9}{res_ne['ESS_frac']:>8.4f}{res_ne['work_var']:>9.3f}"
              f"{res_ne['energy']:>9.4f}{res_ne['mag']:>8.4f}{res_ne['chi']:>8.3f}"
              f"{res_ne['cv']:>8.3f}{mp_ne:>8.1f}")

        # --- SNF (trained smearing) ---
        def sf():
            return XYStoutSmearing(L, L, 2, device, dtype, smearing_steps=args.smearing_steps)
        flow_snf = fw.make_SNF(betas, action, update, sf, device)
        opt = torch.optim.Adam(flow_snf.parameters(), lr=args.base_lr)
        sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, 'min', factor=0.85,
                                                           patience=60, min_lr=5e-5)
        masks = checkerboard_masks(L, L, device, dtype)
        delta0 = min(math.pi, 2.0 / max(b0, 0.2))
        refresh = lambda pl, b, j: local_sweep(pl, b, j, delta0, masks, n_or=1)
        _, pool = runners.train_pooled(flow_snf, pool, action, b0, opt, sched,
                                       args.N_era, args.N_epoch, args.batch,
                                       refresh_every=4, device=device, log_every=10000,
                                       refresh_sweep=refresh)
        res_snf, pool = runners.evaluate_pooled(flow_snf, pool, action, b0, bt,
                                                args.nmeas, args.batch)
        mp_snf = max(abs(res_snf[k] - ref[k]) /
                     math.sqrt(res_snf[k+'_err']**2 + ref[k+'_err']**2 + 1e-30) for k in OBS)
        gain = res_snf['ESS_frac'] / max(res_ne['ESS_frac'], 1e-12)
        print(f"{ns:>6}{'SNF':>9}{res_snf['ESS_frac']:>8.4f}{res_snf['work_var']:>9.3f}"
              f"{res_snf['energy']:>9.4f}{res_snf['mag']:>8.4f}{res_snf['chi']:>8.3f}"
              f"{res_snf['cv']:>8.3f}{mp_snf:>8.1f}   ESS gain x{gain:.2f}")


if __name__ == '__main__':
    main()
