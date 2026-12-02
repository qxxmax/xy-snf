#!/usr/bin/env python3
"""
SNF for the 2D XY model -- entry point. Structured after snf_su3/main_snf.py.

Flow in beta: a Wolff-sampled prior at beta0 is driven out of equilibrium to a
target beta_tar through `beta_steps` blocks. Each block is a learnable masked
XY-stout smearing layer followed by a stochastic heatbath+overrelaxation update
(NED). Observables of the target theory are obtained by reweighting with e^{-W}.

Examples:
  # purely stochastic NE-MCMC (no learnable layers)
  python main_snf_xy.py --L 16 --beta0 0.9 --beta_tar 1.1 --beta_steps 16 \
         --stochastic --measures

  # trained SNF
  python main_snf_xy.py --L 16 --beta0 0.9 --beta_tar 1.1 --beta_steps 16 \
         --training --N_era 200 --N_epoch 20 --measures
"""

import argparse
import torch

from snf_xy.physics import XYAction
from snf_xy.montecarlo import init_update
from snf_xy.distributions import PriorXY
from snf_xy.smearing import XYStoutSmearing
from snf_xy import flow as fw
from snf_xy import runners


def build_argparser():
    p = argparse.ArgumentParser()
    # Lattice
    p.add_argument('--D', type=int, default=2)
    p.add_argument('--L', type=int, default=16)
    # Flow in beta
    p.add_argument('--beta0', type=float, default=0.9)
    p.add_argument('--beta_tar', type=float, default=1.1)
    p.add_argument('--beta_steps', type=int, default=16)
    p.add_argument('--J', type=float, default=1.0)
    # Prior (Wolff)
    p.add_argument('--prior_thsteps', type=int, default=100)
    p.add_argument('--prior_mcsteps', type=int, default=2)
    # MC kernel
    p.add_argument('--stochastic', action='store_true',
                   help="Pure NE-MCMC (no learnable smearing layers)")
    p.add_argument('--orsteps', type=int, default=1)
    p.add_argument('--updates_per_step', type=int, default=1)
    # Smearing
    p.add_argument('--smearing_steps', type=int, default=1)
    p.add_argument('--rho_max', type=float, default=0.24)
    p.add_argument('--rho_init', type=float, default=0.01)
    # Training
    p.add_argument('--training', action='store_true')
    p.add_argument('--base_lr', type=float, default=2e-3)
    p.add_argument('--N_era', type=int, default=200)
    p.add_argument('--N_epoch', type=int, default=20)
    p.add_argument('--batch_size', type=int, default=128)
    p.add_argument('--patience', type=int, default=50)
    p.add_argument('--min_lr', type=float, default=1e-6)
    p.add_argument('--sched_scale', type=float, default=0.8)
    # Measurement
    p.add_argument('--measures', action='store_true')
    p.add_argument('--nmeas', type=int, default=200)
    p.add_argument('--wolff_ref', action='store_true',
                   help="Also measure observables with direct Wolff at beta_tar")
    p.add_argument('--wolff_ref_pool', type=int, default=4096)
    p.add_argument('--device', type=str, default=None)
    p.add_argument('--dtype', type=str, default='float64',
                   choices=['float32', 'float64'])
    p.add_argument('--seed', type=int, default=0)
    return p


def main():
    args = build_argparser().parse_args()
    torch.manual_seed(args.seed)

    dtype = torch.float64 if args.dtype == 'float64' else torch.float32
    torch.set_default_dtype(dtype)
    if args.device is not None:
        device = args.device
    else:
        device = 'cuda' if torch.cuda.is_available() else 'cpu'

    D, L = args.D, args.L
    b0, bf = args.beta0, args.beta_tar
    bs = args.batch_size

    print("=" * 64)
    print("SNF for 2D XY model (snf_su3-style, Wolff prior)")
    print(f"  D={D}  L={L}  beta0={b0} -> beta_tar={bf}  steps={args.beta_steps}")
    print(f"  kernel={'NE-MCMC' if args.stochastic else 'SNF'}  "
          f"orsteps={args.orsteps}  smearing_steps={args.smearing_steps}")
    print(f"  device={device}  dtype={args.dtype}  batch_size={bs}")
    print("=" * 64)

    action = XYAction(D)
    update = init_update(L, L, D, args.orsteps, device, dtype)
    prior = PriorXY((bs, L, L), action, b0, args.prior_thsteps,
                    args.prior_mcsteps, device, dtype, args.J)

    betas = torch.linspace(b0 + (bf - b0) / args.beta_steps, bf, args.beta_steps,
                           device=device, dtype=dtype)
    print("intermediate betas:", betas.detach().cpu().numpy())

    if args.stochastic:
        flow = fw.make_NED(betas, action, update, device,
                           nupdates=args.updates_per_step)
        training = False
    else:
        def smearing_factory():
            return XYStoutSmearing(L, L, D, device, dtype,
                                   smearing_steps=args.smearing_steps,
                                   rho_max=args.rho_max, rho_init=args.rho_init)
        flow = fw.make_SNF(betas, action, update, smearing_factory, device,
                           nupdates=args.updates_per_step)
        training = args.training

    n_params = sum(p.numel() for p in flow.parameters())
    print(f"  learnable parameters: {n_params}")

    if training:
        optimizer = torch.optim.Adam(flow.parameters(), lr=args.base_lr)
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, 'min', factor=args.sched_scale,
            patience=args.patience, min_lr=args.min_lr)
        runners.train(flow, prior, optimizer, scheduler,
                      args.N_era, args.N_epoch, device)
        if not args.stochastic:
            for layer in flow.layers:
                if isinstance(layer, XYStoutSmearing):
                    print("  rho:", layer.print_parameters())

    if args.measures:
        res = runners.evaluate(flow, prior, args.nmeas, bf, args.J, device)
        obs_keys = ['energy', 'mag', 'hel', 'vortex', 'chi', 'cv']
        print("\n--- SNF reweighted measurements (target beta=%.4f) ---" % bf)
        print(f"  Delta F = {res['dF']:.5f}")
        print(f"  ESS = {res['ESS']:.1f} / {res['N']}  (ESS_frac={res['ESS_frac']:.4f})")
        print(f"  <work> = {res['work_mean']:.4f}   var(work) = {res['work_var']:.4f}")

        if args.wolff_ref:
            ref = runners.wolff_reference(L, bf, args.J, device, dtype,
                                          pool=args.wolff_ref_pool)
            print(f"\n  {'obs':<8}{'SNF (reweighted)':>26}{'Wolff direct':>26}{'pull':>8}")
            for k in obs_keys:
                a, ae = res[k], res[k + '_err']
                b, be = ref[k], ref[k + '_err']
                pull = (a - b) / math.sqrt(ae ** 2 + be ** 2 + 1e-30)
                print(f"  {k:<8}{a:>14.5f}+/-{ae:<9.5f}{b:>14.5f}+/-{be:<9.5f}{pull:>8.1f}")
        else:
            for k in obs_keys:
                print(f"  {k:8s} = {res[k]:+.5f} +/- {res[k+'_err']:.5f}")


if __name__ == '__main__':
    main()
