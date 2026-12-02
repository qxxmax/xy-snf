#!/usr/bin/env python3
"""
Demonstrate that the learnable smearing layers help: compare a purely
stochastic NE-MCMC flow against a trained SNF (NE-MCMC + masked XY-stout
smearing) at the SAME number of beta steps and the same Wolff prior.

We report, at the target beta:
  - ESS / var(work):  efficiency  -> shows smearing helps
  - energy, |m|, helicity, vortex density, susceptibility chi, specific heat Cv,
    reweighted with e^{-W}, vs a direct Wolff reference -> shows unbiasedness

Usage:
  python experiment_smearing.py --device cpu --L 16 --beta0 0.6 --beta_tar 1.0 \
         --beta_steps 4 --N_era 120 --N_epoch 12 --smearing_steps 3
"""

import argparse
import math
import time

import torch

from snf_xy.physics import XYAction
from snf_xy.montecarlo import init_update
from snf_xy.distributions import PriorXY
from snf_xy.smearing import XYStoutSmearing
from snf_xy import flow as fw
from snf_xy import runners


OBS = ['energy', 'mag', 'hel', 'vortex', 'chi', 'cv']


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--device', type=str, default=None)
    p.add_argument('--dtype', type=str, default='float64', choices=['float32', 'float64'])
    p.add_argument('--L', type=int, default=16)
    p.add_argument('--beta0', type=float, default=0.6)
    p.add_argument('--beta_tar', type=float, default=1.0)
    p.add_argument('--beta_steps', type=int, default=4)
    p.add_argument('--orsteps', type=int, default=1)
    p.add_argument('--batch_size', type=int, default=256)
    p.add_argument('--smearing_steps', type=int, default=3)
    p.add_argument('--N_era', type=int, default=120)
    p.add_argument('--N_epoch', type=int, default=12)
    p.add_argument('--base_lr', type=float, default=4e-3)
    p.add_argument('--nmeas', type=int, default=120)
    p.add_argument('--prior_thsteps', type=int, default=120)
    p.add_argument('--prior_mcsteps', type=int, default=2)
    p.add_argument('--seed', type=int, default=0)
    args = p.parse_args()

    torch.manual_seed(args.seed)
    dtype = torch.float64 if args.dtype == 'float64' else torch.float32
    torch.set_default_dtype(dtype)
    device = args.device or ('cuda' if torch.cuda.is_available() else 'cpu')

    D, L = 2, args.L
    b0, bf = args.beta0, args.beta_tar
    bs = args.batch_size

    print("=" * 74)
    print("Smearing ablation: NE-MCMC vs trained SNF (Wolff prior)")
    print(f"  L={L}  beta {b0}->{bf}  steps={args.beta_steps}  orsteps={args.orsteps}  "
          f"smearing_steps={args.smearing_steps}")
    print(f"  device={device}  batch={bs}  train: {args.N_era}x{args.N_epoch}")
    print("=" * 74)

    action = XYAction(D)
    update = init_update(L, L, D, args.orsteps, device, dtype)
    prior = PriorXY((bs, L, L), action, b0, args.prior_thsteps,
                    args.prior_mcsteps, device, dtype)
    betas = torch.linspace(b0 + (bf - b0) / args.beta_steps, bf, args.beta_steps,
                           device=device, dtype=dtype)

    # ---- 1) NE-MCMC baseline (no learnable layers) ----
    t0 = time.time()
    flow_ne = fw.make_NED(betas, action, update, device)
    res_ne = runners.evaluate(flow_ne, prior, args.nmeas, bf, device=device)
    print(f"\n[NE-MCMC]  ESS_frac={res_ne['ESS_frac']:.4f}  "
          f"var(W)={res_ne['work_var']:.3f}  dF={res_ne['dF']:.4f}  "
          f"({time.time()-t0:.0f}s)")

    # ---- 2) Trained SNF (smearing + NE-MCMC) ----
    def smearing_factory():
        return XYStoutSmearing(L, L, D, device, dtype,
                               smearing_steps=args.smearing_steps)
    flow_snf = fw.make_SNF(betas, action, update, smearing_factory, device)
    optimizer = torch.optim.Adam(flow_snf.parameters(), lr=args.base_lr)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, 'min', factor=0.8, patience=40, min_lr=1e-6)
    print(f"\n[SNF] training {sum(p.numel() for p in flow_snf.parameters())} params...")
    runners.train(flow_snf, prior, optimizer, scheduler,
                  args.N_era, args.N_epoch, device, log_every=20)
    res_snf = runners.evaluate(flow_snf, prior, args.nmeas, bf, device=device)
    print(f"\n[SNF]      ESS_frac={res_snf['ESS_frac']:.4f}  "
          f"var(W)={res_snf['work_var']:.3f}  dF={res_snf['dF']:.4f}")

    # ---- 3) Wolff direct reference ----
    ref = runners.wolff_reference(L, bf, 1.0, device, dtype, pool=4096)

    # ---- Report ----
    gain = res_snf['ESS_frac'] / max(res_ne['ESS_frac'], 1e-12)
    print("\n" + "=" * 74)
    print(f"EFFICIENCY: ESS_frac  NE-MCMC={res_ne['ESS_frac']:.4f}  "
          f"SNF={res_snf['ESS_frac']:.4f}   -> smearing gain x{gain:.2f}")
    print(f"            var(W)    NE-MCMC={res_ne['work_var']:.3f}  "
          f"SNF={res_snf['work_var']:.3f}")
    print("-" * 74)
    print(f"{'obs':<8}{'NE-MCMC':>20}{'SNF':>20}{'Wolff ref':>20}")
    for k in OBS:
        ne = f"{res_ne[k]:.4f}+/-{res_ne[k+'_err']:.4f}"
        sn = f"{res_snf[k]:.4f}+/-{res_snf[k+'_err']:.4f}"
        wf = f"{ref[k]:.4f}+/-{ref[k+'_err']:.4f}"
        print(f"{k:<8}{ne:>20}{sn:>20}{wf:>20}")
    print("=" * 74)

    # Bias check (pull of SNF vs Wolff).
    worst = 0.0
    for k in OBS:
        pull = abs(res_snf[k] - ref[k]) / math.sqrt(
            res_snf[k + '_err'] ** 2 + ref[k + '_err'] ** 2 + 1e-30)
        worst = max(worst, pull)
    print(f"Worst |pull| (SNF vs Wolff): {worst:.1f} sigma  -> "
          f"{'UNBIASED' if worst < 4 else 'CHECK'}")


if __name__ == '__main__':
    main()
