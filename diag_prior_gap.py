#!/usr/bin/env python3
"""
Diagnostic: how close is the Wolff prior q0(beta0) to the target p(beta_tar)?

We directly reweight Wolff@beta0 samples to beta_tar with ZERO flow steps:
    W0 = S_{beta_tar}(x) - S_{beta0}(x)
and report the resulting ESS_frac (prior<->target overlap) plus the prior's own
observables vs the target (Wolff@beta_tar) reference.

- ESS_frac ~ 1  => prior already ~ target  => flow unnecessary
- ESS_frac ~ 0  => prior far from target   => the SNF flow must do real work
"""
import argparse, math, torch
from snf_xy.physics import XYAction
from snf_xy import physics as P
from snf_xy.wolff import wolff_thermalize


def ess_frac(W):
    lw = -(W - W.min())
    w = torch.exp(lw)
    return ((w.sum() ** 2) / (w ** 2).sum() / W.numel()).item()


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--device', type=str, default='cuda')
    p.add_argument('--dtype', type=str, default='float32')
    p.add_argument('--L', type=int, default=32)
    p.add_argument('--beta_tar', type=float, default=1.1)
    p.add_argument('--beta0s', type=str, default='1.1,1.05,1.0,0.9,0.8,0.7')
    p.add_argument('--pool', type=int, default=2048)
    p.add_argument('--n_therm', type=int, default=150)
    args = p.parse_args()

    dtype = torch.float64 if args.dtype == 'float64' else torch.float32
    torch.set_default_dtype(dtype)
    device = args.device if torch.cuda.is_available() else 'cpu'
    action = XYAction(2)
    L, bt = args.L, args.beta_tar

    # Target reference (Wolff at beta_tar).
    ref = wolff_thermalize(args.pool, L, bt, 1.0, device, dtype, n_therm=args.n_therm)
    e_t, m_t = P.energy_density(ref).mean().item(), P.magnetization(ref).mean().item()
    v_t = P.vortex_density(ref).mean().item()
    print(f"L={L}  target beta={bt}:  energy={e_t:.4f}  |m|={m_t:.4f}  vortex={v_t:.4f}")
    print(f"\n{'beta0':>7}{'gap':>7}{'ESS_frac(0-step)':>18}"
          f"{'prior |m|':>12}{'prior E':>11}{'rw |m|':>10}{'rw E':>10}")

    for b0 in [float(x) for x in args.beta0s.split(',')]:
        x = wolff_thermalize(args.pool, L, b0, 1.0, device, dtype, n_therm=args.n_therm)
        W0 = action(x, bt) - action(x, b0)          # zero-step reweight work
        ef = ess_frac(W0)
        # prior raw observables
        e0, m0 = P.energy_density(x).mean().item(), P.magnetization(x).mean().item()
        # reweighted-to-target observables (self-normalized IS)
        lw = -(W0 - W0.min()); w = torch.exp(lw); w = w / w.sum()
        e_rw = (w * P.energy_density(x)).sum().item()
        m_rw = (w * P.magnetization(x)).sum().item()
        print(f"{b0:>7.2f}{bt-b0:>7.2f}{ef:>18.4f}"
              f"{m0:>12.4f}{e0:>11.4f}{m_rw:>10.4f}{e_rw:>10.4f}")


if __name__ == '__main__':
    main()
