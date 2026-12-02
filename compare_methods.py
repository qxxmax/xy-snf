#!/usr/bin/env python3
"""
Compare our SNF/NE-MCMC against GPU MC (the user's HMC reference JSON) and
direct Wolff, across a high-T -> low-T sweep (small beta -> large beta).

For each target beta, a Wolff prior at beta0 (high T) is driven by NE-MCMC to
beta_tar (low T); observables are reweighted with e^{-W}. We print, per beta,
our values vs the GPU-HMC reference, plus direct Wolff as a cross-check, and the
pull of our method vs the high-precision HMC reference.
"""
import argparse, json, math, time, os
import torch
from snf_xy.physics import XYAction
from snf_xy.montecarlo import init_update
from snf_xy.wolff import wolff_thermalize
from snf_xy import flow as fw
from snf_xy import runners


def load_hmc_ref(path):
    with open(path) as f:
        d = json.load(f)
    ref = d.get('mc_reference', d)
    out = {}
    for v in ref.values():
        out[round(float(v['beta']), 4)] = v
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--device', type=str, default='cuda')
    p.add_argument('--dtype', type=str, default='float32')
    p.add_argument('--L', type=int, default=16)
    p.add_argument('--hmc_json', type=str,
                   default=r'd:\thermocode\thermosampling\xy_nhmc\xy_mc_reference_L16.json')
    p.add_argument('--beta0', type=float, default=0.7)
    p.add_argument('--beta_tars', type=str, default='0.9,1.0,1.1,1.2,1.3')
    p.add_argument('--n_step', type=int, default=48)
    p.add_argument('--orsteps', type=int, default=1)
    p.add_argument('--batch', type=int, default=512)
    p.add_argument('--pool', type=int, default=1024)
    p.add_argument('--nmeas', type=int, default=40)
    p.add_argument('--do_wolff', action='store_true')
    args = p.parse_args()

    dtype = torch.float64 if args.dtype == 'float64' else torch.float32
    torch.set_default_dtype(dtype)
    device = args.device if torch.cuda.is_available() else 'cpu'
    action = XYAction(2)
    L, b0 = args.L, args.beta0
    hmc = load_hmc_ref(args.hmc_json) if os.path.exists(args.hmc_json) else {}

    bts = [float(x) for x in args.beta_tars.split(',')]
    nth = max(400, 12 * L)
    print(f"Compare @ L={L} | NE-MCMC(beta0={b0}->beta_tar, n_step={args.n_step}) "
          f"vs GPU-HMC ref vs Wolff | device={device}")
    print(f"{'beta':>6}{'method':>10}{'E/V':>10}{'|m|':>9}{'vortex':>9}"
          f"{'chi':>9}{'Cv':>8}{'ESSf':>8}")

    pool = wolff_thermalize(args.pool, L, b0, 1.0, device, dtype, n_therm=nth)
    for bt in bts:
        betas = torch.linspace(b0 + (bt - b0) / args.n_step, bt, args.n_step,
                               device=device, dtype=dtype)
        update = init_update(L, L, 2, args.orsteps, device, dtype)
        flow = fw.make_NED(betas, action, update, device)
        res, pool = runners.evaluate_pooled(flow, pool, action, b0, bt,
                                             args.nmeas, args.batch)
        print(f"{bt:>6.2f}{'NE-MCMC':>10}{res['energy']:>10.4f}{res['mag']:>9.4f}"
              f"{res['vortex']:>9.4f}{res['chi']:>9.3f}{res['cv']:>8.3f}{res['ESS_frac']:>8.3f}")
        key = round(bt, 4)
        if key in hmc:
            h = hmc[key]
            hv = h['vortex_density']['mean']
            hchi = h.get('susceptibility', float('nan'))
            print(f"{'':>6}{'GPU-HMC':>10}{h['energy_density']['mean']:>10.4f}"
                  f"{h['magnetization']['mean']:>9.4f}{hv:>9.4f}{hchi:>9.3f}"
                  f"{h['specific_heat']:>8.3f}{'--':>8}")
            # pull on energy and |m| (high-precision HMC)
            de = abs(res['energy'] - h['energy_density']['mean']) / max(res['energy_err'], 1e-9)
            dm = abs(res['mag'] - h['magnetization']['mean']) / max(res['mag_err'], 1e-9)
            print(f"{'':>6}{'pull(E,m)':>10}{de:>10.1f}{dm:>9.1f}")
        if args.do_wolff:
            wref = runners.wolff_reference(L, bt, 1.0, device, dtype, pool=args.pool)
            print(f"{'':>6}{'Wolff':>10}{wref['energy']:>10.4f}{wref['mag']:>9.4f}"
                  f"{wref['vortex']:>9.4f}{wref['chi']:>9.3f}{wref['cv']:>8.3f}{'--':>8}")
    print("\n(beta0 is high-T/disordered = easy Wolff prior; flow cools to low-T beta_tar)")


if __name__ == '__main__':
    main()
