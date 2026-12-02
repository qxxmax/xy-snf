#!/usr/bin/env python3
"""
Span the WHOLE beta range with a SINGLE NE-MCMC/SNF flow.

A flow anneals from beta0 (high T) to beta_max (low T) through n_step blocks.
At block n (coupling beta_n) the partial work is
    W_n = S_{beta_n}(U_n) - S_0(U_0) - Q_n - logJ_n,
so reweighting the block-n configurations with e^{-W_n} gives UNBIASED target
observables at beta_n. One flow therefore yields the full curve
E(beta), |m|(beta), chi(beta), Cv(beta), vortex(beta) across the BKT transition.

We overlay the GPU-HMC reference (user's JSON) and report per-beta ESS so the
degradation of the importance weights along the anneal is visible.
"""
import argparse, json, math, os, time
import torch
from snf_xy.physics import XYAction
from snf_xy import physics as P
from snf_xy.mc_local import init_update_local, local_thermalize, local_sweep
from snf_xy.montecarlo import checkerboard_masks
from snf_xy.montecarlo import NED_update
from snf_xy import flow as fw


def load_hmc(path):
    if not os.path.exists(path):
        return {}
    with open(path) as f:
        d = json.load(f)
    d = d.get('mc_reference', d)
    return {round(float(v['beta']), 4): v for v in d.values()}


@torch.no_grad()
def span_eval(flow, pool, action, beta0, betas, nmeas, batch, J, beta0_refresh=2):
    """Per-block reweighted observables from one flow. Returns dict beta->stats."""
    device = pool.device
    nb = len(betas)
    masks = checkerboard_masks(pool.shape[1], pool.shape[2], device, pool.dtype)
    delta0 = min(math.pi, 2.0 / max(beta0, 0.2))
    # accumulators per block
    acc = {l: {'W': [], 'edens': [], 'M': [], 'E': [], 'vort': [], 'hel': []}
           for l in range(nb)}
    for it in range(nmeas):
        for _ in range(beta0_refresh):
            pool = local_sweep(pool, beta0, J, delta0, masks, n_or=1)
        idx = torch.randint(0, pool.shape[0], (batch,), device=device)
        x = pool[idx]
        s0 = action(x, beta0)
        Q = torch.zeros(batch, device=device, dtype=x.dtype)
        logJ = torch.zeros(batch, device=device, dtype=x.dtype)
        l = 0
        for layer in flow.layers:
            x, dQ, dlogJ = layer.forward(x)
            Q = Q + dQ
            logJ = logJ + dlogJ
            if isinstance(layer, NED_update):
                bl = betas[l]
                W = action(x, bl) - s0 - Q - logJ
                acc[l]['W'].append(W)
                acc[l]['edens'].append(P.energy_density(x, J))
                acc[l]['M'].append(P.magnetization(x))
                acc[l]['E'].append(P.internal_energy_total(x, J))
                acc[l]['vort'].append(P.vortex_density(x))
                acc[l]['hel'].append(P.helicity_modulus(x, bl, J))
                l += 1
    V = pool.shape[1] * pool.shape[2]
    out = {}
    for l in range(nb):
        W = torch.cat(acc[l]['W'])
        lw = -(W - W.min())
        w = torch.exp(lw); w = w / w.sum()
        ess = ((torch.exp(lw).sum()) ** 2 / torch.exp(2 * lw).sum() / W.numel()).item()
        M = torch.cat(acc[l]['M']); E = torch.cat(acc[l]['E'])
        out[float(betas[l])] = {
            'energy': (w * torch.cat(acc[l]['edens'])).sum().item(),
            'mag': (w * M).sum().item(),
            'vortex': (w * torch.cat(acc[l]['vort'])).sum().item(),
            'hel': (w * torch.cat(acc[l]['hel'])).sum().item(),
            'chi': (float(betas[l]) * V * ((w * M * M).sum() - (w * M).sum() ** 2)).item(),
            'cv': (float(betas[l]) ** 2 / V * ((w * E * E).sum() - (w * E).sum() ** 2)).item(),
            'ESS_frac': ess,
        }
    return out, pool


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--device', type=str, default='cuda')
    p.add_argument('--dtype', type=str, default='float32')
    p.add_argument('--L', type=int, default=16)
    p.add_argument('--beta0', type=float, default=0.5)
    p.add_argument('--beta_max', type=float, default=1.5)
    p.add_argument('--n_step', type=int, default=100)
    p.add_argument('--n_or', type=int, default=1)
    p.add_argument('--batch', type=int, default=512)
    p.add_argument('--pool', type=int, default=2048)
    p.add_argument('--nmeas', type=int, default=30)
    p.add_argument('--hmc_json', type=str,
                   default=r'd:\thermocode\thermosampling\xy_nhmc\xy_mc_reference_L16.json')
    p.add_argument('--out', type=str, default='span_curve.json')
    args = p.parse_args()

    dtype = torch.float64 if args.dtype == 'float64' else torch.float32
    torch.set_default_dtype(dtype)
    device = args.device if torch.cuda.is_available() else 'cpu'
    L, b0, bm = args.L, args.beta0, args.beta_max
    action = XYAction(2)
    hmc = load_hmc(args.hmc_json)

    print(f"Span-beta @ L={L}: ONE flow beta0={b0} -> beta_max={bm}, "
          f"n_step={args.n_step}, n_or={args.n_or} | device={device}")
    t0 = time.time()
    pool = local_thermalize(args.pool, L, b0, 1.0, device, dtype,
                            n_therm=max(600, 20 * L), n_or=2)
    print(f"  prior pool @ beta0 ready ({time.time()-t0:.0f}s)")

    betas = torch.linspace(b0 + (bm - b0) / args.n_step, bm, args.n_step,
                           device=device, dtype=dtype)
    update = init_update_local(L, L, device, dtype, n_or=args.n_or)
    flow = fw.make_NED(betas, action, update, device)

    t0 = time.time()
    curve, pool = span_eval(flow, pool, action, b0, betas, args.nmeas, args.batch, 1.0)
    print(f"  span eval done ({time.time()-t0:.0f}s)\n")

    print(f"{'beta':>6}{'T':>6}{'ESSf':>7}{'E/V':>9}{'|m|':>8}{'chi':>8}"
          f"{'Cv':>8}{'vortex':>9}   {'(HMC: E/|m|/chi/Cv)':>0}")
    bgrid = sorted(curve.keys())
    # print a subset (every few) plus near transition
    for b in bgrid:
        c = curve[b]
        bk = round(b, 4)
        # show every ~0.05 in beta or near BKT
        if not (abs((b * 20) - round(b * 20)) < 0.05 or 1.0 <= b <= 1.2):
            continue
        line = (f"{b:>6.3f}{1/b:>6.3f}{c['ESS_frac']:>7.3f}{c['energy']:>9.4f}"
                f"{c['mag']:>8.4f}{c['chi']:>8.3f}{c['cv']:>8.3f}{c['vortex']:>9.4f}")
        if bk in hmc:
            h = hmc[bk]
            line += (f"   ({h['energy_density']['mean']:.4f}/"
                     f"{h['magnetization']['mean']:.4f}/"
                     f"{h.get('susceptibility', float('nan')):.3f}/"
                     f"{h['specific_heat']:.3f})")
        print(line)

    with open(args.out, 'w') as f:
        json.dump({'L': L, 'beta0': b0, 'beta_max': bm, 'n_step': args.n_step,
                   'curve': {str(k): v for k, v in curve.items()}}, f, indent=2)
    print(f"\nSaved full curve -> {args.out}")
    # locate chi peak (BKT-ish pseudocritical signature)
    bpk = max(bgrid, key=lambda b: curve[b]['chi'])
    print(f"chi peak at beta~{bpk:.3f} (T~{1/bpk:.3f}), chi={curve[bpk]['chi']:.3f}")


if __name__ == '__main__':
    main()
