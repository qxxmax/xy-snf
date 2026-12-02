#!/usr/bin/env python3
"""
Span the whole beta range with SMC (Sequential Monte Carlo / annealed importance
sampling WITH resampling). This keeps the effective sample size high across the
ENTIRE anneal -- fixing the cold-end ESS collapse of a single one-shot reweight.

Per block l (coupling beta_l), starting from configs relaxed at beta_{l-1}:
  log w += -(S_{beta_l}(x) - S_{beta_{l-1}}(x))      # incremental AIS weight
  measure <O>_{beta_l} with weights softmax(log w)    # consistent SMC estimator
  x <- MC_kernel_{beta_l}(x)                           # relax (detailed balance)
  if ESS < thresh*batch:  resample x ~ w; reset log w  # SMC resampling

Independent passes give honest error bars. Observables are compared to the GPU
HMC reference across beta, including the BKT region.
"""
import argparse, json, math, os, time
import numpy as np
import torch
from snf_xy.physics import XYAction
from snf_xy import physics as P
from snf_xy.mc_local import init_update_local, local_thermalize, local_sweep
from snf_xy.montecarlo import checkerboard_masks


def load_hmc(path):
    if not os.path.exists(path):
        return {}
    with open(path) as f:
        d = json.load(f)
    d = d.get('mc_reference', d)
    return {round(float(v['beta']), 4): v for v in d.values()}


@torch.no_grad()
def smc_pass(pool, betas, beta0, action, update, masks, batch, J, ess_thresh):
    """One SMC anneal. Returns per-block dict of weighted observable means + ESS."""
    device = pool.device
    idx = torch.randint(0, pool.shape[0], (batch,), device=device)
    x = pool[idx].clone()
    logw = torch.zeros(batch, device=device, dtype=x.dtype)
    prev = beta0
    rec = []
    n_resample = 0
    for l in range(len(betas)):
        bl = float(betas[l])
        logw = logw + (-(action(x, bl) - action(x, prev)))
        lw = logw - logw.max()
        w = torch.exp(lw); w = w / w.sum()
        ess = (1.0 / (w * w).sum()).item()
        M = P.magnetization(x); E = P.internal_energy_total(x, J)
        V = x.shape[1] * x.shape[2]
        rec.append({
            'beta': bl,
            'energy': (w * P.energy_density(x, J)).sum().item(),
            'mag': (w * M).sum().item(),
            'vortex': (w * P.vortex_density(x)).sum().item(),
            'chi': (bl * V * ((w * M * M).sum() - (w * M).sum() ** 2)).item(),
            'cv': (bl ** 2 / V * ((w * E * E).sum() - (w * E).sum() ** 2)).item(),
            'ess_frac': ess / batch,
        })
        # transition kernel at bl
        x = update(x, bl)
        prev = bl
        # resample if degenerate
        if ess < ess_thresh * batch:
            sel = torch.multinomial(w, batch, replacement=True)
            x = x[sel]
            logw = torch.zeros(batch, device=device, dtype=x.dtype)
            n_resample += 1
    return rec, n_resample


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--device', type=str, default='cuda')
    p.add_argument('--dtype', type=str, default='float32')
    p.add_argument('--L', type=int, default=16)
    p.add_argument('--beta0', type=float, default=0.5)
    p.add_argument('--beta_max', type=float, default=1.5)
    p.add_argument('--n_step', type=int, default=250)
    p.add_argument('--n_or', type=int, default=2)
    p.add_argument('--batch', type=int, default=1024)
    p.add_argument('--pool', type=int, default=2048)
    p.add_argument('--nreps', type=int, default=12)
    p.add_argument('--ess_thresh', type=float, default=0.5)
    p.add_argument('--hmc_json', type=str,
                   default=r'd:\thermocode\thermosampling\xy_nhmc\xy_mc_reference_L16.json')
    p.add_argument('--out', type=str, default='span_smc_curve.json')
    args = p.parse_args()

    dtype = torch.float64 if args.dtype == 'float64' else torch.float32
    torch.set_default_dtype(dtype)
    device = args.device if torch.cuda.is_available() else 'cpu'
    L, b0, bm = args.L, args.beta0, args.beta_max
    action = XYAction(2)
    masks = checkerboard_masks(L, L, device, dtype)
    update = init_update_local(L, L, device, dtype, n_or=args.n_or)
    hmc = load_hmc(args.hmc_json)

    print(f"SMC span @ L={L}: beta {b0}->{bm}, n_step={args.n_step}, n_or={args.n_or}, "
          f"batch={args.batch}, nreps={args.nreps}, ess_thresh={args.ess_thresh}")
    t0 = time.time()
    pool = local_thermalize(args.pool, L, b0, 1.0, device, dtype,
                            n_therm=max(600, 20 * L), n_or=2)
    betas = torch.linspace(b0 + (bm - b0) / args.n_step, bm, args.n_step,
                           device=device, dtype=dtype)
    print(f"  prior ready ({time.time()-t0:.0f}s); running {args.nreps} SMC passes...")

    keys = ['energy', 'mag', 'vortex', 'chi', 'cv', 'ess_frac']
    agg = {l: {k: [] for k in keys} for l in range(args.n_step)}
    delta0 = min(math.pi, 2.0 / max(b0, 0.2))
    t0 = time.time(); tot_res = 0
    for r in range(args.nreps):
        for _ in range(2):
            pool = local_sweep(pool, b0, 1.0, delta0, masks, n_or=1)
        rec, nres = smc_pass(pool, betas, b0, action, update, masks,
                             args.batch, 1.0, args.ess_thresh)
        tot_res += nres
        for l in range(args.n_step):
            for k in keys:
                agg[l][k].append(rec[l][k])
    print(f"  done ({time.time()-t0:.0f}s); avg resamples/pass={tot_res/args.nreps:.1f}\n")

    curve = {}
    for l in range(args.n_step):
        bl = float(betas[l])
        curve[bl] = {k: float(np.mean(agg[l][k])) for k in keys}
        for k in ['energy', 'mag', 'vortex', 'chi', 'cv']:
            curve[bl][k + '_err'] = float(np.std(agg[l][k]) / math.sqrt(args.nreps))

    print(f"{'beta':>6}{'T':>6}{'ESSf':>7}{'E/V':>9}{'|m|':>8}"
          f"{'chi':>16}{'Cv':>16}{'vortex':>9}   (HMC chi/Cv)")
    for bl in sorted(curve):
        c = curve[bl]
        if not (abs(bl * 20 - round(bl * 20)) < 0.06 or 0.85 <= bl <= 1.15):
            continue
        line = (f"{bl:>6.3f}{1/bl:>6.3f}{c['ess_frac']:>7.3f}{c['energy']:>9.4f}"
                f"{c['mag']:>8.4f}{c['chi']:>8.3f}+/-{c['chi_err']:<6.3f}"
                f"{c['cv']:>8.3f}+/-{c['cv_err']:<6.3f}{c['vortex']:>9.4f}")
        bk = round(bl, 4)
        if bk in hmc:
            h = hmc[bk]
            line += f"   ({h.get('susceptibility', float('nan')):.3f}/{h['specific_heat']:.3f})"
        print(line)

    with open(args.out, 'w') as f:
        json.dump({'L': L, 'curve': {str(k): v for k, v in curve.items()}}, f, indent=2)
    bpk = max(curve, key=lambda b: curve[b]['chi'])
    print(f"\nchi peak at beta~{bpk:.3f} (T~{1/bpk:.3f}), chi={curve[bpk]['chi']:.3f}"
          f"+/-{curve[bpk]['chi_err']:.3f}")
    print(f"saved -> {args.out}")


if __name__ == '__main__':
    main()
