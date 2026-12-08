#!/usr/bin/env python3
"""
Comprehensive component ablation: isolate which piece of the pipeline drives
the effect.  The pipeline has four orthogonal switches:

  (P1) prior:         Wolff cluster vs Local Metropolis+overrelax  (does Wolff matter?)
  (P2) anneal kernel: NE-MCMC (no smearing)  vs  trained SNF (with smearing)
                                                                   (does SNF/smearing matter?)
  (P3) resampling:    one-shot AIS (no resample) vs SMC (resample) (does SMC matter?)
  (P4) [anneal length n_step is held fixed across cells, since it is a
       trivial knob -- bigger n_step always helps, and we already showed it.]

For each of the 2x2x2 = 8 cells we measure:
  ESS_frac, var(W), per-pass elapsed time, AND a small set of physical
  observables (E, |m|, chi, Cv, vortex) compared to a high-statistics Wolff
  reference at beta_target via maxpull.  An "effective rate" metric
      eta_eff = ESS_frac / elapsed_s_per_pass
  ranks each cell honestly.

This decomposes the previously aggregated "smearing helps x14" / "SMC fixes
the cold end" / "Wolff prior is unbiased" claims into one apples-to-apples
table.
"""
import argparse, json, math, time, os
import numpy as np
import torch

from snf_xy.physics import XYAction
from snf_xy import physics as P
from snf_xy.mc_local import (init_update_local, local_thermalize, local_sweep,
                              local_reference)
from snf_xy.montecarlo import checkerboard_masks
from snf_xy.smearing import XYStoutSmearing
from snf_xy.wolff import wolff_sweep, wolff_thermalize
from snf_xy import flow as fw
from snf_xy import runners

OBS = ['energy', 'mag', 'chi', 'cv', 'vortex']


def thermalize_prior(kind, n, L, beta0, device, dtype, n_or=2):
    """Build a thermalized pool at beta0 with either Wolff or local MC."""
    if kind == 'wolff':
        return wolff_thermalize(n, L, beta0, 1.0, device, dtype,
                                n_therm=max(400, 12 * L))
    elif kind == 'local':
        return local_thermalize(n, L, beta0, 1.0, device, dtype,
                                n_therm=max(400, 15 * L), n_or=n_or)
    raise ValueError(kind)


def refresh_prior(kind, pool, beta0, masks, delta0, n_or):
    """In-loop refresh for SNF training so the pool doesn't get stale."""
    if kind == 'wolff':
        return wolff_sweep(pool, beta0, 1.0)
    return local_sweep(pool, beta0, 1.0, delta0, masks, n_or=1)


@torch.no_grad()
def smc_pass(flow, pool, action, beta0, beta_tar, betas, update, batch,
             resample, ess_thresh=0.5):
    """One annealed pass that emits work, observables, ESS.

    If resample=True, do SMC: between blocks, when ESS drops below threshold,
    resample by current accumulated weight and reset log w.  If resample=False
    this is standard one-shot AIS where the entire pass contributes a single
    w per sample.

    Returns: dict with reweighted observables at beta_tar + ESS_frac + var(W)
    + raw work tensor (for one-shot AIS) or empty.
    """
    device = pool.device
    idx = torch.randint(0, pool.shape[0], (batch,), device=device)
    x = pool[idx].clone()
    s0 = action(x, beta0)
    if not resample:
        # one-shot AIS via the existing Flow: replicate the same n_step kernel
        # so the flow's annealing schedule matches `betas`.
        xo, w, st, q, lj, _ = flow(x, s0)
        d = runners._observables_from_fields(xo, beta_tar, 1.0)
        V = x.shape[1] * x.shape[2]
        # combine on the spot:
        logw = -w
        lw = logw - logw.max()
        ws = torch.exp(lw); ws = ws / ws.sum()
        M = d['_M']; E = d['_E']
        out = {
            'energy': (ws * d['energy']).sum().item(),
            'mag': (ws * d['mag']).sum().item(),
            'vortex': (ws * d['vortex']).sum().item(),
            'chi': (beta_tar * V * ((ws * M * M).sum() - (ws * M).sum() ** 2)).item(),
            'cv': (beta_tar ** 2 / V *
                   ((ws * E * E).sum() - (ws * E).sum() ** 2)).item(),
            'ess_frac': float(((ws.sum() ** 2) / (ws ** 2).sum()).item() / batch),
            'work_var': float(w.var().item()),
        }
        return out
    # ---- SMC: incremental weighting + resample at each block ----
    logw = torch.zeros(batch, device=device, dtype=x.dtype)
    prev = beta0
    obs_acc = {k: 0.0 for k in ['energy', 'mag', 'vortex', 'chi', 'cv']}
    ess_min = 1.0
    V = x.shape[1] * x.shape[2]
    for bl in betas:
        bl = float(bl)
        logw = logw + (-(action(x, bl) - action(x, prev)))
        lw = logw - logw.max()
        w = torch.exp(lw); w = w / w.sum()
        ess = float(((w.sum() ** 2) / (w ** 2).sum()).item() / batch)
        if ess < ess_min:
            ess_min = ess
        # measure at this block (we'll use only the last block, for fairness with one-shot)
        if abs(bl - beta_tar) < 1e-6:
            M = P.magnetization(x); E = P.internal_energy_total(x, 1.0)
            obs_acc['energy'] = (w * P.energy_density(x, 1.0)).sum().item()
            obs_acc['mag'] = (w * M).sum().item()
            obs_acc['vortex'] = (w * P.vortex_density(x)).sum().item()
            obs_acc['chi'] = (bl * V * ((w * M * M).sum()
                                        - (w * M).sum() ** 2)).item()
            obs_acc['cv'] = (bl ** 2 / V * ((w * E * E).sum()
                                            - (w * E).sum() ** 2)).item()
        x = update(x, bl)
        prev = bl
        if ess < ess_thresh:
            sel = torch.multinomial(w, batch, replacement=True)
            x = x[sel]
            logw = torch.zeros(batch, device=device, dtype=x.dtype)
    obs_acc['ess_frac'] = ess_min
    obs_acc['work_var'] = float('nan')  # not meaningful for SMC
    return obs_acc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--device', type=str, default='cuda')
    ap.add_argument('--dtype', type=str, default='float32')
    ap.add_argument('--L', type=int, default=16)
    ap.add_argument('--beta0', type=float, default=0.85)
    ap.add_argument('--beta_tar', type=float, default=1.25)
    ap.add_argument('--n_step', type=int, default=32)
    ap.add_argument('--n_or', type=int, default=2)
    ap.add_argument('--batch', type=int, default=512)
    ap.add_argument('--pool', type=int, default=1024)
    ap.add_argument('--smearing_steps', type=int, default=2)
    ap.add_argument('--N_era', type=int, default=60)
    ap.add_argument('--N_epoch', type=int, default=6)
    ap.add_argument('--base_lr', type=float, default=4e-3)
    ap.add_argument('--n_pass', type=int, default=8,
                    help='independent passes for error bars')
    ap.add_argument('--out', type=str, default='ablation_components.json')
    args = ap.parse_args()

    dtype = torch.float64 if args.dtype == 'float64' else torch.float32
    torch.set_default_dtype(dtype)
    device = args.device if torch.cuda.is_available() else 'cpu'
    action = XYAction(2)
    L, b0, bt = args.L, args.beta0, args.beta_tar
    update = init_update_local(L, L, device, dtype, n_or=args.n_or)
    masks = checkerboard_masks(L, L, device, dtype)
    delta0 = min(math.pi, 2.0 / max(b0, 0.2))

    # Reference: high-stat Wolff @ beta_tar
    print(f"\nReference (Wolff @ beta_tar={bt}, L={L}) computing...", flush=True)
    t0 = time.time()
    ref = runners.wolff_reference(L, bt, 1.0, device, dtype,
                                  pool=4096, n_meas=80, n_skip=2)
    print(f"  ref ready in {time.time()-t0:.0f}s: "
          f"E={ref['energy']:.4f}+/-{ref['energy_err']:.4f}  "
          f"|m|={ref['mag']:.4f}+/-{ref['mag_err']:.4f}  "
          f"chi={ref['chi']:.3f}+/-{ref['chi_err']:.3f}  "
          f"cv={ref['cv']:.3f}+/-{ref['cv_err']:.3f}\n", flush=True)

    betas = torch.linspace(b0 + (bt - b0) / args.n_step, bt, args.n_step,
                           device=device, dtype=dtype)

    # Train ONE SNF (used in both prior cells with the "snf=on" switch).
    print(f"Training SNF (smearing_steps={args.smearing_steps}, n_step={args.n_step})...",
          flush=True)
    t0 = time.time()
    pool_train = thermalize_prior('local', args.pool, L, b0, device, dtype, args.n_or)
    def sf():
        return XYStoutSmearing(L, L, 2, device, dtype, smearing_steps=args.smearing_steps)
    flow_snf = fw.make_SNF(betas, action, update, sf, device)
    opt = torch.optim.Adam(flow_snf.parameters(), lr=args.base_lr)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, 'min', factor=0.85,
                                                       patience=30, min_lr=5e-5)
    refresh = lambda pl, b, j: local_sweep(pl, b, j, delta0, masks, n_or=1)
    _, pool_train = runners.train_pooled(flow_snf, pool_train, action, b0, opt, sched,
                                          args.N_era, args.N_epoch, args.batch,
                                          refresh_every=4, device=device,
                                          log_every=10000, refresh_sweep=refresh)
    flow_ne = fw.make_NED(betas, action, update, device)
    print(f"  SNF trained in {time.time()-t0:.0f}s\n", flush=True)

    # ------------------------------------------------------------------
    # Run the 2x2x2 grid: prior x snf x resample.
    # ------------------------------------------------------------------
    cells = []
    for prior_kind in ['local', 'wolff']:
        # Build prior once per prior_kind (slow for wolff)
        print(f"Prior pool ({prior_kind})...", flush=True)
        t0 = time.time()
        pool = thermalize_prior(prior_kind, args.pool, L, b0, device, dtype, args.n_or)
        print(f"  ready in {time.time()-t0:.0f}s", flush=True)
        for snf_on in [False, True]:
            flow = flow_snf if snf_on else flow_ne
            for resample in [False, True]:
                name = f"{prior_kind}+{'SNF' if snf_on else 'NE'}+{'SMC' if resample else 'AIS'}"
                obs_runs = []
                t0 = time.time()
                for r in range(args.n_pass):
                    out = smc_pass(flow, pool, action, b0, bt, betas, update,
                                   args.batch, resample, ess_thresh=0.5)
                    obs_runs.append(out)
                t_pass = (time.time() - t0) / args.n_pass
                # aggregate
                agg = {k: [r[k] for r in obs_runs] for k in obs_runs[0]}
                cell = {'name': name, 'prior': prior_kind, 'snf': snf_on,
                        'resample': resample, 'time_per_pass_s': t_pass}
                for k, vs in agg.items():
                    vs = np.array(vs)
                    cell[k] = float(vs.mean())
                    cell[k + '_err'] = float(vs.std() / math.sqrt(len(vs)))
                # pull vs ref (only for the 5 observables)
                pulls = []
                for k in OBS:
                    sig = math.sqrt(cell[k + '_err'] ** 2 + ref[k + '_err'] ** 2 + 1e-30)
                    pulls.append(abs(cell[k] - ref[k]) / sig)
                cell['maxpull'] = float(max(pulls))
                cell['eta_eff'] = cell['ess_frac'] / max(t_pass, 1e-6)
                cells.append(cell)
                print(f"  [{name:<25s}] ESS={cell['ess_frac']:.4f}+/-{cell['ess_frac_err']:.4f}"
                      f"  t/pass={t_pass:.2f}s  eta={cell['eta_eff']:.2e}"
                      f"  maxpull={cell['maxpull']:.1f}",
                      flush=True)

    out_data = {'L': L, 'beta0': b0, 'beta_tar': bt, 'n_step': args.n_step,
                'n_or': args.n_or, 'reference': ref, 'cells': cells}
    with open(args.out, 'w') as f:
        json.dump(out_data, f, indent=2)

    print("\n" + "="*88)
    print(f"{'cell':<30s}{'ESSf':>10s}{'eta':>11s}{'time/p (s)':>12s}{'pull(max)':>11s}")
    print("="*88)
    for c in sorted(cells, key=lambda c: -c['eta_eff']):
        print(f"{c['name']:<30s}{c['ess_frac']:>10.4f}{c['eta_eff']:>11.2e}"
              f"{c['time_per_pass_s']:>12.2f}{c['maxpull']:>11.2f}")
    print("="*88)
    print(f"saved -> {args.out}")


if __name__ == '__main__':
    main()
