#!/usr/bin/env python3
"""
Experiment matrix: ESS and physical-observable recovery vs number of NE-MCMC
steps (n_step) across lattice sizes L, with a Wolff prior at beta0 driven to a
target beta_tar. Demonstrates:
  - increasing n_step recovers ESS and makes reweighted observables converge to
    the direct Wolff reference at beta_tar;
  - the ESS depends on n_step / V (the SU(3)-paper scaling collapse).

Outputs a CSV (matrix_results.csv) and prints a table per L.
NE-MCMC only (no trainable layers) -> fast, no training bias; this is the
backbone scaling. Run experiment_smearing.py separately for the ~2x smearing gain.
"""
import argparse, math, time, csv, torch
from snf_xy.physics import XYAction
from snf_xy import physics as P
from snf_xy.montecarlo import init_update, NED_update
from snf_xy.wolff import wolff_thermalize, wolff_sweep
from snf_xy import flow as fw
from snf_xy import runners

OBS = ['energy', 'mag', 'hel', 'vortex', 'chi', 'cv']


@torch.no_grad()
def eval_from_pool(flow, pool, action, beta0, beta_tar, nmeas, batch, J=1.0,
                   refresh_every=4, n_boot=150):
    V = pool.shape[1] * pool.shape[2]
    works, raw = [], {k: [] for k in ['energy', 'mag', 'hel', 'vortex', '_M', '_E']}
    for i in range(nmeas):
        if i % refresh_every == 0:
            pool = wolff_sweep(pool, beta0, J)
        idx = torch.randint(0, pool.shape[0], (batch,), device=pool.device)
        x = pool[idx]
        s0 = action(x, beta0)
        xo, w, st, q, lj, _ = flow(x, s0)
        works.append(w)
        d = runners._observables_from_fields(xo, beta_tar, J)
        for k in raw:
            raw[k].append(d[k])
    W = torch.cat(works)
    raw = {k: torch.cat(v) for k, v in raw.items()}
    N = W.numel()
    logw = -W
    w_is = torch.exp(logw - logw.max())
    ess = ((w_is.sum() ** 2) / (w_is ** 2).sum()).item()
    central = runners._combine(raw, logw, beta_tar, V)
    boot = {k: [] for k in central}
    for _ in range(n_boot):
        bidx = torch.randint(0, N, (N,), device=W.device)
        b = runners._combine(raw, logw, beta_tar, V, idx=bidx)
        for k in b:
            boot[k].append(b[k])
    errs = {k: float(torch.tensor(boot[k]).std()) for k in boot}
    return ess, ess / N, W.var().item(), central, errs, pool


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--device', type=str, default='cuda')
    p.add_argument('--dtype', type=str, default='float32')
    p.add_argument('--Ls', type=str, default='16,32,64')
    p.add_argument('--steps', type=str, default='4,8,16,32,64,128')
    p.add_argument('--beta0', type=float, default=0.9)
    p.add_argument('--beta_tar', type=float, default=1.1)
    p.add_argument('--orsteps', type=int, default=1)
    p.add_argument('--batch', type=int, default=512)
    p.add_argument('--pool', type=int, default=2048)
    p.add_argument('--nmeas', type=int, default=40)
    p.add_argument('--n_therm', type=int, default=0,
                   help="0 = L-aware default max(400,12L); else fixed")
    p.add_argument('--auto_steps', action='store_true',
                   help="scale n_step by (L/L0)^2 so n_step/V stays comparable")
    p.add_argument('--csv', type=str, default='matrix_results.csv')
    args = p.parse_args()

    dtype = torch.float64 if args.dtype == 'float64' else torch.float32
    torch.set_default_dtype(dtype)
    device = args.device if torch.cuda.is_available() else 'cpu'
    action = XYAction(2)
    b0, bt = args.beta0, args.beta_tar
    Ls = [int(x) for x in args.Ls.split(',')]
    steps = [int(x) for x in args.steps.split(',')]

    print(f"NE-MCMC matrix | beta {b0}->{bt} | batch={args.batch} pool={args.pool} "
          f"nmeas={args.nmeas} | device={device} dtype={args.dtype}")

    L0 = Ls[0]
    rows = []
    for L in Ls:
        V = L * L
        nth = (max(400, 12 * L) if args.n_therm == 0 else args.n_therm)
        L_steps = ([s * (L // L0) ** 2 for s in steps] if args.auto_steps else steps)
        t0 = time.time()
        ref = runners.wolff_reference(L, bt, 1.0, device, dtype,
                                      pool=args.pool, n_therm=nth)
        prior_pool = wolff_thermalize(args.pool, L, b0, 1.0, device, dtype,
                                      n_therm=nth)
        print(f"\n===== L={L} (V={V}) =====  ref: "
              f"E={ref['energy']:.4f} |m|={ref['mag']:.4f} chi={ref['chi']:.3f} "
              f"cv={ref['cv']:.3f} vort={ref['vortex']:.4f}  "
              f"(setup {time.time()-t0:.0f}s, n_therm={nth})")
        print(f"{'nstep':>6}{'nstep/V':>9}{'ESSfrac':>9}{'var(W)':>9}"
              f"{'E':>9}{'|m|':>8}{'chi':>8}{'cv':>8}{'vort':>8}{'maxpull':>8}")
        for ns in L_steps:
            betas = torch.linspace(b0 + (bt - b0) / ns, bt, ns, device=device, dtype=dtype)
            update = init_update(L, L, 2, args.orsteps, device, dtype)
            flow = fw.make_NED(betas, action, update, device)
            ess, essf, vw, cen, errs, prior_pool = eval_from_pool(
                flow, prior_pool, action, b0, bt, args.nmeas, args.batch)
            maxpull = max(abs(cen[k] - ref[k]) /
                          math.sqrt(errs[k] ** 2 + ref[k + '_err'] ** 2 + 1e-30)
                          for k in OBS)
            print(f"{ns:>6}{ns/V:>9.4f}{essf:>9.4f}{vw:>9.2f}"
                  f"{cen['energy']:>9.4f}{cen['mag']:>8.4f}{cen['chi']:>8.3f}"
                  f"{cen['cv']:>8.3f}{cen['vortex']:>8.4f}{maxpull:>8.1f}")
            rows.append({'L': L, 'V': V, 'nstep': ns, 'nstep_over_V': ns / V,
                         'ESS_frac': essf, 'varW': vw, 'maxpull': maxpull,
                         **{k: cen[k] for k in OBS},
                         **{k + '_err': errs[k] for k in OBS},
                         **{k + '_ref': ref[k] for k in OBS}})

    with open(args.csv, 'w', newline='') as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        wr.writeheader()
        wr.writerows(rows)
    print(f"\nSaved {len(rows)} rows -> {args.csv}")


if __name__ == '__main__':
    main()
