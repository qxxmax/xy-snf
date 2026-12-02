#!/usr/bin/env python3
"""Integrated autocorrelation time tau_int(L) from GENUINE continuous chains,
for the SNF-vs-local-MC critical-slowing-down figure (cf. Albergo-Kanwar-Shanahan
PRD 100 (2019) 034515; Kanwar et al PRL 125 (2020) 121601).

Two samplers, each run as N_CHAINS parallel CONTINUOUS Markov chains (state_{t+1}
depends on state_t), measured every save-step; tau_int is estimated with the
Wolff Gamma-method (snf_xy.uwerr) using the parallel chains as independent
replica (Abbott et al 2202.11712 run many parallel chains rather than one long
chain -- valid as long as each chain is genuinely continuous).

  * local MC   : checkerboard Metropolis + overrelaxation, k_sweep sweeps per
                 saved measurement (the standard local algorithm; shows CSD).
  * SNF-IMH    : independence Metropolis with the trained SNF as proposal.
                 Each step draws an INDEPENDENT proposal (prior draw -> flow,
                 with work W'); accept with  min(1, exp(-(W'-W_cur))).  The only
                 autocorrelation is from rejections, so tau_int -> 1/2 as the
                 acceptance -> 1, and stays ~flat in L (no critical slowing down).

Output per L appended to tau_int_chains.json and series dumped to
tau_int_series_L{L}.npz.
"""
import argparse, math, os, time, json
import numpy as np
import torch

from snf_xy.physics import XYAction, energy_density, magnetization, internal_energy_total
from snf_xy.mc_local import init_update_local, local_thermalize, local_sweep
from snf_xy.montecarlo import checkerboard_masks, NED_update
from snf_xy import flow as fw
from snf_xy.uwerr import mean_uwerr, chi_uwerr
from diag_paired import load_flow_from_ckpt, train_snf


@torch.no_grad()
def local_chain_tau(L, beta, n_chains, n_save, k_sweep, n_or, n_therm, device, dtype):
    """n_chains parallel CONTINUOUS local-MC chains; measure every k_sweep sweeps."""
    masks = checkerboard_masks(L, L, device, dtype)
    delta = min(math.pi, 2.0 / max(beta, 0.2))
    theta = local_thermalize(n_chains, L, beta, 1.0, device, dtype,
                             n_therm=n_therm, n_or=n_or)
    E = np.empty((n_chains, n_save), np.float64)
    M = np.empty_like(E)
    for s in range(n_save):
        for _ in range(k_sweep):
            theta = local_sweep(theta, beta, 1.0, delta, masks, n_or=n_or)
        E[:, s] = internal_energy_total(theta).cpu().numpy()
        M[:, s] = magnetization(theta).cpu().numpy()
    return E, M


@torch.no_grad()
def snf_imh_tau(flow, pool0, action, b0, refresh, n_chains, n_save, device, dtype):
    """n_chains parallel independence-Metropolis chains with the SNF as proposal.
    Proposal is independent of the current chain state; accept exp(-(W'-W_cur))."""
    pool = pool0.clone()

    def propose():
        nonlocal pool
        pool = refresh(pool, b0)
        idx = torch.randint(0, pool.shape[0], (n_chains,), device=device)
        x = pool[idx]
        s0 = action(x, b0)
        xo, w, *_ = flow(x, s0)            # w = work W along the path
        return xo, w

    xc, Wc = propose()
    E = np.empty((n_chains, n_save), np.float64)
    M = np.empty_like(E)
    acc_total = 0.0
    for s in range(n_save):
        xp, Wp = propose()
        a = torch.exp(-(Wp - Wc)).clamp(max=1.0)
        accept = torch.rand(n_chains, device=device) < a
        xc = torch.where(accept[:, None, None], xp, xc)
        Wc = torch.where(accept, Wp, Wc)
        acc_total += float(accept.float().mean())
        E[:, s] = internal_energy_total(xc).cpu().numpy()
        M[:, s] = magnetization(xc).cpu().numpy()
    return E, M, acc_total / n_save


def tau_for(E, M, beta, V, S=1.5):
    """Gamma-method tau_int for E_total, |m|, and chi, using parallel chains
    as independent replica."""
    n_chains, n_save = E.shape
    rep = [n_save] * n_chains
    e_flat = E.reshape(-1)
    m_flat = M.reshape(-1)
    r_e = mean_uwerr(e_flat, S=S, replica=rep)
    r_m = mean_uwerr(m_flat, S=S, replica=rep)
    r_chi = chi_uwerr(m_flat, beta, V, S=S, replica=rep)
    return {
        'energy': {'tau': r_e['tau_int'], 'dtau': r_e['dtau_int']},
        'mag':    {'tau': r_m['tau_int'], 'dtau': r_m['dtau_int']},
        'chi':    {'tau': r_chi['tau_int'], 'dtau': r_chi['dtau_int']},
    }


def bench(fn, n_warm, n_rep, device):
    """Wall-clock per call.  A synchronisation barrier is required because CUDA
    launches are asynchronous; perf_counter rather than cuda.Event because at
    these volumes the launch overhead dominates and belongs in the cost."""
    for _ in range(n_warm):
        fn()
    if device != 'cpu':
        torch.cuda.synchronize(device)
    t0 = time.perf_counter()
    for _ in range(n_rep):
        fn()
    if device != 'cpu':
        torch.cuda.synchronize(device)
    return (time.perf_counter() - t0) / n_rep


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--Ls', default='16,32,64,128')
    ap.add_argument('--beta_tar', type=float, default=1.12)
    ap.add_argument('--gap', type=float, default=0.10)
    ap.add_argument('--n_step', type=int, default=64)
    ap.add_argument('--smearing_steps', type=int, default=2)
    ap.add_argument('--n_or', type=int, default=2)
    ap.add_argument('--n_chains', type=int, default=64)
    ap.add_argument('--n_save', type=int, default=4000)
    ap.add_argument('--k_sweep', type=int, default=1,
                    help='local-MC sweeps per saved measurement (tau in these units)')
    ap.add_argument('--pool', type=int, default=512)
    ap.add_argument('--batch', type=int, default=64)
    ap.add_argument('--N_era', type=int, default=20)
    ap.add_argument('--N_epoch', type=int, default=6)
    ap.add_argument('--base_lr', type=float, default=3e-3)
    ap.add_argument('--rho_max', type=float, default=0.24)
    ap.add_argument('--shells', default='NN1,NN4')
    ap.add_argument('--ckpt_tmpl',
                    default='ckpts_matrix_L{L}/snf_O2_L{L}_bt{bt:.3f}_g{gap:.3f}.pt')
    ap.add_argument('--seed', type=int, default=1234)
    ap.add_argument('--device', default='cuda')
    ap.add_argument('--out', default='tau_int_chains.json')
    ap.add_argument('--series_tmpl', default='tau_int_series_L{L}.npz')
    ap.add_argument('--arms', default='local,snf_imh,ne_imh')
    ap.add_argument('--bench_rep', type=int, default=10)
    ap.add_argument('--bench_warm', type=int, default=3)
    args = ap.parse_args()

    dtype = torch.float32
    torch.set_default_dtype(dtype)
    device = args.device if torch.cuda.is_available() else 'cpu'
    action = XYAction(2)
    arms = [a.strip() for a in args.arms.split(',') if a.strip()]
    assert set(arms) <= {'local', 'snf_imh', 'ne_imh'} and arms
    if 'local' not in arms or 'snf_imh' not in arms:
        print(f"arms={arms}: the random stream differs from the full run, so "
              f"these numbers are not comparable with production", flush=True)

    results = {}
    if os.path.exists(args.out):
        try:
            results = json.load(open(args.out))
        except Exception:
            results = {}

    for L in [int(x) for x in args.Ls.split(',')]:
        torch.manual_seed(args.seed)
        b0 = args.beta_tar - args.gap
        V = L * L
        delta0 = min(math.pi, 2.0 / max(b0, 0.2))
        masks = checkerboard_masks(L, L, device, dtype)
        pool0 = local_thermalize(args.pool, L, b0, 1.0, device, dtype,
                                 n_therm=max(800, 30 * L), n_or=2)
        refresh = lambda pl, b: local_sweep(pl, b, 1.0, delta0, masks, n_or=1)
        betas = torch.linspace(b0 + args.gap / args.n_step, args.beta_tar,
                               args.n_step, device=device, dtype=dtype)
        update = init_update_local(L, L, device, dtype, n_or=args.n_or)

        ckpt = args.ckpt_tmpl.format(L=L, bt=args.beta_tar, gap=args.gap)
        flow_snf = None
        if os.path.exists(ckpt):
            flow_snf = load_flow_from_ckpt(ckpt, action, betas, update, device, dtype)
            print(f"L={L}: loaded SNF ckpt {ckpt}", flush=True)
        elif 'snf_imh' in arms:
            flow_snf, _ = train_snf(action, betas, b0, update, refresh,
                                    pool0, L, device, dtype, args)
            print(f"L={L}: trained SNF (no ckpt found)", flush=True)

        flow_ne = fw.make_NED(betas, action, update, device)
        flow_ne.eval()
        assert flow_ne.couplings is betas and len(flow_ne.layers) == args.n_step
        assert all(isinstance(l, NED_update) and l.update is update
                   for l in flow_ne.layers)
        assert sum(p.numel() for p in flow_ne.parameters()) == 0
        if flow_snf is not None:
            assert flow_snf.couplings is betas
            assert [float(l.beta) for l in flow_ne.layers] == \
                   [float(l.beta) for l in flow_snf.layers
                    if isinstance(l, NED_update)]

        rec = results.get(str(L), {})
        rec.update({'L': L, 'beta_tar': args.beta_tar, 'n_chains': args.n_chains,
                    'n_save': args.n_save, 'k_sweep': args.k_sweep,
                    'n_step': args.n_step, 'arms': arms})
        series = {'L': L, 'beta_tar': args.beta_tar}
        pool_sig = float(pool0.double().sum())

        if 'local' in arms:
            t0 = time.time()
            E_loc, M_loc = local_chain_tau(L, args.beta_tar, args.n_chains,
                                           args.n_save, args.k_sweep, args.n_or,
                                           n_therm=max(1000, 40 * L),
                                           device=device, dtype=dtype)
            tau_loc = tau_for(E_loc, M_loc, args.beta_tar, V)
            rec['local'] = tau_loc
            series.update(E_loc=E_loc, M_loc=M_loc)
            print(f"  local  tau_int: E={tau_loc['energy']['tau']:.2f} "
                  f"|m|={tau_loc['mag']['tau']:.2f} "
                  f"chi={tau_loc['chi']['tau']:.2f} "
                  f"({time.time() - t0:.0f}s)", flush=True)

        # Common random numbers: the two IMH arms draw in an identical pattern
        # (smearing is deterministic, the kernel's draws are fixed-shape), so
        # replaying the stream pairs them step by step.
        rng_cpu = torch.get_rng_state()
        rng_gpu = torch.cuda.get_rng_state(device) if device != 'cpu' else None

        if 'snf_imh' in arms:
            t0 = time.time()
            E_snf, M_snf, acc = snf_imh_tau(flow_snf, pool0, action, b0, refresh,
                                            args.n_chains, args.n_save,
                                            device, dtype)
            tau_snf = tau_for(E_snf, M_snf, args.beta_tar, V)
            rec['snf_imh'] = tau_snf
            rec['snf_acc'] = acc
            series.update(E_snf=E_snf, M_snf=M_snf)
            print(f"  SNF-IMH tau_int: E={tau_snf['energy']['tau']:.2f} "
                  f"|m|={tau_snf['mag']['tau']:.2f} "
                  f"chi={tau_snf['chi']['tau']:.2f} "
                  f"acc={acc:.4f} ({time.time() - t0:.0f}s)", flush=True)

        if 'ne_imh' in arms:
            torch.set_rng_state(rng_cpu)
            if rng_gpu is not None:
                torch.cuda.set_rng_state(rng_gpu, device)
            t0 = time.time()
            E_ne, M_ne, acc_ne = snf_imh_tau(flow_ne, pool0, action, b0, refresh,
                                             args.n_chains, args.n_save,
                                             device, dtype)
            tau_ne = tau_for(E_ne, M_ne, args.beta_tar, V)
            rec['ne_imh'] = tau_ne
            rec['ne_acc'] = acc_ne
            rec['crn_snf_ne'] = 'snf_imh' in arms
            series.update(E_ne=E_ne, M_ne=M_ne)
            print(f"  NE-IMH  tau_int: E={tau_ne['energy']['tau']:.2f} "
                  f"|m|={tau_ne['mag']['tau']:.2f} "
                  f"chi={tau_ne['chi']['tau']:.2f} "
                  f"acc={acc_ne:.4f} ({time.time() - t0:.0f}s)", flush=True)
            if acc_ne * args.n_save < 50:
                print(f"  WARNING: NE acceptance {acc_ne:.4g} implies tau >~ "
                      f"{1 / max(acc_ne, 1e-12):.0f}; {args.n_save} saves per "
                      f"chain cannot resolve it, treat tau as a lower bound",
                      flush=True)

        assert float(pool0.double().sum()) == pool_sig

        if args.bench_rep > 0:
            theta_b = local_thermalize(args.n_chains, L, args.beta_tar, 1.0,
                                       device, dtype, n_therm=50, n_or=args.n_or)
            delta_t = min(math.pi, 2.0 / max(args.beta_tar, 0.2))

            def _loc():
                t = theta_b
                for _ in range(args.k_sweep):
                    t = local_sweep(t, args.beta_tar, 1.0, delta_t, masks,
                                    n_or=args.n_or)
                return t

            def _prop(fl):
                def f():
                    p = refresh(pool0, b0)
                    idx = torch.randint(0, p.shape[0], (args.n_chains,),
                                        device=device)
                    x = p[idx]
                    return fl(x, action(x, b0))
                return f

            timing = {
                'local_step_s': bench(_loc, args.bench_warm, args.bench_rep, device),
                'ne_prop_s': bench(_prop(flow_ne), args.bench_warm,
                                   args.bench_rep, device),
                'refresh_s': bench(lambda: refresh(pool0, b0), args.bench_warm,
                                   args.bench_rep, device),
                'n_chains': args.n_chains, 'k_sweep': args.k_sweep,
                'n_or': args.n_or, 'n_step': args.n_step, 'pool': args.pool,
                'rep': args.bench_rep,
                'gpu': torch.cuda.get_device_name(device) if device != 'cpu'
                       else 'cpu',
            }
            if flow_snf is not None:
                timing['snf_prop_s'] = bench(_prop(flow_snf), args.bench_warm,
                                             args.bench_rep, device)
            rec['timing'] = timing
            print(f"  timing/step: local={timing['local_step_s'] * 1e3:.1f}ms "
                  f"NE={timing['ne_prop_s'] * 1e3:.1f}ms "
                  f"SNF={timing.get('snf_prop_s', float('nan')) * 1e3:.1f}ms "
                  f"(refresh={timing['refresh_s'] * 1e3:.1f}ms)", flush=True)

        results[str(L)] = rec
        with open(args.out, 'w') as f:
            json.dump(results, f, indent=2)
        npz = args.series_tmpl.format(L=L)
        np.savez_compressed(npz, **series)
        print(f"  saved -> {args.out} + {npz}", flush=True)


if __name__ == '__main__':
    main()
