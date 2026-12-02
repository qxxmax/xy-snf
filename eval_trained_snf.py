#!/usr/bin/env python3
"""Forward-only evaluation of a trained SNF: load checkpoint, compute
ESS_frac, var(W), <W> over a much larger batch than training (no grad
graph -> much smaller memory).  Reports physical observables vs HMC ref
where available.
"""
import argparse, math, os, time, json
import numpy as np
import torch
from snf_xy.physics import XYAction
from snf_xy import physics as P
from snf_xy.mc_local import init_update_local, local_thermalize, local_sweep
from snf_xy.montecarlo import checkerboard_masks, init_update as init_update_heatbath
from snf_xy.smearing import XYStoutSmearing
from snf_xy.smearing_o2 import XYStoutSmearingO2
from snf_xy import flow as fw


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--device', type=str, default='cuda')
    ap.add_argument('--ckpt', type=str, required=True)
    ap.add_argument('--L', type=int, required=True)
    ap.add_argument('--beta0', type=float, default=0.85)
    ap.add_argument('--beta_tar', type=float, default=1.25)
    ap.add_argument('--n_step', type=int, default=64)
    ap.add_argument('--smearing_steps', type=int, default=2)
    ap.add_argument('--n_or', type=int, default=2)
    ap.add_argument('--batch', type=int, default=64)
    ap.add_argument('--pool', type=int, default=128)
    ap.add_argument('--n_meas', type=int, default=20)
    ap.add_argument('--out', type=str, default=None)
    ap.add_argument('--kernel', type=str, default='local',
                    choices=['local', 'wolff', 'heatbath'])
    args = ap.parse_args()

    dtype = torch.float32
    torch.set_default_dtype(dtype)
    device = args.device if torch.cuda.is_available() else 'cpu'
    L = args.L; b0 = args.beta0; bt = args.beta_tar
    action = XYAction(2)
    if args.kernel == 'wolff':
        from train_cluster_vs_local import init_wolff_kernel
        update = init_wolff_kernel(L, device, dtype, n_local=1, n_or=1)
    elif args.kernel == 'heatbath':
        update = init_update_heatbath(L, L, 2, args.n_or, device, dtype)
    else:
        update = init_update_local(L, L, device, dtype, n_or=args.n_or)
    masks = checkerboard_masks(L, L, device, dtype)
    delta0 = min(math.pi, 2.0 / max(b0, 0.2))

    print(f"\n=== Eval trained SNF: L={L}, beta {b0}->{bt}, "
          f"n_step={args.n_step}, batch={args.batch}, n_meas={args.n_meas} ===")
    print(f"loading ckpt: {args.ckpt}")
    print("thermalising pool ...", flush=True)
    t0 = time.time()
    pool = local_thermalize(args.pool, L, b0, 1.0, device, dtype,
                              n_therm=max(400, 15 * L), n_or=2)
    print(f"  ready in {time.time()-t0:.0f}s")

    betas = torch.linspace(b0 + (bt - b0) / args.n_step, bt, args.n_step,
                            device=device, dtype=dtype)
    sd = torch.load(args.ckpt, map_location=device)
    ckpt_method = sd.get('method', 'NN1')
    ckpt_shells = sd.get('shells', None)
    ckpt_smearing_steps = int(sd.get('smearing_steps', args.smearing_steps))
    ckpt_rho_max = float(sd.get('rho_max', 0.24))

    def sf():
        if ckpt_method == 'O2' or ckpt_shells is not None:
            shells = tuple(str(ckpt_shells).split(',')) if ckpt_shells is not None else ('NN1', 'NN4')
            return XYStoutSmearingO2(L, L, 2, device, dtype,
                                     smearing_steps=ckpt_smearing_steps,
                                     shells=shells,
                                     rho_max_total=ckpt_rho_max)
        return XYStoutSmearing(L, L, 2, device, dtype,
                               smearing_steps=ckpt_smearing_steps,
                               rho_max=ckpt_rho_max)

    flow_ne = fw.make_NED(betas, action, update, device)
    flow_snf = fw.make_SNF(betas, action, update, sf, device)
    flow_snf.load_state_dict(sd['flow_state'])

    # ---- Collect W ----
    V = L * L
    def collect(flow, name):
        Ws = []; obs = {k: [] for k in ['energy', 'mag', 'vortex', '_M', '_E']}
        for i in range(args.n_meas):
            if i % 4 == 0:
                pool_ = local_sweep(pool, b0, 1.0, delta0, masks, n_or=1)
            else:
                pool_ = pool
            idx = torch.randint(0, pool_.shape[0], (args.batch,), device=device)
            x = pool_[idx]
            s0 = action(x, b0)
            xo, w, *_ = flow(x, s0)
            Ws.append(w.cpu().numpy())
            obs['energy'].append(P.energy_density(xo).cpu().numpy())
            obs['mag'].append(P.magnetization(xo).cpu().numpy())
            obs['vortex'].append(P.vortex_density(xo).cpu().numpy())
            obs['_M'].append(P.magnetization(xo).cpu().numpy())
            obs['_E'].append(P.internal_energy_total(xo).cpu().numpy())
        W = np.concatenate(Ws)
        for k in obs: obs[k] = np.concatenate(obs[k])
        # reweighted observables
        lw = -W; lw = lw - lw.max()
        w_norm = np.exp(lw); w_norm /= w_norm.sum()
        ess = (w_norm.sum() ** 2) / (w_norm ** 2).sum()
        ess_frac = ess / len(W)
        m1 = (w_norm * obs['_M']).sum()
        m2 = (w_norm * obs['_M'] ** 2).sum()
        e1 = (w_norm * obs['_E']).sum()
        e2 = (w_norm * obs['_E'] ** 2).sum()
        out = {
            'name': name,
            'N': int(len(W)),
            'W_mean': float(W.mean()),
            'W_var': float(W.var()),
            'ESS_frac': float(ess_frac),
            'energy_rw': float((w_norm * obs['energy']).sum()),
            'mag_rw': float((w_norm * obs['mag']).sum()),
            'vortex_rw': float((w_norm * obs['vortex']).sum()),
            'chi_rw': float(bt * V * (m2 - m1 ** 2)),
            'cv_rw': float(bt ** 2 / V * (e2 - e1 ** 2)),
        }
        return out, W

    print("eval NE-MCMC ..."); t0 = time.time()
    res_ne, W_ne = collect(flow_ne, 'NE-MCMC')
    print(f"  {time.time()-t0:.0f}s. ESS_frac={res_ne['ESS_frac']:.4f} "
          f"varW={res_ne['W_var']:.3f}")
    print("eval SNF ..."); t0 = time.time()
    res_snf, W_snf = collect(flow_snf, 'SNF')
    print(f"  {time.time()-t0:.0f}s. ESS_frac={res_snf['ESS_frac']:.4f} "
          f"varW={res_snf['W_var']:.3f}")
    gain = res_snf['ESS_frac'] / max(res_ne['ESS_frac'], 1e-12)
    print(f"\nESS gain SNF/NE = {gain:.2f}x")

    out_data = {'L': L, 'beta0': b0, 'beta_tar': bt, 'n_step': args.n_step,
                  'batch_eval': args.batch, 'n_meas': args.n_meas,
                  'NE': res_ne, 'SNF': res_snf, 'ESS_gain': gain,
                  'ckpt': args.ckpt}
    out_path = args.out or args.ckpt.replace('.pt', '_eval.json')
    with open(out_path, 'w') as f:
        json.dump(out_data, f, indent=2)
    print(f"saved -> {out_path}")
    return out_data


if __name__ == '__main__':
    main()
