#!/usr/bin/env python3
"""Crooks reverse-overlap diagnostic for phi^4 SNF.

The forward smearing is a linear affine map; its inverse is again linear
(divide by scale), so the reverse pass is straightforward to implement.

We collect P_F(W) (start at HMC-thermalised prior at kappa0, run flow
forward) and P_R(-W) (start at HMC-thermalised target at kappa_tar, run
flow in reverse), then plot both on the same axes.
"""
import argparse, math, os, time
import numpy as np
import torch
import torch.nn as nn
from snf_phi4.physics import Phi4Action
from snf_phi4.hmc import hmc_thermalize, init_hmc_kernel
from snf_phi4.smearing import Phi4Smearing
from snf_phi4.flow import (NEDPhi4, make_NED_phi4, make_SNF_phi4)


# Add inverse to Phi4Smearing on the fly (not strictly closed-form for
# rho!=0 but with scale dominant we can iterate).
def smearing_inverse(layer, phi):
    """Closed-form inverse of forward(): in reverse sublattice order, undo
    phi'_x = (1+a) phi_x + rho * sum_nbr(phi).  Since neighbours are frozen
    (other sublattice), this is a linear equation: phi_x = (phi'_x - rho *
    N(phi))/(1+a).
    """
    dlogJ = torch.zeros(phi.shape[0], dtype=phi.dtype, device=phi.device)
    V_per = phi.shape[1] * phi.shape[2] // 2
    for sm in reversed(range(layer.smearing_steps)):
        for eo_idx in reversed(range(len(layer.masks))):
            mask = layer.masks[eo_idx]
            scale, rho = layer.coef(sm, eo_idx)
            # neighbours of active sites = OPPOSITE sublattice, frozen
            from snf_phi4.smearing import _sym_neighbor_sum
            nbrs = _sym_neighbor_sum(phi)
            old = (phi - rho * nbrs) / scale
            phi = mask * old + (1.0 - mask) * phi
            dlogJ = dlogJ + torch.log(torch.abs(1.0 / scale)) * V_per
    return phi, 0.0, dlogJ


class ReversedPhi4Flow(nn.Module):
    def __init__(self, flow):
        super().__init__()
        self.flow = flow
        self.layers = list(flow.layers)
        self.couplings = flow.couplings
        self.action = flow.action

    @torch.no_grad()
    def forward(self, phi, s_target):
        B = phi.shape[0]
        Q = torch.zeros(B, dtype=phi.dtype, device=phi.device)
        logJ = torch.zeros(B, dtype=phi.dtype, device=phi.device)
        for layer in reversed(self.layers):
            if isinstance(layer, NEDPhi4):
                phi, dQ, dlj = layer.forward(phi)
                if isinstance(dQ, torch.Tensor): Q = Q + dQ
                logJ = logJ + dlj
            else:
                phi, _, dlj = smearing_inverse(layer, phi)
                logJ = logJ + dlj
        s_prior = self.action(phi, self.couplings[0])
        W = s_prior - s_target - Q - logJ
        return phi, W


@torch.no_grad()
def collect(flow_or_reverse, pool, action, beta_or_kappa, refresh, n_meas,
             batch, refresh_every=4):
    Ws = []
    for i in range(n_meas):
        if i % refresh_every == 0:
            pool = refresh(pool, beta_or_kappa)
        idx = torch.randint(0, pool.shape[0], (batch,), device=pool.device)
        x = pool[idx]
        s = action(x, beta_or_kappa)
        out = flow_or_reverse(x, s)
        if isinstance(out, tuple) and len(out) == 5:
            _, w, *_ = out
        elif isinstance(out, tuple) and len(out) == 2:
            _, w = out
        else:
            _, w, *_ = out
        Ws.append(w.detach().cpu().numpy())
    return np.concatenate(Ws), pool


def jarz(W):
    Wm = W.mean()
    return -np.log(np.mean(np.exp(-(W - Wm)))) + Wm


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--device', type=str, default='cuda')
    ap.add_argument('--L', type=int, default=16)
    ap.add_argument('--lam', type=float, default=0.022)
    ap.add_argument('--kappa0', type=float, default=0.24)
    ap.add_argument('--kappa_tar', type=float, default=0.30)
    ap.add_argument('--n_step', type=int, default=32)
    ap.add_argument('--smearing_steps', type=int, default=2)
    ap.add_argument('--batch', type=int, default=256)
    ap.add_argument('--pool', type=int, default=768)
    ap.add_argument('--n_meas', type=int, default=100)
    ap.add_argument('--ckpt', type=str, required=True)
    ap.add_argument('--out', type=str, default='crooks_overlap_phi4.npz')
    args = ap.parse_args()

    dtype = torch.float32; torch.set_default_dtype(dtype)
    device = args.device if torch.cuda.is_available() else 'cpu'
    L = args.L; k0, kt = args.kappa0, args.kappa_tar
    action = Phi4Action(lam=args.lam)
    hmc_kernel = init_hmc_kernel(lam=args.lam)

    # Prior pool at k0, target pool at kt
    print(f"Thermalising prior @ kappa0={k0} ...", flush=True)
    t0 = time.time()
    pool0, _ = hmc_thermalize(args.pool, L, k0, device, dtype, n_therm=300,
                                lam=args.lam)
    print(f"  {time.time()-t0:.0f}s", flush=True)
    print(f"Thermalising target @ kappa_tar={kt} ...", flush=True)
    t0 = time.time()
    poolt, _ = hmc_thermalize(args.pool, L, kt, device, dtype, n_therm=300,
                                lam=args.lam)
    print(f"  {time.time()-t0:.0f}s", flush=True)

    def refresh(pl, k): return hmc_kernel(pl, k)
    kappas = torch.linspace(k0 + (kt - k0) / args.n_step, kt, args.n_step,
                            device=device, dtype=dtype)

    flow_ne = make_NED_phi4(kappas, action, hmc_kernel, device)
    def sf(): return Phi4Smearing(L, device, dtype, smearing_steps=args.smearing_steps)
    flow_snf = make_SNF_phi4(kappas, action, hmc_kernel, sf, device)
    sd = torch.load(args.ckpt, map_location=device)
    flow_snf.load_state_dict(sd['flow_state'])
    print(f"Loaded SNF from {args.ckpt}", flush=True)

    # Forward (NE-MCMC, SNF)
    print("Forward W: NE-MCMC ...", flush=True); t0 = time.time()
    WF_ne, pool0 = collect(flow_ne, pool0, action, k0, refresh, args.n_meas, args.batch)
    print(f"  N={len(WF_ne)}  <W_F>={WF_ne.mean():.3f}  var={WF_ne.var():.3f}  ({time.time()-t0:.0f}s)", flush=True)
    print("Forward W: SNF ...", flush=True); t0 = time.time()
    WF_snf, pool0 = collect(flow_snf, pool0, action, k0, refresh, args.n_meas, args.batch)
    print(f"  N={len(WF_snf)}  <W_F>={WF_snf.mean():.3f}  var={WF_snf.var():.3f}  ({time.time()-t0:.0f}s)", flush=True)

    # Reverse
    rev_ne = ReversedPhi4Flow(flow_ne)
    rev_snf = ReversedPhi4Flow(flow_snf)
    print("Reverse W: NE-MCMC ...", flush=True); t0 = time.time()
    WR_ne, poolt = collect(rev_ne, poolt, action, kt, refresh, args.n_meas, args.batch)
    print(f"  N={len(WR_ne)}  <-W_R>={(-WR_ne).mean():.3f}  var={WR_ne.var():.3f}  ({time.time()-t0:.0f}s)", flush=True)
    print("Reverse W: SNF ...", flush=True); t0 = time.time()
    WR_snf, poolt = collect(rev_snf, poolt, action, kt, refresh, args.n_meas, args.batch)
    print(f"  N={len(WR_snf)}  <-W_R>={(-WR_snf).mean():.3f}  var={WR_snf.var():.3f}  ({time.time()-t0:.0f}s)", flush=True)

    dF_F_ne = jarz(WF_ne); dF_R_ne = -jarz(WR_ne)
    dF_F_snf = jarz(WF_snf); dF_R_snf = -jarz(WR_snf)
    print(f"\nNE: dF_F={dF_F_ne:.3f}, dF_R={dF_R_ne:.3f}, |F-R|={abs(dF_F_ne-dF_R_ne):.2f}")
    print(f"SNF: dF_F={dF_F_snf:.3f}, dF_R={dF_R_snf:.3f}, |F-R|={abs(dF_F_snf-dF_R_snf):.2f}")

    np.savez(args.out, WF_ne=WF_ne, WR_ne=WR_ne, WF_snf=WF_snf, WR_snf=WR_snf,
              config=np.array([{'L': L, 'kappa0': k0, 'kappa_tar': kt,
                                  'n_step': args.n_step,
                                  'smearing_steps': args.smearing_steps}],
                                dtype=object))
    print(f"\nsaved -> {args.out}", flush=True)


if __name__ == '__main__':
    main()
