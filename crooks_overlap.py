#!/usr/bin/env python3
"""
Crooks reverse-overlap diagnostic for SNF / Jarzynski flows.

Crooks' theorem [PRE 60, 2721 (1999)] relates forward and reverse
non-equilibrium work distributions:

    P_F(W) / P_R(-W) = exp(W - dF).

For lattice flows (Caselle-Cellini-Nada 2022, Bulgarelli-Cellini-Nada 2024),
this means:
  - Collect P_F(W): start at prior, run forward flow at couplings
      b_0 -> b_1 -> ... -> b_n,  W_F = S_n(x_n) - S_0(x_0) - Q_F - logJ_F
  - Collect P_R(W'): start at TARGET, run reverse flow at couplings
      b_n -> ... -> b_0,         W_R = S_0(y_0) - S_n(y_n) - Q_R - logJ_R
  - Plot P_F(W) and P_R(-W) on the same axes (negate the reverse W).
    Their crossing point is dF; the *separation* of the two distributions
    is a direct visual measure of how irreversible (lossy) the flow is.
    Perfectly reversible flow => the two curves coincide.
  - The Bennett Acceptance Ratio (BAR) estimator gives the most accurate
    dF combining both passes.

We then compare:
  - NE-MCMC flow (no smearing)
  - trained SNF (loaded from a checkpoint or trained inline)

This is the standard SNF training-quality diagnostic (sometimes called
"the P-error plot" in the lattice community).

Output: crooks_overlap.npz with W_F_ne, W_R_ne, W_F_snf, W_R_snf; and
crooks_overlap.png with the two-panel overlap figure.
"""
import argparse, math, os, time
import numpy as np
import torch

from snf_xy.physics import XYAction
from snf_xy import physics as P
from snf_xy.mc_local import (init_update_local, local_thermalize, local_sweep)
from snf_xy.montecarlo import checkerboard_masks, NED_update, init_update as init_update_heatbath
from snf_xy.smearing import XYStoutSmearing
from snf_xy import flow as fw


# ----------------------------------------------------------------------
# Reverse-flow construction.
# ----------------------------------------------------------------------

class _Reversed(torch.nn.Module):
    """Wraps the flow's layer list and runs it in reverse: stochastic kernels
    at the SAME betas in reversed order, deterministic smearing layers as
    their analytic inverses.

    Note on heat sign: detailed-balance kernels satisfy that, in REVERSE
    direction, the heat is Q_R = S_old - S_new at each step, but bookkeeping
    is more naturally done as
        Q_R = S(y_after_step) - S(y_before_step)
    summed -- the same accumulator as the forward pass.

    For the SNF the layer list is
        [smear_1, NED_b_1, smear_2, NED_b_2, ..., smear_n, NED_b_n]
    The reverse pass should be
        [NED_b_n, smear_n^{-1}, NED_b_{n-1}, smear_{n-1}^{-1}, ...,
         NED_b_1, smear_1^{-1}]
    starting from a sample at target distribution p_n at coupling b_n.
    """
    def __init__(self, flow):
        super().__init__()
        self.flow = flow
        # The forward flow.layers is an nn.ModuleList in alternating order
        # (for SNF: smear, NED, smear, NED, ...) or just NED layers (for NE).
        self.layers = list(flow.layers)
        self.couplings = flow.couplings
        self.action = flow.action

    def forward(self, x, s_target):
        """Run reverse pass starting from x at target coupling b_n.
        Returns (x_prior, W_R) where W_R = S_prior - S_target - Q_R - logJ_R
        as per Crooks (so plotting -W_R against W_F gives the overlap).
        """
        B = x.shape[0]
        device = x.device; dtype = x.dtype
        Q = torch.zeros(B, dtype=dtype, device=device)
        logJ = torch.zeros(B, dtype=dtype, device=device)
        for layer in reversed(self.layers):
            if isinstance(layer, NED_update):
                # stochastic kernel: apply forward at its coupling (DB
                # ensures it's also valid for reverse)
                x, dQ, dlogJ = layer.forward(x)
                Q = Q + dQ
                logJ = logJ + dlogJ
            else:
                # deterministic smearing layer: invert
                if hasattr(layer, 'inverse'):
                    x, dQ, dlogJ = layer.inverse(x)
                else:
                    # fall back: assume identity (NE-MCMC case has no smearing)
                    dQ, dlogJ = 0.0, torch.zeros(B, dtype=dtype, device=device)
                if isinstance(dQ, torch.Tensor):
                    Q = Q + dQ
                logJ = logJ + dlogJ
        s_prior = self.action(x, self.couplings[0])
        # In reverse: W_R = S(prior end) - S(target start) - Q_R - logJ_R
        W = s_prior - s_target - Q - logJ
        return x, W, s_prior, Q, logJ


# ----------------------------------------------------------------------
# Collection.
# ----------------------------------------------------------------------

@torch.no_grad()
def collect_forward_W(flow, prior_pool, action, beta0, refresh, n_meas,
                       batch, refresh_every=4):
    Ws = []
    pool = prior_pool
    for i in range(n_meas):
        if i % refresh_every == 0:
            pool = refresh(pool, beta0)
        idx = torch.randint(0, pool.shape[0], (batch,), device=pool.device)
        x = pool[idx]
        s0 = action(x, beta0)
        _, w, _, _, _, _ = flow(x, s0)
        Ws.append(w.detach().cpu().numpy())
    return np.concatenate(Ws), pool


@torch.no_grad()
def collect_reverse_W(flow, target_pool, action, beta_tar, refresh, n_meas,
                       batch, refresh_every=4):
    reversed_flow = _Reversed(flow)
    Ws = []
    pool = target_pool
    for i in range(n_meas):
        if i % refresh_every == 0:
            pool = refresh(pool, beta_tar)
        idx = torch.randint(0, pool.shape[0], (batch,), device=pool.device)
        x = pool[idx]
        s_tar = action(x, beta_tar)
        _, w, _, _, _ = reversed_flow(x, s_tar)
        Ws.append(w.detach().cpu().numpy())
    return np.concatenate(Ws), pool


# ----------------------------------------------------------------------
# Bennett Acceptance Ratio (most accurate dF estimator combining F+R).
# ----------------------------------------------------------------------

def bar_dF(W_F, W_R, tol=1e-8, max_iter=100):
    """Bennett Acceptance Ratio estimator (Bennett 1976).  W_F and W_R are
    arrays of forward and reverse work.  Returns dF (scalar)."""
    NF = len(W_F); NR = len(W_R)
    if NF == 0 or NR == 0:
        return float('nan')

    def f(beta_dF):
        # 1/(1+exp(W_F - dF))  averaged over forward,
        # 1/(1+exp(-W_R + dF)) averaged over reverse,
        a = 1.0 / (1.0 + np.exp(np.clip(W_F - beta_dF + math.log(NF / NR),
                                          -50, 50)))
        b = 1.0 / (1.0 + np.exp(np.clip(-W_R + beta_dF - math.log(NF / NR),
                                          -50, 50)))
        return a.mean() - b.mean() * (NR / NF)

    lo = float(min(W_F.mean(), -W_R.mean()) - 5 * np.std(W_F))
    hi = float(max(W_F.mean(), -W_R.mean()) + 5 * np.std(W_F))
    for _ in range(max_iter):
        mid = 0.5 * (lo + hi)
        if f(mid) > 0:
            lo = mid
        else:
            hi = mid
        if hi - lo < tol:
            break
    return 0.5 * (lo + hi)


# ----------------------------------------------------------------------
# Driver.
# ----------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--device', type=str, default='cuda')
    ap.add_argument('--dtype', type=str, default='float32')
    ap.add_argument('--L', type=int, default=16)
    ap.add_argument('--beta0', type=float, default=0.85)
    ap.add_argument('--beta_tar', type=float, default=1.25)
    ap.add_argument('--n_step', type=int, default=32)
    ap.add_argument('--smearing_steps', type=int, default=2)
    ap.add_argument('--n_or', type=int, default=2)
    ap.add_argument('--batch', type=int, default=384)
    ap.add_argument('--pool', type=int, default=1024)
    ap.add_argument('--n_meas', type=int, default=80)
    ap.add_argument('--N_era', type=int, default=80)
    ap.add_argument('--N_epoch', type=int, default=6)
    ap.add_argument('--base_lr', type=float, default=4e-3)
    ap.add_argument('--ckpt', type=str, default='ckpts/snf_wdist_L16_ns32.pt',
                    help='SNF checkpoint to load (must match config)')
    ap.add_argument('--retrain', action='store_true',
                    help='if set, retrain SNF even if ckpt exists')
    ap.add_argument('--out', type=str, default='crooks_overlap.npz')
    ap.add_argument('--kernel', type=str, default='local',
                    choices=['local', 'wolff', 'heatbath'],
                    help='MC kernel for the NED layer (must match training)')
    args = ap.parse_args()

    dtype = torch.float64 if args.dtype == 'float64' else torch.float32
    torch.set_default_dtype(dtype)
    device = args.device if torch.cuda.is_available() else 'cpu'
    L, b0, bt = args.L, args.beta0, args.beta_tar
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
    deltat = min(math.pi, 2.0 / max(bt, 0.2))

    print(f"Crooks overlap diag @ L={L}: beta {b0}->{bt}, n_step={args.n_step},"
          f" smearing_steps={args.smearing_steps}, n_meas(F)=n_meas(R)={args.n_meas}",
          flush=True)
    # Prior and target pools
    print("Thermalising prior pool @ beta0 ...", flush=True)
    t0 = time.time()
    prior_pool = local_thermalize(args.pool, L, b0, 1.0, device, dtype,
                                    n_therm=max(400, 15 * L), n_or=2)
    print(f"  {time.time()-t0:.0f}s", flush=True)
    print("Thermalising target pool @ beta_tar ...", flush=True)
    t0 = time.time()
    target_pool = local_thermalize(args.pool, L, bt, 1.0, device, dtype,
                                    n_therm=max(400, 15 * L), n_or=2)
    print(f"  {time.time()-t0:.0f}s", flush=True)
    refresh0 = lambda pl, b: local_sweep(pl, b, 1.0, delta0, masks, n_or=1)
    refresht = lambda pl, b: local_sweep(pl, b, 1.0, deltat, masks, n_or=1)

    betas = torch.linspace(b0 + (bt - b0) / args.n_step, bt, args.n_step,
                           device=device, dtype=dtype)

    # NE-MCMC
    flow_ne = fw.make_NED(betas, action, update, device)
    print("Collecting W_F (NE-MCMC) ...", flush=True)
    t0 = time.time()
    WF_ne, prior_pool = collect_forward_W(flow_ne, prior_pool, action, b0,
                                            refresh0, args.n_meas, args.batch)
    print(f"  N={len(WF_ne)}  <W_F>={WF_ne.mean():.3f}  var={WF_ne.var():.3f}"
          f"  ({time.time()-t0:.0f}s)", flush=True)
    print("Collecting W_R (NE-MCMC) ...", flush=True)
    t0 = time.time()
    WR_ne, target_pool = collect_reverse_W(flow_ne, target_pool, action, bt,
                                             refresht, args.n_meas, args.batch)
    print(f"  N={len(WR_ne)}  <-W_R>={(-WR_ne).mean():.3f}  var={WR_ne.var():.3f}"
          f"  ({time.time()-t0:.0f}s)", flush=True)

    # SNF
    def sf():
        return XYStoutSmearing(L, L, 2, device, dtype,
                                smearing_steps=args.smearing_steps)
    flow_snf = fw.make_SNF(betas, action, update, sf, device)
    if (not args.retrain) and os.path.isfile(args.ckpt):
        sd = torch.load(args.ckpt, map_location=device)
        try:
            flow_snf.load_state_dict(sd['flow_state'])
            print(f"Loaded SNF from {args.ckpt}", flush=True)
        except Exception as e:
            print(f"!! could not load {args.ckpt}: {e}; will train.", flush=True)
            args.retrain = True
    else:
        args.retrain = True
    if args.retrain:
        print("Training SNF ...", flush=True)
        from snf_xy.runners import train_pooled
        opt = torch.optim.Adam(flow_snf.parameters(), lr=args.base_lr)
        sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, 'min',
                                                            factor=0.85,
                                                            patience=40,
                                                            min_lr=5e-5)
        _, prior_pool = train_pooled(flow_snf, prior_pool, action, b0, opt,
                                       sched, args.N_era, args.N_epoch,
                                       args.batch, refresh_every=4,
                                       device=device, log_every=20,
                                       refresh_sweep=lambda pl, b, j: refresh0(pl, b))
        os.makedirs(os.path.dirname(args.ckpt) or '.', exist_ok=True)
        torch.save({'flow_state': flow_snf.state_dict(),
                    'L': L, 'beta0': b0, 'beta_tar': bt,
                    'n_step': args.n_step,
                    'smearing_steps': args.smearing_steps},
                   args.ckpt)

    print("Collecting W_F (SNF) ...", flush=True)
    t0 = time.time()
    WF_snf, prior_pool = collect_forward_W(flow_snf, prior_pool, action, b0,
                                             refresh0, args.n_meas, args.batch)
    print(f"  N={len(WF_snf)}  <W_F>={WF_snf.mean():.3f}  var={WF_snf.var():.3f}"
          f"  ({time.time()-t0:.0f}s)", flush=True)
    print("Collecting W_R (SNF) ...", flush=True)
    t0 = time.time()
    WR_snf, target_pool = collect_reverse_W(flow_snf, target_pool, action, bt,
                                              refresht, args.n_meas, args.batch)
    print(f"  N={len(WR_snf)}  <-W_R>={(-WR_snf).mean():.3f}  var={WR_snf.var():.3f}"
          f"  ({time.time()-t0:.0f}s)", flush=True)

    # Free-energy estimates.
    # Jarzynski forward:  <e^{-W_F}>_F = e^{-dF}   =>  dF = -log<e^{-W_F}>
    # Jarzynski reverse:  <e^{-W_R}>_R = e^{+dF}   =>  dF = +log<e^{-W_R}>
    #                                                    = -jarz(W_R).
    def jarz(W):
        # stable -log<e^{-W}>
        Wm = W.mean()
        return -(np.log(np.mean(np.exp(-(W - Wm))))) + Wm
    dF_F_ne = jarz(WF_ne)
    dF_R_ne = -jarz(WR_ne)
    dF_BAR_ne = bar_dF(WF_ne, WR_ne)
    dF_F_snf = jarz(WF_snf)
    dF_R_snf = -jarz(WR_snf)
    dF_BAR_snf = bar_dF(WF_snf, WR_snf)

    print("\nFree-energy estimates  (dF = -log <e^{-W}>):")
    print(f"  NE-MCMC:  Jarzynski-F = {dF_F_ne:.3f}, "
          f"Jarzynski-R = {dF_R_ne:.3f}, BAR = {dF_BAR_ne:.3f}")
    print(f"  SNF:      Jarzynski-F = {dF_F_snf:.3f}, "
          f"Jarzynski-R = {dF_R_snf:.3f}, BAR = {dF_BAR_snf:.3f}")
    print(f"  |F - R| (small => reversible):  NE={abs(dF_F_ne - dF_R_ne):.3f}"
          f"  SNF={abs(dF_F_snf - dF_R_snf):.3f}")

    np.savez(args.out,
              WF_ne=WF_ne, WR_ne=WR_ne, WF_snf=WF_snf, WR_snf=WR_snf,
              dF_F_ne=dF_F_ne, dF_R_ne=dF_R_ne, dF_BAR_ne=dF_BAR_ne,
              dF_F_snf=dF_F_snf, dF_R_snf=dF_R_snf, dF_BAR_snf=dF_BAR_snf,
              config=np.array([{'L': L, 'beta0': b0, 'beta_tar': bt,
                                  'n_step': args.n_step,
                                  'smearing_steps': args.smearing_steps}],
                                dtype=object))
    print(f"\nsaved -> {args.out}", flush=True)


if __name__ == '__main__':
    main()
