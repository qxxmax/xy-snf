#!/usr/bin/env python3
"""Benchmark feasible lattice sizes on GPU: time + memory for the SNF pipeline."""
import argparse, time, torch
from snf_xy.physics import XYAction
from snf_xy.montecarlo import init_update
from snf_xy.distributions import PriorXY
from snf_xy.smearing import XYStoutSmearing
from snf_xy import flow as fw


def bench_L(L, beta0, beta_tar, beta_steps, smearing_steps, batch, device, dtype):
    D = 2
    action = XYAction(D)
    update = init_update(L, L, D, 1, device, dtype)
    prior = PriorXY((batch, L, L), action, beta0, 30, 2, device, dtype)
    betas = torch.linspace(beta0 + (beta_tar - beta0) / beta_steps, beta_tar,
                           beta_steps, device=device, dtype=dtype)

    def sf():
        return XYStoutSmearing(L, L, D, device, dtype, smearing_steps=smearing_steps)
    flow = fw.make_SNF(betas, action, update, sf, device)
    opt = torch.optim.Adam(flow.parameters(), lr=1e-3)

    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()

    # prior thermalization (Wolff)
    t0 = time.time()
    x, s0 = prior()
    torch.cuda.synchronize(); t_prior = time.time() - t0

    # one train step (forward + backward)
    t0 = time.time()
    x2, s2 = prior(cfgs=x)
    x2 = x2.detach(); s2 = s2.detach()
    xo, w, st, q, lj, _ = flow(x2, s2)
    loss = w.mean(); opt.zero_grad(); loss.backward(); opt.step()
    torch.cuda.synchronize(); t_train = time.time() - t0

    # eval forward (no grad)
    with torch.no_grad():
        t0 = time.time()
        for _ in range(5):
            xe, se = prior(cfgs=x)
            flow(xe, se)
        torch.cuda.synchronize(); t_eval5 = time.time() - t0

    mem = torch.cuda.max_memory_allocated() / 1e9
    return t_prior, t_train, t_eval5 / 5, mem, w.var().item()


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--Ls', type=str, default='16,32,64,128,256')
    p.add_argument('--batch', type=int, default=64)
    p.add_argument('--beta0', type=float, default=0.7)
    p.add_argument('--beta_tar', type=float, default=1.1)
    p.add_argument('--beta_steps', type=int, default=16)
    p.add_argument('--smearing_steps', type=int, default=2)
    p.add_argument('--dtype', type=str, default='float32')
    args = p.parse_args()
    dtype = torch.float64 if args.dtype == 'float64' else torch.float32
    torch.set_default_dtype(dtype)
    device = 'cuda'

    print(f"GPU={torch.cuda.get_device_name(0)}  dtype={args.dtype}  batch={args.batch}")
    print(f"beta {args.beta0}->{args.beta_tar}  steps={args.beta_steps}  "
          f"smearing_steps={args.smearing_steps}")
    print(f"{'L':>5}{'V':>8}{'prior(s)':>10}{'train(s)':>10}{'eval(s)':>10}"
          f"{'mem(GB)':>9}{'var(W)':>10}")
    for L in [int(x) for x in args.Ls.split(',')]:
        try:
            tp, tt, te, mem, vw = bench_L(L, args.beta0, args.beta_tar,
                                          args.beta_steps, args.smearing_steps,
                                          args.batch, device, dtype)
            print(f"{L:>5}{L*L:>8}{tp:>10.3f}{tt:>10.3f}{te:>10.3f}{mem:>9.2f}{vw:>10.1f}")
        except RuntimeError as e:
            print(f"{L:>5}  FAILED: {str(e)[:60]}")
            break
        torch.cuda.empty_cache()


if __name__ == '__main__':
    main()
