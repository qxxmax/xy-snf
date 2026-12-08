#!/usr/bin/env python3
"""Cost probe for the SU(3) path: which piece of transport_su3 / heatbath3
dominates at production size, and does a closed-form spectral route beat
torch.linalg.eig?  Writes sun_demo/out/bench_su3.json.  Read-only w.r.t. all
existing modules.
"""
import json
import math
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path[:0] = [ROOT, os.path.join(ROOT, "su2")]

import numpy as np
import torch

from snf_xy.vram_gate import wait_for_vram
from su3 import heatbath3 as hb
from su3 import pcm3
from su3 import transport_su3 as t3

OUT = os.path.join(HERE, "out")
os.makedirs(OUT, exist_ok=True)
TWOPI = 2.0 * math.pi


def timeit(fn, n=3, sync=True):
    fn()
    if sync and torch.cuda.is_available():
        torch.cuda.synchronize()
    t0 = time.time()
    for _ in range(n):
        fn()
    if sync and torch.cuda.is_available():
        torch.cuda.synchronize()
    return (time.time() - t0) / n * 1e3


# --------------------------------------------------------------------- #
# closed-form spectral route: eigen-angles of P in SU(3) with sum = 0
# --------------------------------------------------------------------- #
def su3_angles(P):
    """Minimal-norm eigen-angles theta (..., 3) of P in SU(3), sum theta = 0.

    A = (P + P^H)/2 is Hermitian with eigenvalues cos(theta_j): solve its
    characteristic cubic in closed form (trigonometric branch, three real
    roots), then fix the three signs from Im Tr P = sum_j sin(theta_j) by
    enumerating the 8 patterns, then move to the trace-zero branch.
    """
    A = 0.5 * (P + P.mH)
    tr = torch.diagonal(P, dim1=-2, dim2=-1).sum(-1)
    p2 = torch.diagonal(A, dim1=-2, dim2=-1).sum(-1).real          # = Re tr
    A2 = A @ A
    trA2 = torch.diagonal(A2, dim1=-2, dim2=-1).sum(-1).real
    p1 = 0.5 * (p2 * p2 - trA2)
    p0 = torch.linalg.det(A).real
    # depressed cubic  nu^3 + p nu + q = 0,  mu = nu + p2/3
    sh = p2 / 3.0
    p = p1 - p2 * p2 / 3.0
    q = -(p0 - p1 * sh + 2.0 * sh ** 3)
    mp3 = (-p / 3.0).clamp_min(0.0)
    rr = mp3.sqrt()
    arg = torch.where(rr > 1e-14,
                      (-0.5 * q) / (rr ** 3).clamp_min(1e-300),
                      torch.zeros_like(q)).clamp(-1.0, 1.0)
    ph = torch.arccos(arg) / 3.0
    ks = torch.arange(3, dtype=P.real.dtype, device=P.device)
    c = (2.0 * rr).unsqueeze(-1) * torch.cos(
        ph.unsqueeze(-1) - TWOPI * ks / 3.0) + sh.unsqueeze(-1)
    c = c.clamp(-1.0, 1.0)

    th_abs = torch.arccos(c)                       # (..., 3) in [0, pi]
    sn = torch.sqrt((1.0 - c * c).clamp_min(0.0))
    signs = torch.tensor([[a, b, d] for a in (1.0, -1.0) for b in (1.0, -1.0)
                          for d in (1.0, -1.0)], dtype=P.real.dtype,
                         device=P.device)                          # (8, 3)
    cand = signs * th_abs.unsqueeze(-2)                            # (..., 8, 3)
    err = ((signs * sn.unsqueeze(-2)).sum(-1) - tr.imag.unsqueeze(-1)).abs()
    pick = err.argmin(dim=-1)
    theta = torch.gather(cand, -2,
                         pick.unsqueeze(-1).unsqueeze(-1).expand(
                             *pick.shape, 1, 3)).squeeze(-2)
    return t3._fix_branch(theta)


def _dd1(s, th_a, th_b):
    """(lam_b^s - lam_a^s)/(lam_b - lam_a) on the unit circle, stable."""
    dl = 0.5 * (th_b - th_a)
    num = s * torch.sinc(s * dl / math.pi)
    den = torch.sinc(dl / math.pi)
    ratio = num / den
    phase = torch.exp(1j * ((s - 1.0) * 0.5 * (th_a + th_b)).to(torch.complex128))
    return phase * ratio.to(torch.complex128)


def su3_power(P, theta, s, spread_eps=0.4):
    """P^s := V diag(e^{i s theta}) V^-1, without eigenvectors.

    Newton divided-difference form with the nodes ordered so the outer gap
    is the largest one; a Mercator/exp series branch covers the clustered
    case (sum theta = 0, so clustered means P close to 1).
    """
    N = P.shape[-1]
    eye = torch.eye(N, dtype=P.dtype, device=P.device).expand_as(P)
    th, _ = torch.sort(theta, dim=-1)
    spread = th[..., 2] - th[..., 0]
    l0 = torch.exp(1j * th[..., 0].to(P.dtype))
    l1 = torch.exp(1j * th[..., 1].to(P.dtype))
    f0 = torch.exp(1j * (s * th[..., 0]).to(P.dtype))
    d1 = _dd1(s, th[..., 0], th[..., 1])
    d2 = _dd1(s, th[..., 1], th[..., 2])
    gap = (torch.exp(1j * th[..., 2].to(P.dtype)) - l0)
    d12 = (d2 - d1) / torch.where(spread > 1e-12, gap,
                                  torch.ones_like(gap))
    M1 = P - l0.unsqueeze(-1).unsqueeze(-1) * eye
    M2 = P - l1.unsqueeze(-1).unsqueeze(-1) * eye
    out = (f0.unsqueeze(-1).unsqueeze(-1) * eye
           + d1.unsqueeze(-1).unsqueeze(-1) * M1
           + d12.unsqueeze(-1).unsqueeze(-1) * (M1 @ M2))

    small = spread < spread_eps
    if bool(small.any()):
        E = P - eye
        X = torch.zeros_like(P)
        term = eye.clone()
        for k in range(1, 20):
            term = term @ E
            X = X + ((-1.0) ** (k + 1) / k) * term
        X = 0.5 * (X - X.mH)
        trX = torch.diagonal(X, dim1=-2, dim2=-1).sum(-1) / N
        X = X - trX.unsqueeze(-1).unsqueeze(-1) * eye
        alt = torch.linalg.matrix_exp(s.unsqueeze(-1).unsqueeze(-1).to(P.dtype) * X)
        out = torch.where(small.unsqueeze(-1).unsqueeze(-1), alt, out)
    return out


def main():
    dev = "cuda"
    if not torch.cuda.is_available():
        raise SystemExit("no CUDA in this interpreter")
    if not wait_for_vram(min_free_mib=6000, poll_s=30, timeout_s=1800):
        raise SystemExit("vram gate closed")
    torch.set_default_dtype(torch.float64)
    torch.cuda.reset_peak_memory_stats()
    res = {"torch": torch.__version__, "cuda": torch.version.cuda,
           "gpu": torch.cuda.get_device_name(0),
           "cpu_threads": torch.get_num_threads()}
    gen = torch.Generator(device=dev).manual_seed(7)
    gcpu = torch.Generator().manual_seed(7)

    for (L, B) in ((16, 96), (12, 64)):
        key = f"L{L}_B{B}"
        r = {}
        masks = hb.bool_masks(L, L, dev)
        U = pcm3.random_config(B, L, dev, gen)
        beta = 4.4
        for _ in range(30):
            U, _ = hb.sweep(U, beta, masks, gen, n_or=2)
        r["hb_sweep_1hb_2or_ms"] = timeit(
            lambda: hb.sweep(U.clone(), beta, masks, gen, n_or=2))
        Ud = U.detach()
        sigma = t3.staple_sum(Ud)
        r["staple_ms"] = timeit(lambda: t3.staple_sum(Ud))
        r["svd_ms"] = timeit(lambda: torch.linalg.svd(sigma))
        A, dv, Bh = torch.linalg.svd(sigma)
        delta = torch.angle(torch.linalg.det(A @ Bh))
        r["phase_solve_ms"] = timeit(lambda: t3._phase_solve(dv, -delta))
        r["su_polar_ms"] = timeit(lambda: t3.su_polar(sigma))
        Omega, dvals, _ = t3.su_polar(sigma)
        P = Omega.mH @ Ud
        r["eig_gpu_ms"] = timeit(lambda: t3.sun_log_spectral(P), n=1)
        Pc = P.cpu()
        for nt in (2, 8, 16):
            torch.set_num_threads(nt)
            r[f"eig_cpu{nt}_ms"] = timeit(lambda: t3.sun_log_spectral(Pc),
                                          n=2, sync=False)
        torch.set_num_threads(8)
        r["eig_cpu_roundtrip_ms"] = timeit(
            lambda: t3.sun_log_spectral(P.cpu())[1].to(dev), n=2)
        r["eigvalsh_gpu_ms"] = timeit(
            lambda: torch.linalg.eigvalsh(0.5 * (P + P.mH)))

        # closed-form route + accuracy against the reference
        r["su3_angles_ms"] = timeit(lambda: su3_angles(P))
        th_ref = t3.sun_log_spectral(P.cpu())[1].to(dev)
        th_new = su3_angles(P)
        d_ang = float((torch.sort(th_new, -1).values
                       - torch.sort(th_ref, -1).values).abs().max())
        r["angles_max_abs_err"] = d_ang
        s = torch.full(P.shape[:-2], 0.83, dtype=torch.float64, device=dev)
        r["su3_power_ms"] = timeit(lambda: su3_power(P, th_new, s))
        Xr, thr, V, Vinv = t3.sun_log_spectral(P.cpu())
        ref_pow = ((V * torch.exp(1j * (0.83 * thr).to(torch.complex128)
                                  ).unsqueeze(-2)) @ Vinv).to(dev)
        r["power_max_abs_err"] = float((su3_power(P, th_new, s) - ref_pow).abs().max())
        r["r_stats"] = {"mean": float(th_ref.norm(dim=-1).mean()),
                        "max": float(th_ref.norm(dim=-1).max()),
                        "p99": float(th_ref.norm(dim=-1).flatten()
                                     .quantile(0.99))}
        sp = (torch.sort(th_ref, -1).values[..., 2]
              - torch.sort(th_ref, -1).values[..., 0])
        r["spread_stats"] = {"mean": float(sp.mean()), "min": float(sp.min()),
                             "frac_lt_0.4": float((sp < 0.4).double().mean())}
        r["transport_layer_ms"] = timeit(
            lambda: t3.transport_layer_forward(
                Ud, t3.make_layer_params(3, K=4, hidden=8, seed=1)), n=1)
        res[key] = r
        print(f"[{key}] " + json.dumps(r, indent=1), flush=True)

    res["peak_vram_mib"] = torch.cuda.max_memory_allocated() / 2**20
    with open(os.path.join(OUT, "bench_su3.json"), "w", encoding="utf-8") as f:
        json.dump(res, f, indent=1)
    print("saved bench_su3.json", flush=True)


if __name__ == "__main__":
    main()
