#!/usr/bin/env python3
r"""Chain-aware independent Monte-Carlo references for the 2D XY model.

Motivation
----------
The references shipped with the current manuscript were produced by
``eval_physics.wolff_reference`` (L=16, 32) and by
``fix_l128_reference.local_reference`` (L=64, 128).  Both flatten the
(n_meas, n_chains) measurement array and bootstrap it as if every entry were an
independent draw::

    raw = {k: np.concatenate(v) ...}       # (n_meas*n_chains,)
    bi  = np.random.randint(0, N, N)       # i.i.d. resample

That is only defensible when the within-chain measurement gap is long compared
with tau_int of the observable.  It is not:

  * L=16/32 (Wolff): the gap is 2 cluster flips, i.e. ~0.5 lattice sweeps.
  * L=64/128 (local+OR): the gap is 20 sweeps, which is 4.8 tau for the energy
    but only 2.3 tau (L=64) and 0.84 tau (L=128) for |m|.

This script regenerates the references while keeping the chain structure, so
that the error can be estimated by delete-one-chain jackknife -- valid whatever
the within-chain autocorrelation is, because the chains are independent by
construction.  Both the naive i.i.d. bootstrap and the chain-level estimators
are reported so the size of the old underestimate is explicit.

It also measures the helicity modulus Upsilon, which the current references do
not carry even though the manuscript's primary BKT result rests on it.

Outputs (under --out_dir, default on E: because D: is nearly full)
    ref_<kernel>_L<L>_b<beta>.npz    raw per-(measurement, chain) link sums
    ref_<kernel>_L<L>_b<beta>.json   observables with all three error estimates

Usage
    python ref_chain_aware.py --kernel wolff   --L 32  --beta 1.12 \
        --chains 512 --n_meas 400 --gap 50
    python ref_chain_aware.py --kernel localor --L 128 --beta 1.12 \
        --chains 512 --n_meas 128 --gap 120
"""

import argparse
import json
import math
import os
import platform
import subprocess
import sys
import time

import numpy as np
import torch

from snf_xy.mc_local import local_sweep
from snf_xy.montecarlo import checkerboard_masks
from snf_xy.physics import wrap_angle
from snf_xy.wolff import wolff_sweep

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_OUT = r"E:\xy_snf_refs_20260812"


# --------------------------------------------------------------------------- #
# resource gate
# --------------------------------------------------------------------------- #
def free_vram_mib():
    try:
        o = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
            stderr=subprocess.DEVNULL)
        return int(o.decode().strip().splitlines()[0])
    except Exception:
        return None


def wait_vram(min_free_mib, poll=60, max_wait=None):
    """Block until the GPU has min_free_mib free.  Never touches other jobs."""
    t0 = time.time()
    while True:
        f = free_vram_mib()
        if f is None or f >= min_free_mib:
            return f
        if max_wait is not None and time.time() - t0 > max_wait:
            raise SystemExit(f"VRAM gate timed out (free={f} < {min_free_mib} MiB)")
        print(f"  [vram-gate] free={f} MiB < {min_free_mib}, waiting {poll}s ...",
              flush=True)
        time.sleep(poll)


# --------------------------------------------------------------------------- #
# per-configuration raw quantities
# --------------------------------------------------------------------------- #
@torch.no_grad()
def raw_quantities(theta):
    """Return the per-configuration link sums every observable is built from.

    Keeping the raw sums (rather than the assembled observables) means any
    resampling scheme can be applied afterwards without regenerating configs.
    """
    dx = theta - torch.roll(theta, -1, dims=2)          # x-direction links
    dy = theta - torch.roll(theta, -1, dims=1)          # y-direction links
    cx, sx = torch.cos(dx), torch.sin(dx)
    cy, sy = torch.cos(dy), torch.sin(dy)

    # vortex charge from plaquette winding (same convention as physics.py)
    wdx = wrap_angle(torch.roll(theta, -1, dims=2) - theta)
    wdy = wrap_angle(torch.roll(theta, -1, dims=1) - theta)
    wdx_y = wrap_angle(torch.roll(theta, (-1, -1), dims=(1, 2))
                       - torch.roll(theta, -1, dims=1))
    wdy_x = wrap_angle(torch.roll(theta, (-1, -1), dims=(1, 2))
                       - torch.roll(theta, -1, dims=2))
    winding = torch.round((wdx + wdy_x - wdx_y - wdy) / (2 * math.pi))

    d = {
        "Ax": cx.sum(dim=(1, 2)),
        "Bx": sx.sum(dim=(1, 2)),
        "Ay": cy.sum(dim=(1, 2)),
        "By": sy.sum(dim=(1, 2)),
        "mx": torch.cos(theta).mean(dim=(1, 2)),
        "my": torch.sin(theta).mean(dim=(1, 2)),
        "nvort": (winding != 0).sum(dim=(1, 2)).to(theta.dtype),
    }
    return {k: v.double().cpu().numpy() for k, v in d.items()}


OBS_NAMES = ("energy", "mag", "chi", "cv", "vortex", "upsilon")


def atoms_from_raw(raw):
    """Per-configuration sufficient statistics.

    Every reported observable is a smooth function of the means of these six
    columns, so all resampling can be done on per-chain partial sums instead of
    on the samples themselves.  With up to a few million samples and thousands
    of chains that is the difference between seconds and hours.
    """
    link = raw["Ax"] + raw["Ay"]                 # total sum_cos; Etot = -link
    M = np.hypot(raw["mx"], raw["my"])
    return np.column_stack([link, M, M * M, link * link, raw["nvort"],
                            raw["Bx"] ** 2 + raw["By"] ** 2])


def obs_from_means(mu, beta, V):
    """Observables from the six atom means.

    Conventions match eval_physics._combine_obs exactly:
        energy = -<link>/V,  chi = beta V var(|m|),  cv = beta^2 var(E)/V,
    with the helicity modulus averaged over the two lattice directions.
    """
    link, M, M2, L2, nv, B2 = mu
    return {
        "energy": -link / V,
        "mag": M,
        "chi": beta * V * (M2 - M * M),
        "cv": beta ** 2 / V * (L2 - link * link),
        "vortex": nv / V,
        "upsilon": 0.5 * (link / V - beta * B2 / V),
    }


def observables(raw, beta, V, sel=None):
    a = atoms_from_raw(raw)
    if sel is not None:
        a = a[sel]
    return {k: float(v) for k, v in obs_from_means(a.mean(axis=0), beta, V).items()}


# --------------------------------------------------------------------------- #
# error analysis
# --------------------------------------------------------------------------- #
def tau_int_gamma(series, S=1.5):
    """Wolff Gamma-method tau_int for a (n_meas, n_chains) array.

    The autocorrelation function is averaged over chains before windowing,
    which is the standard treatment for an ensemble of independent replicas.
    Returned in units of the measurement gap.
    """
    x = np.asarray(series, dtype=np.float64)
    if x.ndim == 1:
        x = x[:, None]
    n, nc = x.shape
    if n < 8:
        return float("nan"), 0
    xc = x - x.mean(axis=0, keepdims=True)
    var = (xc ** 2).mean()
    if var <= 0:
        return 0.5, 0
    wmax = n // 2
    gamma = np.empty(wmax + 1)
    for t in range(wmax + 1):
        gamma[t] = (xc[: n - t] * xc[t:]).mean() if t < n else 0.0
    rho = gamma / var
    tau = 0.5
    W = wmax
    for t in range(1, wmax + 1):
        tau += rho[t]
        if tau <= 0.5:
            continue
        if S * tau / (t + 1e-12) < 1.0 and t > 1:
            # automatic window: g(W) = exp(-W/(S tau)) - tau/sqrt(W n) changes sign
            if math.exp(-t / (S * tau)) - tau / math.sqrt(t * n * nc) < 0:
                W = t
                break
    tau = 0.5 + rho[1: W + 1].sum()
    return float(max(tau, 0.5)), int(W)


def _grad(mu, beta, V, eps=1e-6):
    """Jacobian d(observable)/d(atom mean), by central differences."""
    g = np.zeros((len(OBS_NAMES), len(mu)))
    for j in range(len(mu)):
        h = eps * max(abs(mu[j]), 1.0)
        up, dn = mu.copy(), mu.copy()
        up[j] += h
        dn[j] -= h
        o_up = obs_from_means(up, beta, V)
        o_dn = obs_from_means(dn, beta, V)
        for i, k in enumerate(OBS_NAMES):
            g[i, j] = (o_up[k] - o_dn[k]) / (2 * h)
    return g


def error_estimates(raw, beta, V, n_meas, n_chains, n_boot=400, rng=None,
                    verify_iid_boot=False):
    """Central values with three error estimates that differ only in what they
    assume about the correlation structure.

    err_iid: treats all n_meas*n_chains measurements as independent.  This is
        the protocol used for the currently published references and is
        reported only so the size of its underestimate is visible.  It is
        evaluated by the delta method, which agrees with a literal i.i.d.
        bootstrap to within resampling noise (checked by verify_iid_boot) and
        costs O(N) instead of O(n_boot*N).
    err_chain_jackknife: delete-one-chain.  Valid whatever the within-chain
        autocorrelation is, because the chains are independent by construction.
    err_chain_bootstrap: resample whole chains with replacement; a cross-check
        on the jackknife that does not assume near-Gaussianity.

    Raw arrays are shaped (n_meas*n_chains,) with the chain index fastest.
    """
    rng = rng or np.random.default_rng(0)
    a = atoms_from_raw(raw)                      # (N, 6)
    N = a.shape[0]
    mu = a.mean(axis=0)
    central = {k: float(v) for k, v in obs_from_means(mu, beta, V).items()}

    # (1) i.i.d. assumption, via the delta method
    cov_mu = np.cov(a, rowvar=False) / N
    G = _grad(mu, beta, V)
    var_iid = np.einsum("ij,jk,ik->i", G, cov_mu, G)
    err_iid = {k: float(math.sqrt(max(v, 0.0)))
               for k, v in zip(OBS_NAMES, var_iid)}

    # per-chain partial sums: everything below is O(n_chains), not O(N)
    S = a.reshape(n_meas, n_chains, a.shape[1]).sum(axis=0)   # (n_chains, 6)
    tot = S.sum(axis=0)

    # (2) delete-one-chain jackknife
    mu_jk = (tot - S) / (N - n_meas)                          # (n_chains, 6)
    o_jk = np.array([[obs_from_means(m, beta, V)[k] for k in OBS_NAMES]
                     for m in mu_jk])
    err_jk = {k: float(math.sqrt((n_chains - 1) / n_chains
                                 * np.sum((o_jk[:, i] - o_jk[:, i].mean()) ** 2)))
              for i, k in enumerate(OBS_NAMES)}

    # (3) chain-level bootstrap
    o_bc = np.empty((n_boot, len(OBS_NAMES)))
    for b in range(n_boot):
        pick = rng.integers(0, n_chains, n_chains)
        m = S[pick].sum(axis=0) / N
        o_bc[b] = [obs_from_means(m, beta, V)[k] for k in OBS_NAMES]
    err_bc = {k: float(o_bc[:, i].std(ddof=1)) for i, k in enumerate(OBS_NAMES)}

    # optional literal i.i.d. bootstrap, to confirm the delta method
    err_iid_boot = None
    if verify_iid_boot:
        o_bi = np.empty((n_boot, len(OBS_NAMES)))
        for b in range(n_boot):
            m = a[rng.integers(0, N, N)].mean(axis=0)
            o_bi[b] = [obs_from_means(m, beta, V)[k] for k in OBS_NAMES]
        err_iid_boot = {k: float(o_bi[:, i].std(ddof=1))
                        for i, k in enumerate(OBS_NAMES)}

    # (4) tau_int of the within-chain series, in units of the measurement gap
    M = np.hypot(raw["mx"], raw["my"]).reshape(n_meas, n_chains)
    E = (-(raw["Ax"] + raw["Ay"]) / V).reshape(n_meas, n_chains)
    tau = {}
    for name, ser in (("energy", E), ("mag", M)):
        t, W = tau_int_gamma(ser)
        tau[name] = {"tau_int_in_gaps": t, "window": W}

    return {
        "central": central,
        "err_iid_delta": err_iid,
        "err_iid_bootstrap": err_iid_boot,
        "err_chain_jackknife": err_jk,
        "err_chain_bootstrap": err_bc,
        "tau_int": tau,
        "n_effective_chains": int(n_chains),
    }


# --------------------------------------------------------------------------- #
# generation
# --------------------------------------------------------------------------- #
@torch.no_grad()
def thermalize(kernel, chains, L, beta, J, device, dtype, n_therm, n_or=2,
               beta_start=0.4, anneal_frac=0.5):
    """Annealed thermalization from a random start, with the beta ramp held on
    the host.

    snf_xy's own thermalizers build the ramp as a CUDA tensor and call
    ``float(b)`` once per sweep, which forces a device synchronization every
    iteration.  On a GPU shared with another job that sync waits for the other
    job's queue to drain and ends up dominating the wall time, so the ramp is
    built from Python floats here.  The Metropolis step size is also refreshed
    along the ramp rather than being frozen at the target coupling, which keeps
    the acceptance sensible while beta is still low.
    """
    theta = torch.rand(chains, L, L, device=device, dtype=dtype) * 2 * math.pi
    n_ramp = max(1, int(anneal_frac * n_therm))
    ramp = [beta_start + (beta - beta_start) * i / max(n_ramp - 1, 1)
            for i in range(n_ramp)]
    schedule = ramp + [beta] * (n_therm - n_ramp)
    if kernel == "wolff":
        for b in schedule:
            theta = wolff_sweep(theta, b, J)
    else:
        masks = checkerboard_masks(L, L, device, dtype)
        for b in schedule:
            theta = local_sweep(theta, b, J, min(math.pi, 2.0 / max(b, 0.2)),
                                masks, n_or=n_or)
    return wrap_angle(theta)


@torch.no_grad()
def generate(kernel, L, beta, chains, n_meas, gap, n_therm, device, dtype,
             J=1.0, n_or=2, log_every=10):
    V = L * L
    t0 = time.time()
    theta = thermalize(kernel, chains, L, beta, J, device, dtype, n_therm,
                       n_or=n_or)
    if kernel == "wolff":
        masks = delta = None
    else:
        masks = checkerboard_masks(L, L, device, dtype)
        delta = min(math.pi, 2.0 / max(beta, 0.2))
    t_therm = time.time() - t0
    print(f"  thermalized {chains} chains in {t_therm:.0f}s "
          f"({n_therm} {'flips' if kernel == 'wolff' else 'sweeps'})", flush=True)

    acc = {k: [] for k in ("Ax", "Bx", "Ay", "By", "mx", "my", "nvort")}
    t0 = time.time()
    for i in range(n_meas):
        for _ in range(gap):
            if kernel == "wolff":
                theta = wolff_sweep(theta, beta, J)
            else:
                theta = local_sweep(theta, beta, J, delta, masks, n_or=n_or)
        q = raw_quantities(theta)
        for k in acc:
            acc[k].append(q[k])
        if (i + 1) % log_every == 0 or i == n_meas - 1:
            el = time.time() - t0
            print(f"    meas {i + 1}/{n_meas}  {el:.0f}s elapsed, "
                  f"{el / (i + 1) * (n_meas - i - 1):.0f}s left", flush=True)
    t_meas = time.time() - t0
    raw = {k: np.concatenate(v) for k, v in acc.items()}
    return raw, t_therm, t_meas


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kernel", choices=["wolff", "localor"], required=True)
    ap.add_argument("--L", type=int, required=True)
    ap.add_argument("--beta", type=float, required=True)
    ap.add_argument("--chains", type=int, default=512)
    ap.add_argument("--n_meas", type=int, default=200)
    ap.add_argument("--gap", type=int, default=None,
                    help="updates between measurements; default 50 flips "
                         "(wolff) or max(40, L) sweeps (localor)")
    ap.add_argument("--n_therm", type=int, default=None)
    ap.add_argument("--n_or", type=int, default=2)
    ap.add_argument("--n_boot", type=int, default=400)
    ap.add_argument("--seed", type=int, default=20260812)
    ap.add_argument("--device", type=str, default="cuda")
    ap.add_argument("--out_dir", type=str, default=DEFAULT_OUT)
    ap.add_argument("--min_free_mib", type=int, default=3000)
    ap.add_argument("--tag", type=str, default="")
    ap.add_argument("--verify_iid_boot", action="store_true",
                    help="also run a literal i.i.d. bootstrap to confirm the "
                         "delta-method error (slow for large N)")
    args = ap.parse_args()

    if args.gap is None:
        args.gap = 50 if args.kernel == "wolff" else max(40, args.L)
    if args.n_therm is None:
        args.n_therm = (max(500, 6 * args.L) if args.kernel == "wolff"
                        else max(4000, 40 * args.L))

    os.makedirs(args.out_dir, exist_ok=True)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    dtype = torch.float32
    torch.set_default_dtype(dtype)
    device = args.device if torch.cuda.is_available() else "cpu"
    if device.startswith("cuda"):
        f = wait_vram(args.min_free_mib)
        print(f"  [vram-gate] free={f} MiB, proceeding", flush=True)

    stem = (f"ref_{args.kernel}_L{args.L}_b{args.beta:.2f}"
            + (f"_{args.tag}" if args.tag else ""))
    print(f"\n=== {stem} ===")
    print(f"  chains={args.chains} n_meas={args.n_meas} gap={args.gap} "
          f"n_therm={args.n_therm} device={device}", flush=True)

    raw, t_therm, t_meas = generate(
        args.kernel, args.L, args.beta, args.chains, args.n_meas, args.gap,
        args.n_therm, device, dtype, n_or=args.n_or)

    V = args.L * args.L
    res = error_estimates(raw, args.beta, V, args.n_meas, args.chains,
                          n_boot=args.n_boot,
                          rng=np.random.default_rng(args.seed),
                          verify_iid_boot=args.verify_iid_boot)

    npz = os.path.join(args.out_dir, stem + ".npz")
    np.savez_compressed(npz, n_meas=args.n_meas, n_chains=args.chains, **raw)

    meta = {
        "stem": stem, "kernel": args.kernel, "L": args.L, "beta": args.beta,
        "chains": args.chains, "n_meas": args.n_meas, "gap": args.gap,
        "n_therm": args.n_therm, "n_or": args.n_or, "seed": args.seed,
        "N_samples": args.n_meas * args.chains,
        "device": device, "torch": torch.__version__,
        "gpu": (torch.cuda.get_device_name(0) if device.startswith("cuda") else None),
        "host": platform.node(), "python": sys.version.split()[0],
        "t_thermalize_s": t_therm, "t_measure_s": t_meas,
        "raw_npz": npz,
        "note": ("chain structure retained; chain-level jackknife is the primary "
                 "error estimate, the i.i.d. bootstrap is reported only to "
                 "quantify the old protocol's underestimate"),
        **res,
    }
    jsn = os.path.join(args.out_dir, stem + ".json")
    with open(jsn, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    print(f"\n  {'observable':<10} {'central':>13} {'iid (old)':>12} "
          f"{'chain jack':>12} {'chain boot':>12} {'jack/iid':>9}")
    for k in OBS_NAMES:
        a = res["err_iid_delta"][k]
        b = res["err_chain_jackknife"][k]
        c = res["err_chain_bootstrap"][k]
        print(f"  {k:<10} {res['central'][k]:>13.6f} {a:>12.2e} {b:>12.2e} "
              f"{c:>12.2e} {(b / a if a else float('nan')):>9.2f}")
    if res["err_iid_bootstrap"]:
        print("  literal i.i.d. bootstrap (delta-method check): "
              + "  ".join(f"{k}={res['err_iid_bootstrap'][k]:.2e}"
                          for k in OBS_NAMES))
    print(f"\n  tau_int (units of the {args.gap}-update gap): "
          + "  ".join(f"{k}={v['tau_int_in_gaps']:.2f}"
                      for k, v in res["tau_int"].items()))
    print(f"  saved -> {jsn}\n         -> {npz}")


if __name__ == "__main__":
    main()
