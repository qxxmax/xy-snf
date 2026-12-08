"""Chain-aware production scan for the 2D SU(2) PCM = O(4) sigma model.

For each (L, beta) point this driver runs BOTH the batched GPU Wolff
single-cluster sampler and the local Metropolis sampler (independent chains =
batch elements, chain identity preserved), measures

    E (per-link energy), chi = V^-1 <M^2>, G(p_min), xi_2nd,
    tau_int (Wolff 2004 Gamma method, reusing ref_chain_aware.tau_int_gamma)

and writes JSON + NPZ in the same style as ../ref_chain_aware.py (chain-level
delete-one jackknife is the primary error; chain bootstrap as cross-check).

Literature anchors (embedded below): Edwards-Ferreira-Goodman-Sokal,
Nucl. Phys. B380 (1992) 621 [hep-lat/9112002], Tables 5-6; identical chi and
second-moment xi definitions, beta_EFGS = beta_ours, E_EFGS = 2*E_ours.
Pulls in sigma are computed per point.

Autocorrelation / work normalization:
  * Wolff: tau_int(chi) is measured in single-cluster updates and converted
    to sweep-equivalents via tau_upd * <|C|>/V (standard cluster-work unit).
  * local: one measurement per compound sweep; tau in sweeps times (1+n_or).

Thermalization of the local chains uses 500 Wolff pre-updates (same invariant
distribution, vastly shorter tau_exp) followed by local-only sweeps, so the
local runs start in equilibrium without needing O(xi^2) discard.

Resource safety: VRAM gate (>= --min_free_mib free before any CUDA work),
torch.cuda.set_per_process_memory_fraction caps this process at
--max_vram_mib, and the batch is sized to fit the budget (auto_batch).
"""

import argparse
import json
import math
import os
import platform
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path[:0] = [HERE, ROOT]

import numpy as np
import torch

import pcm
import wolff_su2 as ws
from ref_chain_aware import tau_int_gamma
from snf_xy.vram_gate import wait_for_vram

# (L, beta) -> {"chi": (val, err), "xi": (val, err), "E2": (val, err)}
# EFGS hep-lat/9112002 Tables 5-6 (E2 is their per-site energy = 2 * E_link).
EFGS = {
    (32, 1.62): {"chi": (21.0, 0.1), "xi": (3.09, 0.02), "E2": (0.93417, 0.00054)},
    (32, 1.80): {"chi": (41.3, 0.05), "xi": (4.67, 0.01), "E2": (1.04456, 0.00007)},
    (64, 2.00): {"chi": (99.4, 0.2), "xi": (7.83, 0.01), "E2": (1.15378, 0.00004)},
    (64, 2.10): {"chi": (160.5, 0.3), "xi": (10.40, 0.01), "E2": (1.20184, 0.00002)},
    (128, 2.20): {"chi": (267.9, 0.9), "xi": (14.02, 0.03), "E2": (1.24509, 0.00001)},
}

N_MEAS_WOLFF = {32: 3000, 64: 2500, 128: 2000}
N_MEAS_LOCAL = {32: 5000, 64: 7000, 128: 10000}
# Big batches + few sequential steps: on a WDDM GPU shared with other jobs the
# cost driver is kernel-launch count, which is independent of B at these sizes.
B_CHAINS = {32: 192, 64: 96, 128: 64}


def auto_batch(L, requested, max_vram_mib):
    """Size the batch so peak VRAM stays within budget (~32 float64 lattice
    fields per chain live at once: state + checkpoint + eps + 4x bond probs +
    4x uniforms + proposals/neighbor sums + boolean masks)."""
    per_chain_mib = 32.0 * L * L * 8 / 2**20
    budget = max(max_vram_mib - 900.0, 256.0)  # CUDA context + allocator slack
    return max(1, min(requested, int(budget / per_chain_mib)))


def jackknife_chains(per_chain_sums, n_meas, func):
    """per_chain_sums: (B, k) sums over the chain's measurements.
    func(means_vector) -> scalar observable.  Returns (central, err_jk)."""
    B = per_chain_sums.shape[0]
    tot = per_chain_sums.sum(axis=0)
    central = func(tot / (B * n_meas))
    loo = np.array([func((tot - per_chain_sums[i]) / ((B - 1) * n_meas))
                    for i in range(B)])
    err = math.sqrt((B - 1) / B * ((loo - loo.mean()) ** 2).sum())
    return central, err


def bootstrap_chains(per_chain_sums, n_meas, func, n_boot=200, rng=None):
    rng = rng or np.random.default_rng(0)
    B = per_chain_sums.shape[0]
    vals = np.empty(n_boot)
    for b in range(n_boot):
        pick = rng.integers(0, B, B)
        vals[b] = func(per_chain_sums[pick].sum(axis=0) / (B * n_meas))
    return float(vals.std(ddof=1))


@torch.no_grad()
def run_point(L, beta, algo, args, device):
    V = L * L
    torch.manual_seed(args.seed + L * 7 + int(round(beta * 100)) * 13
                      + (0 if algo == "wolff" else 1))
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    B = auto_batch(L, args.chains or B_CHAINS.get(L, 96), args.max_vram_mib)
    n_meas = (N_MEAS_WOLFF if algo == "wolff" else N_MEAS_LOCAL).get(
        L, 2500 if algo == "wolff" else 7000)
    if args.quick:
        n_meas = max(500, n_meas // 20)
    t0 = time.time()

    Kb = int(1.2 * L) + 8   # blind BFS iterations per update
    n_redo = 0

    u = pcm.random_config(B, L, device)

    def block_verdict(flags, alives):
        """One host sync per block: (truncated?, max realized growth depth)."""
        stat = torch.stack([torch.stack(flags).any().to(torch.int32),
                            torch.stack(alives).max()]).cpu()
        return bool(stat[0]), int(stat[1])

    def adapt_K(amax):
        return min(max(12, int(1.35 * amax) + 6), V)

    def wolff_blind_run(u, n):
        """n exact single-cluster updates, syncing once per 32-update block;
        blocks containing a truncated growth are redone from a checkpoint
        with doubled blind_iters, otherwise blind_iters adapts to the
        realized growth depth (see wolff_su2.wolff_update)."""
        nonlocal Kb, n_redo
        done = 0
        while done < n:
            blk = min(32, n - done)
            u0 = u.clone()
            flags, alives = [], []
            for _ in range(blk):
                u, _, left, alive = ws.wolff_update(u, beta, blind_iters=Kb)
                flags.append(left)
                alives.append(alive)
            bad, amax = block_verdict(flags, alives)
            if bad:
                u, Kb, n_redo = u0, min(2 * Kb, V), n_redo + 1
                continue
            Kb = adapt_K(amax)
            done += blk
        return u

    masks = ws.checkerboard_masks(L, L, device)
    delta = 0.6

    def tune_delta(u, n):
        nonlocal delta
        for k in range(n):
            u, acc = ws.metropolis_sweep(u, beta, delta, masks)
            if k % 10 == 9:                              # sparse sync for tuning
                a = float(acc)
                if a > 0.5:
                    delta = min(delta * 1.15, 2.0)
                elif a < 0.35:
                    delta = max(delta / 1.15, 0.05)
        return u

    # Mixed thermalization for BOTH algorithms: local sweeps relax the energy
    # and short-distance modes fast (tau_E ~ few sweeps), Wolff updates relax
    # the large-scale modes (tau_chi ~ tens of cluster updates).  Wolff-only
    # thermalization is NOT enough at xi << L, where the mean cluster is a
    # tiny fraction of the lattice.
    n_therm_wolff = max(600, 7 * L) if not args.quick else 200
    u = tune_delta(u, 60 if not args.quick else 20)
    for _ in range(400 if not args.quick else 50):
        u, _ = ws.local_sweep(u, beta, delta, masks, 0)
    u = wolff_blind_run(u, n_therm_wolff if algo == "wolff"
                        else (250 if not args.quick else 60))
    if algo == "local":
        u = tune_delta(u, 60 if not args.quick else 10)
        for _ in range(300 if not args.quick else 50):
            u, _ = ws.local_sweep(u, beta, delta, masks, args.n_or)
    pcm.normalize_(u)
    t_therm = time.time() - t0

    E = torch.empty(n_meas, B, dtype=torch.float64, device=device)
    X = torch.empty_like(E)
    G = torch.empty_like(E)
    CS = torch.empty(n_meas, B, dtype=torch.float64, device=device)  # cluster or acc
    wall = torch.zeros(B, L, dtype=torch.float64, device=device)
    t0 = time.time()
    step = max(1, n_meas // 10)

    def progress(i):
        el = time.time() - t0
        print(f"    [{algo} L={L} b={beta}] meas {i}/{n_meas} "
              f"({el:.0f}s, {el / i * (n_meas - i):.0f}s left)", flush=True)

    if algo == "wolff":
        i, next_print = 0, step
        while i < n_meas:
            blk = min(32, n_meas - i)
            u0 = u.clone()
            wall_blk = torch.zeros_like(wall)
            flags, alives = [], []
            for j in range(blk):
                u, sizes, left, alive = ws.wolff_update(u, beta, blind_iters=Kb)
                flags.append(left)
                alives.append(alive)
                CS[i + j] = sizes.to(torch.float64)
                if (i + j + 1) % 64 == 0:
                    pcm.normalize_(u)
                E[i + j] = pcm.energy_density(u)
                X[i + j] = pcm.chi_samples(u)
                G[i + j] = pcm.gmin_samples(u)
                wall_blk += pcm.wall_correlator(u)
            bad, amax = block_verdict(flags, alives)   # one sync per block
            if bad:
                u, Kb, n_redo = u0, min(2 * Kb, V), n_redo + 1
                continue
            Kb = adapt_K(amax)
            wall += wall_blk
            i += blk
            if i >= next_print:
                progress(i)
                next_print += step
    else:
        for i in range(n_meas):
            u, acc = ws.local_sweep(u, beta, delta, masks, args.n_or)
            CS[i] = acc
            if (i + 1) % 64 == 0:
                pcm.normalize_(u)
            E[i] = pcm.energy_density(u)
            X[i] = pcm.chi_samples(u)
            G[i] = pcm.gmin_samples(u)
            wall += pcm.wall_correlator(u)
            if (i + 1) % step == 0:
                progress(i + 1)
    t_meas = time.time() - t0
    wall = (wall / n_meas).cpu().numpy()
    E, X, G, CS = (a.cpu().numpy() for a in (E, X, G, CS))

    # chain-aware estimates: per-chain sums of the atoms (E, chi_s, gmin_s)
    atoms = np.stack([E.sum(axis=0), X.sum(axis=0), G.sum(axis=0)], axis=1)  # (B,3)
    cE, eE = jackknife_chains(atoms, n_meas, lambda m: m[0])
    cX, eX = jackknife_chains(atoms, n_meas, lambda m: m[1])
    cG, eG = jackknife_chains(atoms, n_meas, lambda m: m[2])
    fxi = lambda m: pcm.xi_2nd(m[1], m[2], L)
    cXi, eXi = jackknife_chains(atoms, n_meas, fxi)
    eXi_boot = bootstrap_chains(atoms, n_meas, fxi,
                                rng=np.random.default_rng(args.seed))

    tau = {}
    for name, ser in (("chi", X), ("E", E)):
        t, W = tau_int_gamma(ser)
        dt = t * math.sqrt(2.0 * (2 * W + 1) / (ser.shape[0] * ser.shape[1]))
        tau[name] = {"tau_int_in_meas": t, "window": W, "dtau": dt}
    if algo == "wolff":
        cluster_frac = float(CS.mean() / V)
        work_per_meas = cluster_frac          # sweep-equivalents per update
        extra = {"mean_cluster_frac": cluster_frac,
                 "mean_cluster_size": float(CS.mean()),
                 "blind_iters_final": Kb, "n_block_redo": n_redo}
    else:
        work_per_meas = 1.0 + args.n_or       # sweeps per compound sweep
        extra = {"acceptance": float(CS.mean()), "delta": delta}
    for name in tau:
        tau[name]["tau_int_in_sweep_equiv"] = tau[name]["tau_int_in_meas"] * work_per_meas
        tau[name]["dtau_in_sweep_equiv"] = tau[name]["dtau"] * work_per_meas

    res = {
        "L": L, "beta": beta, "algo": algo, "chains": B, "n_meas": n_meas,
        "central": {"E": cE, "E_EFGS_convention": 2 * cE, "chi": cX,
                    "gmin": cG, "xi_2nd": cXi},
        "err_chain_jackknife": {"E": eE, "E_EFGS_convention": 2 * eE,
                                "chi": eX, "gmin": eG, "xi_2nd": eXi},
        "err_chain_bootstrap": {"xi_2nd": eXi_boot},
        "tau_int": tau, "work_per_meas_in_sweeps": work_per_meas, **extra,
        "t_therm_s": t_therm, "t_meas_s": t_meas,
        "n_therm": n_therm_wolff if algo == "wolff" else "300wolff+120tune+300local",
        "resources": {"gpu": pcm.gpu_mem_report(),
                      "peak_host_ram_mib": pcm.peak_host_ram_mib()},
    }
    ref = EFGS.get((L, round(beta, 2)))
    if ref:
        pulls = {}
        for key, mine, emine in (("chi", cX, eX), ("xi", cXi, eXi),
                                 ("E2", 2 * cE, 2 * eE)):
            rv, re = ref[key]
            pulls[key] = {"mine": mine, "err_mine": emine, "ref": rv,
                          "err_ref": re,
                          "pull_sigma": (mine - rv) / math.sqrt(emine**2 + re**2)}
        res["efgs_comparison"] = pulls

    stem = f"su2_{algo}_L{L}_b{beta:.2f}"
    np.savez_compressed(os.path.join(args.out_dir, stem + ".npz"),
                        E=E, chi=X, gmin=G, aux=CS, wall_corr=wall,
                        n_meas=n_meas, n_chains=B)
    with open(os.path.join(args.out_dir, stem + ".json"), "w",
              encoding="utf-8") as f:
        json.dump(res, f, indent=2)
    print(f"  == {stem}: E={cE:.6f}({eE:.6f}) chi={cX:.3f}({eX:.3f}) "
          f"xi={cXi:.3f}({eXi:.3f}) tau_chi[meas]={tau['chi']['tau_int_in_meas']:.2f} "
          f"tau_chi[sweep-eq]={tau['chi']['tau_int_in_sweep_equiv']:.3f} "
          f"({t_therm + t_meas:.0f}s)", flush=True)
    return res


def fit_z(points):
    """Weighted least squares of ln tau = a + z ln xi -> (z, dz)."""
    x = np.log([p["xi"] for p in points])
    y = np.log([p["tau"] for p in points])
    w = 1.0 / np.array([max(p["dtau"] / p["tau"], 1e-3) for p in points]) ** 2
    W = w.sum()
    xb, yb = (w * x).sum() / W, (w * y).sum() / W
    Sxx = (w * (x - xb) ** 2).sum()
    z = (w * (x - xb) * (y - yb)).sum() / Sxx
    resid = y - (yb + z * (x - xb))
    dof = max(len(x) - 2, 1)
    dz = math.sqrt(max((w * resid**2).sum() / dof, 1.0) / Sxx)
    return z, dz


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--points", type=str,
                    default="32:1.62,32:1.80,64:2.00,64:2.10,128:2.20")
    ap.add_argument("--algos", type=str, default="wolff,local")
    ap.add_argument("--chains", type=int, default=0,
                    help="0 = per-L default (B_CHAINS)")
    ap.add_argument("--n_or", type=int, default=0,
                    help="over-relaxation sweeps per Metropolis sweep (local)")
    ap.add_argument("--seed", type=int, default=20260813)
    ap.add_argument("--device", type=str, default="cuda")
    ap.add_argument("--out_dir", type=str, default=os.path.join(HERE, "out2"))
    ap.add_argument("--max_vram_mib", type=int, default=4096)
    ap.add_argument("--min_free_mib", type=int, default=6144)
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()

    torch.set_num_threads(2)   # keep host CPU pressure low on the shared box
    os.makedirs(args.out_dir, exist_ok=True)
    device = args.device if torch.cuda.is_available() else "cpu"
    if device.startswith("cuda"):
        if not wait_for_vram(min_free_mib=args.min_free_mib, poll_s=30,
                             timeout_s=7200):
            raise SystemExit("VRAM gate never opened; refusing to start")
        total_mib = torch.cuda.get_device_properties(0).total_memory / 2**20
        torch.cuda.set_per_process_memory_fraction(
            min(1.0, args.max_vram_mib / total_mib))
    print(f"device={device} torch={torch.__version__} "
          f"host={platform.node()}", flush=True)

    points = []
    for tok in args.points.split(","):
        Ls, bs = tok.strip().split(":")
        points.append((int(Ls), float(bs)))
    algos = [a.strip() for a in args.algos.split(",")]

    all_res, zfit_data = [], {a: [] for a in algos}
    for (L, beta) in points:
        for algo in algos:
            if device.startswith("cuda"):
                wait_for_vram(min_free_mib=args.min_free_mib, poll_s=30,
                              timeout_s=7200)
            res = run_point(L, beta, algo, args, device)
            all_res.append(res)
            zfit_data[algo].append({
                "xi": res["central"]["xi_2nd"],
                "tau": res["tau_int"]["chi"]["tau_int_in_sweep_equiv"],
                "dtau": res["tau_int"]["chi"]["dtau_in_sweep_equiv"],
                "L": L, "beta": beta})

    summary = {"points": points, "algos": algos, "z_fit": {},
               "resources_final": {"gpu": pcm.gpu_mem_report(),
                                   "peak_host_ram_mib": pcm.peak_host_ram_mib()}}
    for a in algos:
        if len(zfit_data[a]) >= 3:
            z, dz = fit_z(zfit_data[a])
            summary["z_fit"][a] = {"z": z, "dz": dz, "data": zfit_data[a]}
            print(f"z_int(chi) [{a}] = {z:.3f} +- {dz:.3f} "
                  f"(tau in sweep-equivalents vs xi_2nd)", flush=True)
    summary["runs"] = all_res
    with open(os.path.join(args.out_dir, "scan_summary.json"), "w",
              encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print("scan complete", flush=True)


if __name__ == "__main__":
    main()
