import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch


ROOT = Path(r"D:\thermohmcsnf2d\xy_snf")
sys.path.insert(0, str(ROOT))

from snf_xy.mc_local import local_sweep, local_thermalize
from snf_xy.montecarlo import checkerboard_masks
from snf_xy.physics import energy_density, magnetization, vortex_density


def tau_int(series):
    x = np.asarray(series, dtype=np.float64)
    x = x - x.mean(axis=0, keepdims=True)
    var = np.mean(x * x, axis=0)
    good = var > 0
    out = np.full(x.shape[1], np.nan)
    for c in np.where(good)[0]:
        ac = []
        for lag in range(1, min(128, len(x) // 2)):
            rho = np.mean(x[:-lag, c] * x[lag:, c]) / var[c]
            if rho <= 0:
                break
            ac.append(rho)
        out[c] = 0.5 + np.sum(ac)
    return float(np.nanmedian(out)), float(np.nanquantile(out, 0.84))


def track(pool, beta, masks, n_track, n_or):
    delta = min(math.pi, 2.0 / max(beta, 0.2))
    rows = {"energy": [], "mag": [], "vortex": []}
    x = pool
    for _ in range(n_track):
        x = local_sweep(x, beta, 1.0, delta, masks, n_or=n_or)
        rows["energy"].append(energy_density(x).cpu().numpy())
        rows["mag"].append(magnetization(x).cpu().numpy())
        rows["vortex"].append(vortex_density(x).cpu().numpy())
    return {k: np.asarray(v) for k, v in rows.items()}


def summarize(series):
    q = len(series) // 4
    chain_means = series.mean(axis=0)
    first = series[:q].mean(axis=0)
    last = series[-q:].mean(axis=0)
    tau50, tau84 = tau_int(series)
    return {
        "mean": float(chain_means.mean()),
        "chain_mean_se": float(chain_means.std(ddof=1) / math.sqrt(len(chain_means))),
        "first_quarter": float(first.mean()),
        "last_quarter": float(last.mean()),
        "drift": float(last.mean() - first.mean()),
        "drift_se": float(np.std(last - first, ddof=1) / math.sqrt(len(chain_means))),
        "tau_int_median": tau50,
        "tau_int_q84": tau84,
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--device", default="cuda")
    p.add_argument("--betas", default="0.60,1.02,1.30")
    p.add_argument("--Ls", default="16,64,128")
    p.add_argument("--chains", type=int, default=64)
    p.add_argument("--track", type=int, default=512)
    p.add_argument("--n-or", type=int, default=2)
    p.add_argument("--long-mult", type=int, default=4)
    p.add_argument("--memory-cap-gib", type=float, default=20.0)
    p.add_argument("--output", type=Path, default=ROOT / "analysis_submission_closure_20260809" / "initial_ensemble_audit.json")
    a = p.parse_args()
    if a.device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    device = a.device
    dtype = torch.float32
    torch.manual_seed(20260809)
    betas = [float(x) for x in a.betas.split(",")]
    Ls = [int(x) for x in a.Ls.split(",")]
    result = {"device": device, "betas": betas, "Ls": Ls, "chains": a.chains, "track_sweeps": a.track, "rows": []}
    for beta in betas:
        for L in Ls:
            masks = checkerboard_masks(L, L, device, dtype)
            nprod = max(800, 30 * L)
            nlong = a.long_mult * nprod
            t0 = time.perf_counter()
            prod = local_thermalize(a.chains, L, beta, 1.0, device, dtype, n_therm=nprod, n_or=a.n_or)
            if device.startswith("cuda"):
                torch.cuda.synchronize()
            prod_therm_s = time.perf_counter() - t0
            prod_series = track(prod, beta, masks, a.track, a.n_or)
            t0 = time.perf_counter()
            long = local_thermalize(a.chains, L, beta, 1.0, device, dtype, n_therm=nlong, n_or=a.n_or)
            if device.startswith("cuda"):
                torch.cuda.synchronize()
            long_therm_s = time.perf_counter() - t0
            long_series = track(long, beta, masks, a.track, a.n_or)
            if device.startswith("cuda") and torch.cuda.max_memory_allocated() > a.memory_cap_gib * 1024 ** 3:
                raise MemoryError("self GPU allocation exceeded the configured memory cap")
            row = {"L": L, "beta0": beta, "n_therm_production": nprod, "n_therm_long": nlong, "production_thermalize_s": prod_therm_s, "long_thermalize_s": long_therm_s, "peak_self_gpu_bytes": int(torch.cuda.max_memory_allocated()) if device.startswith("cuda") else 0, "observables": {}}
            for key in ("energy", "mag", "vortex"):
                s1 = summarize(prod_series[key])
                s2 = summarize(long_series[key])
                denom = math.hypot(s1["chain_mean_se"], s2["chain_mean_se"])
                row["observables"][key] = {"production": s1, "long": s2, "difference": s1["mean"] - s2["mean"], "difference_in_sigma": (s1["mean"] - s2["mean"]) / denom}
            result["rows"].append(row)
            a.output.write_text(json.dumps(result, indent=2), encoding="utf-8")
            print(json.dumps({"L": L, "beta0": beta, "energy_sigma": row["observables"]["energy"]["difference_in_sigma"], "mag_sigma": row["observables"]["mag"]["difference_in_sigma"]}), flush=True)
    result["status"] = "complete"
    a.output.write_text(json.dumps(result, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
