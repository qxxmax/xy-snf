r"""Part 3: dynamic critical behavior of Cabibbo-Marinari heat bath + OR for
the 2D SU(3) PCM,  S = -(beta/3) sum_{x,mu} Re Tr(U_x^dag U_{x+mu}).

Measures, on a set of (L, beta) points in the scaling region:
    E (bond energy in [-1,1]), chi, xi_2nd (second-moment correlation length),
    tau_int of chi via the Gamma method (reusing ref_chain_aware.tau_int_gamma,
    chain-aware: rho averaged over B independent chains), all with chain-level
    (delete-one-chain jackknife) errors.  Then fits tau_int ~ c * xi^z.

Modes:
    --calibrate          coarse beta -> xi map to choose scan points
    --points L:beta,...  the production scan (measure every sweep)
    --fit                read su3/out/scan_*.json, fit z, write PNG + JSON

tau_int convention: measurements are taken once per compound update
(1 CM heat-bath sweep + n_or OR sweeps), so tau_int is in units of compound
sweeps.  Madras-Sokal error: var(tau) ~ (2(2W+1)/N_tot) tau^2.
"""
import argparse
import glob
import json
import math
import os
import time

import numpy as np
import torch

from su3.util import bootstrap, mem_report, save_json, OUT_DIR
from su3 import pcm3
from su3 import heatbath3 as hb

bootstrap()
from ref_chain_aware import tau_int_gamma          # noqa: E402  (repo root)


def jackknife_xi(chi_cm, f1_cm, L):
    """chi_cm, f1_cm: per-chain means (B,). Returns (xi, err, chi, chi_err)."""
    B = len(chi_cm)
    xi0 = pcm3.xi_second(chi_cm.mean(), f1_cm.mean(), L)
    xis = np.array([pcm3.xi_second(np.delete(chi_cm, c).mean(),
                                   np.delete(f1_cm, c).mean(), L)
                    for c in range(B)])
    err = math.sqrt((B - 1) / B * ((xis - xis.mean()) ** 2).sum())
    chi_err = chi_cm.std(ddof=1) / math.sqrt(B)
    return xi0, err, float(chi_cm.mean()), float(chi_err)


@torch.no_grad()
def run_point(L, beta, B, n_therm, n_meas, dev, gen, n_or=1, log_every=500,
              tag=""):
    t0 = time.time()
    U, masks = hb.thermalize(B, L, beta, dev, gen, n_therm=n_therm, n_or=n_or)
    print(f"  [{tag}] thermalized {B}x{L}x{L} at beta={beta} "
          f"({n_therm} sweeps, {time.time()-t0:.0f}s)", flush=True)
    e_s, chi_s, f1_s = [], [], []
    nfail_tot = 0
    max_drift = 0.0
    t0 = time.time()
    for it in range(n_meas):
        U, nf = hb.sweep(U, beta, masks, gen, n_or=n_or)
        nfail_tot += nf
        if (it + 1) % 500 == 0:
            du, dd = pcm3.su3_deviation(U)
            max_drift = max(max_drift, du, dd)
            U = pcm3.project_su3(U)
        m = pcm3.measure(U)
        e_s.append(m["e"])
        chi_s.append(m["chi0"])
        f1_s.append(m["f1"])
        if (it + 1) % log_every == 0:
            el = time.time() - t0
            print(f"  [{tag}] sweep {it+1}/{n_meas} ({el:.0f}s, "
                  f"{el/(it+1)*1e3:.1f} ms/sweep)", flush=True)
    e_s = np.stack(e_s)          # (n_meas, B)
    chi_s = np.stack(chi_s)
    f1_s = np.stack(f1_s)

    E = float(e_s.mean())
    E_err = float(e_s.mean(0).std(ddof=1) / math.sqrt(B))
    xi, xi_err, chi, chi_err = jackknife_xi(chi_s.mean(0), f1_s.mean(0), L)
    tau, W = tau_int_gamma(chi_s)
    tau_err = tau * math.sqrt(2.0 * (2 * W + 1) / chi_s.size)
    tau_e, We = tau_int_gamma(e_s)
    tau_e_err = tau_e * math.sqrt(2.0 * (2 * We + 1) / e_s.size)

    out = {"L": L, "beta": beta, "B": B, "n_therm": n_therm, "n_meas": n_meas,
           "n_or": n_or, "E": E, "E_err": E_err, "chi": chi, "chi_err": chi_err,
           "xi2nd": xi, "xi2nd_err": xi_err,
           "tau_int_chi_sweeps": tau, "tau_int_chi_err": tau_err, "gamma_window": W,
           "tau_int_e_sweeps": tau_e, "tau_int_e_err": tau_e_err,
           "xi_over_L": xi / L, "kp_failures": nfail_tot,
           "max_su3_drift_before_reproject": max_drift,
           "seconds": round(time.time() - t0, 1)}
    print(f"  [{tag}] E={E:.6f}({E_err:.6f})  chi={chi:.2f}({chi_err:.2f})  "
          f"xi={xi:.3f}({xi_err:.3f})  tau_chi={tau:.2f}({tau_err:.2f}) W={W}",
          flush=True)
    stem = f"scan_L{L}_b{beta:.3f}_or{n_or}" + (f"_{tag}" if tag else "")
    np.savez_compressed(os.path.join(OUT_DIR, stem + ".npz"),
                        e=e_s, chi0=chi_s, f1=f1_s)
    save_json(stem + ".json", out)
    return out


def fit_z(pattern="scan_L*_or1*.json", label="hb+or"):
    files = sorted(glob.glob(os.path.join(OUT_DIR, pattern)))
    pts = []
    for fn in files:
        if "_cal" in os.path.basename(fn):
            continue
        with open(fn, encoding="utf-8") as f:
            d = json.load(f)
        if d.get("skip_in_fit"):
            continue
        pts.append(d)
    if len(pts) < 3:
        print(f"fit_z: only {len(pts)} points, skipping")
        return None
    x = np.array([math.log(p["xi2nd"]) for p in pts])
    xe = np.array([p["xi2nd_err"] / p["xi2nd"] for p in pts])
    y = np.array([math.log(p["tau_int_chi_sweeps"]) for p in pts])
    ye = np.array([p["tau_int_chi_err"] / p["tau_int_chi_sweeps"] for p in pts])
    # weighted LS with x-errors propagated iteratively into y-errors
    z = 2.0
    for _ in range(6):
        w = 1.0 / (ye ** 2 + (z * xe) ** 2)
        X = np.vstack([np.ones_like(x), x]).T
        C = np.linalg.inv(X.T @ (w[:, None] * X))
        bet = C @ X.T @ (w * y)
        z = bet[1]
    resid = y - X @ bet
    chi2 = float((w * resid ** 2).sum())
    z_err = math.sqrt(C[1, 1])
    out = {"label": label,
           "points": [{k: p[k] for k in ("L", "beta", "xi2nd", "xi2nd_err",
                                         "tau_int_chi_sweeps", "tau_int_chi_err")}
                      for p in pts],
           "z": float(z), "z_err": float(z_err),
           "log_amplitude": float(bet[0]),
           "chi2": chi2, "dof": len(pts) - 2}
    print(f"z fit [{label}]: z = {z:.3f} +- {z_err:.3f} "
          f"(chi2/dof = {chi2:.2f}/{len(pts)-2})", flush=True)
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(5, 4))
        xs = np.array([p["xi2nd"] for p in pts])
        ys = np.array([p["tau_int_chi_sweeps"] for p in pts])
        ax.errorbar(xs, ys, xerr=[p["xi2nd_err"] for p in pts],
                    yerr=[p["tau_int_chi_err"] for p in pts], fmt="o", capsize=3)
        xx = np.linspace(xs.min() * 0.9, xs.max() * 1.1, 50)
        ax.plot(xx, np.exp(bet[0]) * xx ** z, "--",
                label=f"z = {z:.2f} +- {z_err:.2f}")
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel(r"$\xi_{2nd}$")
        ax.set_ylabel(r"$\tau_{int}(\chi)$ [sweeps]")
        ax.set_title(f"SU(3) PCM, CM heat bath + OR ({label})")
        ax.legend()
        fig.tight_layout()
        png = os.path.join(OUT_DIR, f"tau_vs_xi_{label.replace('+','_')}.png")
        fig.savefig(png, dpi=150)
        print(f"[saved] {png}", flush=True)
    except Exception as exc:                          # plot is best-effort
        print(f"plot skipped: {exc}")
    save_json(f"zfit_{label.replace('+','_')}.json", out)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--calibrate", action="store_true")
    ap.add_argument("--cal_L", type=int, default=32)
    ap.add_argument("--cal_betas", type=str, default="4.2,4.6,5.0,5.4,5.8")
    ap.add_argument("--points", type=str, default="")
    ap.add_argument("--B", type=int, default=96)
    ap.add_argument("--n_therm", type=int, default=1500)
    ap.add_argument("--n_meas", type=int, default=3500)
    ap.add_argument("--n_or", type=int, default=1)
    ap.add_argument("--fit", action="store_true")
    ap.add_argument("--seed", type=int, default=20260814)
    args = ap.parse_args()

    if args.fit:
        fit_z(f"scan_L*_or{args.n_or}*.json",
              "hb+or" if args.n_or else "hb")
        return

    from snf_xy.vram_gate import wait_for_vram
    if args.device.startswith("cuda"):
        wait_for_vram(min_free_mib=6000, poll_s=60)
    dev = args.device if torch.cuda.is_available() else "cpu"
    gen = torch.Generator(device=dev)
    gen.manual_seed(args.seed)

    if args.calibrate:
        for beta in [float(b) for b in args.cal_betas.split(",")]:
            run_point(args.cal_L, beta, B=16, n_therm=800, n_meas=800,
                      dev=dev, gen=gen, n_or=args.n_or, tag="cal")
        mem_report("scan-cal")
        return

    for pt in args.points.split(","):
        Ls, bs = pt.split(":")
        run_point(int(Ls), float(bs), B=args.B, n_therm=args.n_therm,
                  n_meas=args.n_meas, dev=dev, gen=gen, n_or=args.n_or)
    mem_report("scan")


if __name__ == "__main__":
    main()
