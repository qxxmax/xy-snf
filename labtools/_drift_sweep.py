"""Run labtools.diagnostics.drift_check over every chain-aware reference on E:.

Read-only; prints a table and writes labtools/_survey_out/drift_sweep.json.
"""
import gc
import glob
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import diagnostics as D  # noqa: E402

REF = r"E:\xy_snf_refs_20260812"
out = []
print("%-42s %-6s %7s %7s %12s %12s %10s %10s %9s"
      % ("run", "obs", "n_meas", "chains", "central", "err_jk", "z_quarter",
         "z_trend", "tau_int"))
for p in sorted(glob.glob(os.path.join(REF, "*.npz"))):
    stem = os.path.basename(p)[:-4]
    jp = os.path.join(REF, stem + ".json")
    if not os.path.exists(jp):
        continue
    meta = json.load(open(jp, encoding="utf-8"))
    L = meta["L"]
    V = L * L
    try:
        with np.load(p) as z:
            nm, nc = int(z["n_meas"]), int(z["n_chains"])
            if nm < 8:
                continue
            E = (-(z["Ax"] + z["Ay"]) / V).reshape(nm, nc)
            M = np.hypot(z["mx"], z["my"]).reshape(nm, nc)
        for name, s, key in (("E/V", E, "energy"), ("|m|", M, "mag")):
            dc = D.drift_check(s)
            tau, W = D.tau_int_gamma(s)
            rec = {"run": stem, "L": L, "beta": meta["beta"],
                   "kernel": meta["kernel"], "gap": meta["gap"],
                   "n_meas": nm, "n_chains": nc, "obs": key,
                   "central": meta["central"][key],
                   "err_chain_jackknife": meta["err_chain_jackknife"][key],
                   "tau_int_in_gaps": tau, "window": W,
                   "z_quarter": dc["z_quarter"], "z_trend": dc["z_trend"],
                   "z_half": dc["z_half"]}
            out.append(rec)
            print("%-42s %-6s %7d %7d %12.6f %12.3e %+10.1f %+10.1f %9.3f"
                  % (stem, name, nm, nc, rec["central"],
                     rec["err_chain_jackknife"], dc["z_quarter"],
                     dc["z_trend"], tau), flush=True)
    except MemoryError:
        # the host's commit charge is shared with several long GPU jobs; skip
        # rather than compete for it
        print("%-42s  SKIPPED (MemoryError)" % stem, flush=True)
    finally:
        E = M = None
        gc.collect()

with open(os.path.join(HERE, "_survey_out", "drift_sweep.json"), "w",
          encoding="utf-8") as f:
    json.dump(out, f, indent=1)
print("\nrows:", len(out))
bad = [r for r in out if abs(r["z_quarter"]) > 3 or abs(r["z_trend"]) > 3]
print("failing |z| < 3 on either column:", len(bad))
for r in sorted(bad, key=lambda r: -max(abs(r["z_quarter"]), abs(r["z_trend"]))):
    print("  %-42s %-6s z_q=%+.1f z_t=%+.1f  central=%.6f +/- %.2e"
          % (r["run"], r["obs"], r["z_quarter"], r["z_trend"], r["central"],
             r["err_chain_jackknife"]))
