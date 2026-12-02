import hashlib
import json
import math
from pathlib import Path

import numpy as np
from scipy.integrate import simpson
from scipy.special import logsumexp

ROOT = Path(r"D:\thermohmcsnf2d\xy_snf")
OUT = ROOT / "analysis_submission_closure_20260809"


def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


data = json.loads((OUT / "free_energy_ti_audit.json").read_text(encoding="utf-8"))
curve = data["curve"]
beta = np.array([x["beta"] for x in curve])
ef = np.array([x["forward_energy"] for x in curve])
er = np.array([x["reverse_energy"] for x in curve])
v = data["L"] ** 2
ti_simpson = 0.5 * (simpson(ef, x=beta) + simpson(er, x=beta)) * v
ti_trapezoid = 0.5 * (np.trapezoid(ef, x=beta) + np.trapezoid(er, x=beta)) * v
stored_ti = data["thermodynamic_integration"]["combined"]
tie = data["thermodynamic_integration"]["total_error"]
result = {
    "stored_ti": stored_ti,
    "recomputed_simpson_from_saved_curve": float(ti_simpson),
    "absolute_recompute_difference": float(abs(ti_simpson - stored_ti)),
    "trapezoid_crosscheck": float(ti_trapezoid),
    "simpson_trapezoid_difference": float(ti_simpson - ti_trapezoid),
    "methods": {},
}
for method in ("ne", "snf"):
    path = Path(data["jarzynski"][method]["source"])
    with np.load(path, allow_pickle=False) as z:
        W = np.asarray(z["W"], dtype=np.float64)
    dF = float(-(logsumexp(-W) - math.log(len(W))))
    method_se = float(data["jarzynski"][method]["bootstrap"]["sd"])
    combined = math.hypot(tie, method_se)
    result["methods"][method] = {
        "source": str(path),
        "sha256": sha256(path),
        "N": int(len(W)),
        "recomputed_jarzynski": dF,
        "absolute_recompute_difference": abs(dF - data["jarzynski"][method]["estimate"]),
        "difference_from_ti": dF - stored_ti,
        "combined_error": combined,
        "absolute_z": abs(dF - stored_ti) / combined,
    }
(OUT / "free_energy_ti_validation.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
print(json.dumps(result, indent=2))
