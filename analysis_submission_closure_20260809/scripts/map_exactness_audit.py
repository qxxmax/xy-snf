import json
import math
import sys
from pathlib import Path

import numpy as np
import torch


ROOT = Path(r"D:\thermohmcsnf2d\xy_snf")
OUT = ROOT / "analysis_submission_closure_20260809" / "map_exactness_audit.json"
sys.path.insert(0, str(ROOT))

from snf_xy.loading import load_trained_flow
from snf_xy.smearing_o2 import XYStoutSmearingO2


def angle_diff(a, b):
    return torch.atan2(torch.sin(a - b), torch.cos(a - b))


def layer_stats(layer, cfgs):
    dims = tuple(range(1, layer.D + 1))
    logj = torch.zeros(cfgs.shape[0], dtype=cfgs.dtype)
    max_r = 0.0
    min_j = float("inf")
    x = cfgs
    for sm in range(layer.smearing_steps):
        for eo, mask in enumerate(layer.masks):
            zr, zi = layer._accumulate_Z(x, sm, eo)
            r = torch.sqrt(zr * zr + zi * zi + 1e-30)
            alpha = torch.atan2(zi, zr)
            c = torch.cos(x - alpha)
            wr = torch.cos(x) + zr
            wi = torch.sin(x) + zi
            den = 1 + 2 * r * c + r * r
            num = 1 + r * c
            jac = num / den
            logsite = torch.log(num) - torch.log(den)
            x = mask * torch.atan2(wi, wr) + (1 - mask) * x
            logj = logj + (mask * logsite).sum(dim=dims)
            active = mask.bool().expand_as(r)
            max_r = max(max_r, float(r[active].max().detach()))
            min_j = min(min_j, float(jac[active].min().detach()))
    return x, logj, max_r, min_j


def small_lattice_logdet(source_layer):
    layer = XYStoutSmearingO2(
        4, 4, 2, "cpu", torch.float64,
        smearing_steps=source_layer.smearing_steps,
        shells=tuple(source_layer.shells),
        rho_max_total=source_layer.rho_max_total,
    )
    with torch.no_grad():
        layer.raw.copy_(source_layer.raw)
    torch.manual_seed(20260809)
    flat = ((torch.rand(16, dtype=torch.float64) - 0.5) * 4.0).requires_grad_(True)
    def fn(v):
        return layer(v.reshape(1, 4, 4))[0].reshape(-1)
    jac = torch.autograd.functional.jacobian(fn, flat)
    sign, numeric = torch.linalg.slogdet(jac)
    _, _, analytic = layer(flat.reshape(1, 4, 4))
    numeric_value = float(numeric.detach())
    analytic_value = float(analytic[0].detach())
    return {
        "numeric_logabsdet": numeric_value,
        "analytic_logabsdet": analytic_value,
        "absolute_error": abs(numeric_value - analytic_value),
        "determinant_sign": float(sign.detach()),
    }


def main():
    torch.set_default_dtype(torch.float64)
    flow, meta = load_trained_flow(
        L=16, beta_tar=1.12, gap=0.10, device="cpu", dtype=torch.float64, root=str(ROOT)
    )
    layers = [x for x in flow.layers if isinstance(x, XYStoutSmearingO2)]
    with np.load(ROOT / "configs_eta" / "L16_snf_b1.12.npz", allow_pickle=False) as z:
        theta = torch.from_numpy(np.asarray(z["theta_f16"][:32], dtype=np.float64))
    x0 = theta.clone()
    x = x0.clone()
    logf = torch.zeros(len(x), dtype=torch.float64)
    max_r = 0.0
    min_j = float("inf")
    for layer in layers:
        x, lj, r, j = layer_stats(layer, x)
        logf += lj
        max_r = max(max_r, r)
        min_j = min(min_j, j)
    xf = x.clone()
    logr = torch.zeros(len(x), dtype=torch.float64)
    for layer in reversed(layers):
        x, _, lj = layer.inverse(x)
        logr += lj
    diff = angle_diff(x, x0).detach()
    alpha = 0.731
    rot, _, _ = layers[len(layers) // 2](x0 + alpha)
    base, _, _ = layers[len(layers) // 2](x0)
    reflection, _, _ = layers[len(layers) // 2](-x0)
    log_balance = (logf + logr).detach()
    rotation_error = angle_diff(rot, base + alpha).detach()
    reflection_error = angle_diff(reflection, -base).detach()
    result = {
        "checkpoint": meta["path"],
        "n_maps": len(layers),
        "n_configurations": len(x0),
        "forward_inverse_max_angle_error": float(diff.abs().max()),
        "forward_inverse_rms_angle_error": float(torch.sqrt(torch.mean(diff * diff))),
        "forward_inverse_logjac_max_error": float(log_balance.abs().max()),
        "sampled_max_R": max_r,
        "configured_R_bound": float(layers[0].rho_max_total),
        "sampled_min_site_jacobian": min_j,
        "rotation_equivariance_max_error": float(rotation_error.abs().max()),
        "reflection_equivariance_max_error": float(reflection_error.abs().max()),
        "small_lattice_full_jacobian": small_lattice_logdet(layers[len(layers) // 2]),
    }
    OUT.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
