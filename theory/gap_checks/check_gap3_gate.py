# check_gap3_gate.py -- numerical sanity checks for gap_closure.tex, Gap 3
# (C-r2a, the rho-gate).  Verifies on a toy gated radial map on S^3:
#   * gate exponent 2 (the implemented h = rho^2/(rho^2+rho0^2)):
#       |T(u,s) - u| = O(rho^2),  |dT/ds| = O(rho) -> 0   (C^1 with DT(0)=0),
#       but second radial differences have direction-dependent limits (not C^2);
#   * gate exponent 1 (h = rho/(rho+rho0)): directional derivatives at s=0
#       exist per ray but are NOT linear in the direction (not differentiable).
# CPU only, float64, numpy only.  Evidence, not proof.

import numpy as np

rng = np.random.default_rng(7)
PI = np.pi
FAIL = []


def note(ok, msg):
    tag = "PASS" if ok else "FAIL"
    print(f"[{tag}] {msg}")
    if not ok:
        FAIL.append(msg)


RHO0 = 0.5
C1, C2 = 0.35, -0.2          # profile coefficients (sum k|c_k| < 1: monotone)


def gate2(rho):
    return rho * rho / (rho * rho + RHO0 ** 2)


def gate1(rho):
    return rho / (rho + RHO0)


def T_map(u, s, gate):
    """gated radial map on S^3 about the pole omega = s/|s|; identity at s=0.
    profile g(theta; psi) = theta + psi*(C1 sin theta + C2 sin 2 theta)."""
    rho = np.linalg.norm(s)
    if rho == 0.0:
        return u.copy()
    omega = s / rho
    ct = float(np.clip(u @ omega, -1.0, 1.0))
    theta = np.arccos(ct)
    perp = u - ct * omega
    sp = np.linalg.norm(perp)
    psi = gate(rho)
    g = theta + psi * (C1 * np.sin(theta) + C2 * np.sin(2 * theta))
    if sp < 1e-14:
        return u.copy()
    return np.cos(g) * omega + np.sin(g) * perp / sp


def unit(v):
    return v / np.linalg.norm(v)


u = unit(np.array([0.3, -0.5, 0.7, 0.4]))
omegas = [unit(rng.normal(size=4)) for _ in range(4)]

print("== Gap 3: gate exponent 2 (implemented gate) ==")
print("   rho        |T(u,s)-u|      max_j |dT/ds_j|   (expect ~rho^2 and ~rho)")
devs, ders, rhos = [], [], [0.1, 0.01, 0.001, 1e-4]
for rho in rhos:
    dev_max, der_max = 0.0, 0.0
    for om in omegas:
        s = rho * om
        dev_max = max(dev_max, np.linalg.norm(T_map(u, s, gate2) - u))
        h = 1e-7 * max(rho, 1e-3)
        for j in range(4):
            e = np.zeros(4)
            e[j] = h
            d = (T_map(u, s + e, gate2) - T_map(u, s - e, gate2)) / (2 * h)
            der_max = max(der_max, np.linalg.norm(d))
    devs.append(dev_max)
    ders.append(der_max)
    print(f"   {rho:8.1e}  {dev_max:12.4e}   {der_max:12.4e}")
p_dev = np.polyfit(np.log(rhos[1:]), np.log(devs[1:]), 1)[0]
p_der = np.polyfit(np.log(rhos[1:]), np.log(np.maximum(ders[1:], 1e-300)), 1)[0]
note(abs(p_dev - 2.0) < 0.1, f"deviation from identity scales like rho^{p_dev:.3f} (expect 2)")
note(abs(p_der - 1.0) < 0.1, f"derivative w.r.t. s scales like rho^{p_der:.3f} (expect 1), so DT -> 0 = DT(0)")

# not C^2: for a C^2 map with DT(0)=0 the one-sided second difference
# [T(2t w) - 2 T(t w) + T(0)]/t^2 converges to D2T(0)[w,w], which is EVEN in w.
# Our map converges to (2/rho0^2) Xi(w), whose C1-part (the sin-theta mode) is
# odd in w; so the +w and -w limits differ and T cannot be C^2 at s = 0.
print("   one-sided second differences [T(2t w)-2T(t w)+T(0)]/t^2 at t=1e-4:")
om = omegas[0]
t = 1e-4
d2p = (T_map(u, 2 * t * om, gate2) - 2 * T_map(u, t * om, gate2) + u) / t ** 2
d2m = (T_map(u, -2 * t * om, gate2) - 2 * T_map(u, -t * om, gate2) + u) / t ** 2
print(f"     ray +w: {np.round(d2p, 4)}")
print(f"     ray -w: {np.round(d2m, 4)}")
odd = np.linalg.norm(d2p - d2m)
note(odd > 0.1,
     f"one-sided second differences along +w and -w differ by {odd:.4f} "
     "(odd part nonzero): T is C^1,1 but not C^2 at s=0")

print("== Gap 3: gate exponent 1 (too weak) ==")
# directional derivatives along rays exist:
t1, t2 = 1e-5, 1e-6
D = []
for om in omegas[:2]:
    d1 = (T_map(u, t1 * om, gate1) - u) / t1
    d2 = (T_map(u, t2 * om, gate1) - u) / t2
    note(np.linalg.norm(d1 - d2) < 1e-3,
         f"ray derivative converged along {np.round(om, 2)} (|diff| {np.linalg.norm(d1-d2):.1e})")
    D.append(d2)
om3 = unit(omegas[0] + omegas[1])
c = np.linalg.norm(omegas[0] + omegas[1])
d3 = (T_map(u, t2 * om3, gate1) - u) / t2
lin_residual = np.linalg.norm(d3 - (D[0] + D[1]) / c)
note(lin_residual > 1e-2,
     f"directional derivatives NOT linear in the direction (residual {lin_residual:.4f}): "
     "exponent-1 gate is not differentiable at s=0")

# same test for exponent 2: everything vanishes, linearity trivially holds
d3b = (T_map(u, t2 * om3, gate2) - u) / t2
note(np.linalg.norm(d3b) < 1e-5,
     f"exponent-2 gate: ray derivative at 0 vanishes (|D| = {np.linalg.norm(d3b):.1e}), consistent with DT(0)=0")

print()
print("SUMMARY:", "ALL CHECKS PASSED" if not FAIL else f"{len(FAIL)} FAILURES")
for f in FAIL:
    print("  FAILED:", f)
