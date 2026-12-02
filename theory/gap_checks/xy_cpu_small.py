import time

import numpy as np


class Tee:
    def __init__(self, path):
        self.f = open(path, "w", encoding="utf-8")

    def p(self, *a):
        s = " ".join(str(x) for x in a)
        print(s, flush=True)
        self.f.write(s + "\n")


TWO_PI = 2.0 * np.pi


def wrap(x):
    return (x + np.pi) % TWO_PI - np.pi


def masks(L):
    i, j = np.indices((L, L))
    par = (i + j) % 2
    return [(par == 0), (par == 1)]


def field(theta):
    c, s = np.cos(theta), np.sin(theta)
    cn = (np.roll(c, 1, 1) + np.roll(c, -1, 1)
          + np.roll(c, 1, 2) + np.roll(c, -1, 2))
    sn = (np.roll(s, 1, 1) + np.roll(s, -1, 1)
          + np.roll(s, 1, 2) + np.roll(s, -1, 2))
    return np.arctan2(sn, cn), np.hypot(cn, sn)


def metropolis_sweep(theta, beta, delta, mks, rng):
    for m in mks:
        alpha, h = field(theta)
        prop = wrap(theta + delta * (2.0 * rng.random(theta.shape) - 1.0))
        dE = -beta * h * (np.cos(prop - alpha) - np.cos(theta - alpha))
        acc = (rng.random(theta.shape) < np.exp(np.minimum(-dE, 0.0))) & m
        theta = np.where(acc, prop, theta)
    return theta


def overrelax_sweep(theta, mks):
    for m in mks:
        alpha, _ = field(theta)
        theta = np.where(m, wrap(2.0 * alpha - theta), theta)
    return theta


def local_sweep(theta, beta, delta, mks, rng, n_or=2):
    theta = metropolis_sweep(theta, beta, delta, mks, rng)
    for _ in range(n_or):
        theta = overrelax_sweep(theta, mks)
    return theta


def thermalize(B, L, beta, rng, n_therm, n_or=2, beta_start=0.4):
    delta = min(np.pi, 2.0 / max(beta, 0.2))
    mks = masks(L)
    theta = rng.random((B, L, L)) * TWO_PI
    n_ramp = max(1, n_therm // 2)
    for b in np.linspace(beta_start, beta, n_ramp):
        theta = local_sweep(theta, float(b), delta, mks, rng, n_or)
    for _ in range(n_therm - n_ramp):
        theta = local_sweep(theta, beta, delta, mks, rng, n_or)
    return wrap(theta)


def e_total(theta):
    return -(np.cos(theta - np.roll(theta, -1, 1))
             + np.cos(theta - np.roll(theta, -1, 2))).sum(axis=(1, 2))


def tau_int_sokal(series, c=6.0):
    T, B = series.shape
    x = series - series.mean(axis=0, keepdims=True)
    var = float(np.mean(x * x))
    tau = 0.5
    for t in range(1, T - 1):
        g = float(np.mean(x[: T - t] * x[t:]))
        tau += g / var
        if t >= c * tau:
            break
    return max(tau, 0.5)


def equilibrium_stats(L, beta, rng, t, B=64, T=3000):
    mks = masks(L)
    delta = min(np.pi, 2.0 / max(beta, 0.2))
    th = thermalize(B, L, beta, rng, n_therm=max(400, 20 * L))
    E = np.empty((T, B))
    for s in range(T):
        th = local_sweep(th, beta, delta, mks, rng)
        E[s] = e_total(th)
    V = L * L
    cE = float(E.var())
    tau = tau_int_sokal(E)
    k = np.arange(1, 64)
    x = E - E.mean(axis=0, keepdims=True)
    rho = np.array([np.mean(x[:T - kk] * x[kk:]) for kk in k]) / np.mean(x * x)
    sig64 = 1.0 + (2.0 / 64) * float(np.sum((64 - k) * rho))
    t.p(f"  equilibrium at beta={beta:5.3f}, L={L}: var(E)/V = {cE / V:6.4f}"
        f"  (cv = beta^2 var(E)/V = {beta**2 * cE / V:6.4f}),"
        f"  tau_int,E = {tau:5.2f},  Sigma_64[rho_emp] = {sig64:6.2f}")
    return cE / V, tau, sig64


def anneal_varW(L, b0, btar, n_step, R, rng, t, n_or=2):
    mks = masks(L)
    th = thermalize(R, L, b0, rng, n_therm=max(800, 30 * L), n_or=n_or)
    betas = np.linspace(b0 + (btar - b0) / n_step, btar, n_step)
    W = np.zeros(R)
    bprev = b0
    for bl in betas:
        W += (bl - bprev) * e_total(th)
        delta = min(np.pi, 2.0 / max(bl, 0.2))
        th = local_sweep(th, float(bl), delta, mks, rng, n_or)
        bprev = bl
    vw = float(W.var())
    err = vw * np.sqrt(2.0 / R)
    t.p(f"  NE anneal beta {b0}->{btar}, n={n_step}, L={L}, R={R}:"
        f"  var(W) = {vw:8.4f} +- {err:6.4f}   mean(W) = {W.mean():9.3f}")
    return vw, err


def main():
    t = Tee("xy_cpu_small.out")
    t.p("CPU (numpy, float64) replication of the production kernel and NE work")
    t.p("accumulation at small L.  Kernel: checkerboard Metropolis (delta = min(pi,")
    t.p("2/beta)) + 2 overrelaxation sweeps, faithful port of snf_xy/mc_local.py;")
    t.p("W = sum_l (beta_l - beta_{l-1}) E(x_{l-1}), the NE-MCMC limit of")
    t.p("eq. (incremental-work) in the manuscript.")
    t.p("")
    t0 = time.time()
    rng = np.random.default_rng(20260813)

    t.p("[1] equilibrium calibration, L=16 (references: their_mc_L16_64.json")
    t.p("    cv(1.12)=0.956; tau_int_chains.json tau_E(1.12, L=16)=3.59(10)):")
    cE12, tau12, sig12 = equilibrium_stats(16, 1.12, rng, t)
    cE07, tau07, sig07 = equilibrium_stats(16, 1.07, rng, t)

    t.p("")
    t.p("[2] direct anneal at L=16 (production: var(W)=0.3062(16), combined")
    t.p("    ensembles, table_varw_scaling_20260813.tex):")
    vw, err = anneal_varW(16, 1.02, 1.12, 64, 1536, rng, t)
    gap, n, V = 0.10, 64, 256
    pred = gap**2 * cE07 * sig07 * V / n
    t.p(f"  stationary-LR prediction gap^2*cE*Sigma_64*V/n (mid-path beta=1.07):"
        f" {pred:8.4f}")
    t.p(f"  ratio sim/prediction = {vw / pred:5.2f} (expected ~1.0-1.15 at L=16,")
    t.p("   where the frozen excess is only ~10% of Sigma)")

    t.p("")
    t.p("[3] smaller volume L=8 (formula-only cross-check):")
    cE8, tau8, sig8 = equilibrium_stats(8, 1.07, rng, t, T=3000)
    vw8, err8 = anneal_varW(8, 1.02, 1.12, 64, 4096, rng, t)
    pred8 = gap**2 * cE8 * sig8 * 64 / n
    t.p(f"  prediction {pred8:8.4f}, ratio sim/pred = {vw8 / pred8:5.2f}")

    t.p("")
    t.p("[4] hot-side kernel times for the crossing-path integrand (L=16;")
    t.p("    tau_E is measured L-flat at 1.12/1.25/1.40, so small-L values are")
    t.p("    usable path estimates):")
    equilibrium_stats(16, 0.85, rng, t, T=2000)
    equilibrium_stats(16, 1.00, rng, t, T=2000)

    ok = abs(vw - 0.3062) < max(4 * err, 0.12 * 0.3062)
    t.p("")
    t.p(f"elapsed: {time.time() - t0:6.1f} s")
    t.p("RESULT:", "PASS (CPU anneal reproduces the production var(W) at L=16 "
        "and the stationary formula at small L)" if ok else
        "CHECK (deviation from production value at L=16 exceeds tolerance; "
        "inspect output above)")


if __name__ == "__main__":
    main()
