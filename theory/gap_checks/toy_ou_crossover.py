import numpy as np


class Tee:
    def __init__(self, path):
        self.f = open(path, "w", encoding="utf-8")

    def p(self, *a):
        s = " ".join(str(x) for x in a)
        print(s, flush=True)
        self.f.write(s + "\n")


def sigma_exact(tau, m, n):
    phi = np.exp(-m / tau)
    k = np.arange(1, n)
    return 1.0 + (2.0 / n) * float(np.sum((n - k) * phi**k))


def sigma_mc(tau, m, n, reps=200000, seed=0):
    rng = np.random.default_rng(seed)
    phi1 = np.exp(-1.0 / tau)
    sig1 = np.sqrt(1.0 - phi1**2)
    x = rng.standard_normal(reps)
    W = np.zeros(reps)
    for _ in range(n):
        W += x
        for _ in range(m):
            x = phi1 * x + sig1 * rng.standard_normal(reps)
    v = float(W.var()) / n
    return v, v * np.sqrt(2.0 / reps)


def main():
    t = Tee("toy_ou_crossover.out")
    t.p("OU/AR(1) check of  var(W) = dbeta^2 * var(E) * n * Sigma_n(tau, m),")
    t.p("Sigma_n = 1 + (2/n) sum_{k=1}^{n-1} (n-k) rho(mk),  rho(t) = exp(-t/tau).")
    t.p("Work accumulated as W = sum_l x(t_l) with x sampled BEFORE the m updates")
    t.p("of each step, matching Delta W_l = dbeta * E(x_{l-1}) in the NE-MCMC driver.")
    t.p("")
    n = 64
    t.p(f"n = {n}, m = 1; asymptotes: A1 = coth(m/2tau) [tau<~m],")
    t.p("A2 = 2 tau/m [m<<tau<<nm], A3 = n [frozen, tau>>nm]")
    t.p(f"{'tau':>8} {'Sigma_exact':>12} {'Sigma_MC':>10} {'MC_err':>8} "
        f"{'A1':>8} {'A2':>8} {'A3':>6}")
    ok = True
    for i, tau in enumerate([0.5, 2.0, 4.0, 16.0, 64.0, 512.0, 1.0e4]):
        se = sigma_exact(tau, 1, n)
        sm, err = sigma_mc(tau, 1, n, seed=i)
        a1 = 1.0 / np.tanh(0.5 / tau)
        t.p(f"{tau:8.1f} {se:12.4f} {sm:10.4f} {err:8.4f} "
            f"{a1:8.3f} {2*tau:8.1f} {n:6d}")
        if abs(sm - se) > 4 * err:
            ok = False
    t.p("")
    t.p("m-scaling at tau = 4 (repo-like fast channel), n = 64:")
    t.p(f"{'m':>4} {'Sigma_exact':>12} {'Sigma_MC':>10} {'2tau/m':>8}")
    for m in [1, 2, 4, 8]:
        se = sigma_exact(4.0, m, n)
        sm, err = sigma_mc(4.0, m, n, seed=100 + m)
        t.p(f"{m:4d} {se:12.4f} {sm:10.4f} {8.0/m:8.2f}")
        if abs(sm - se) > 4 * err:
            ok = False
    t.p("")
    t.p("frozen-limit check: Sigma_n -> n * (1 - (n-1) m /(3 tau) + ...) as tau -> inf")
    for tau in [2000.0, 2.0e4]:
        se = sigma_exact(tau, 1, n)
        appr = n * (1.0 - (n - 1) / (3.0 * tau))
        t.p(f"  tau={tau:9.0f}  Sigma_exact={se:8.3f}  first-order={appr:8.3f}")
    t.p("")
    t.p("RESULT:", "PASS (MC agrees with the closed formula within 4 sigma "
        "in every regime)" if ok else "FAIL")


if __name__ == "__main__":
    main()
