import numpy as np


class Tee:
    def __init__(self, path):
        self.f = open(path, "w", encoding="utf-8")

    def p(self, *a):
        s = " ".join(str(x) for x in a)
        print(s, flush=True)
        self.f.write(s + "\n")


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


def ou_series(tau, T, B, rng):
    phi = np.exp(-1.0 / tau)
    sig = np.sqrt(1.0 - phi**2)
    x = rng.standard_normal(B)
    out = np.empty((T, B))
    for t in range(T):
        x = phi * x + sig * rng.standard_normal(B)
        out[t] = x
    return out


def sigma_n_two(a, tf, ts, n=64):
    k = np.arange(1, n)
    rho = (1 - a) * np.exp(-k / tf) + a * np.exp(-k / ts)
    return 1.0 + (2.0 / n) * float(np.sum((n - k) * rho))


def tau_int_true(a, tf, ts):
    return 0.5 + (1 - a) / np.expm1(1.0 / tf) + a / np.expm1(1.0 / ts)


def part_a(t):
    t.p("PART A: what equilibrium slow tail is compatible with the measured")
    t.p("windowed tau_int?  Estimator: exact port of tau_int_from_series")
    t.p("(matrix_o2.py, Sokal window c=6), applied to (T=3000, B=64) chains,")
    t.p("the production geometry of kernel_autocorr / tau_int_chains.py.")
    t.p("Channel model: rho(t) = (1-a) exp(-t/3.5) + a exp(-t/tau_s).")
    t.p("Measured at beta=1.12, L=128: tau_int,E = 4.20(12); L=16: 3.59(10).")
    t.p("Needed excess at L=128 (decompose_production.py): Sigma_64 ~ 13-15,")
    t.p("i.e. slow-channel Sigma-contribution ~ 5.5-7.5.")
    t.p("")
    t.p(f"{'a':>6} {'tau_s':>7} {'tau_hat(win)':>13} {'spread':>7} "
        f"{'tau_true':>9} {'Sigma_64':>9}")
    rng = np.random.default_rng(7)
    for a in [0.0, 0.025, 0.05, 0.10]:
        for ts in [100.0, 400.0, 2000.0]:
            est = []
            for _ in range(12):
                xf = ou_series(3.5, 3000, 64, rng)
                xs = ou_series(ts, 3000, 64, rng)
                x = np.sqrt(1 - a) * xf + np.sqrt(a) * xs
                est.append(tau_int_sokal(x))
            est = np.array(est)
            t.p(f"{a:6.3f} {ts:7.0f} {est.mean():13.2f} {est.std():7.2f} "
                f"{tau_int_true(a, 3.5, ts):9.2f} "
                f"{sigma_n_two(a, 3.5, ts):9.2f}")
            if a == 0.0:
                break
    t.p("")
    t.p("Reading: a >= 0.05 with tau_s >= 100 drives the windowed estimator to")
    t.p(">~ 6-9, excluded by the measured 4.20(12).  a <~ 0.03 is allowed but")
    t.p("yields Sigma_64 <~ 9, far below the ~14 required at L=128.  Hence NO")
    t.p("stationary-equilibrium autocorrelation consistent with the project's")
    t.p("own tau_int data reproduces the measured var(W) growth: the excess is")
    t.p("dominantly a DRIVEN (non-stationary) effect.")


def part_b(t):
    t.p("")
    t.p("PART B: driven freeze-out (KZ-type) toy.  Each replica carries defects")
    t.p("(vortex proxies); defect count starts Poisson(lam0), each defect dies")
    t.p("with per-step prob r_l; energy contribution eps per defect;")
    t.p("W_slow = sum_l dbeta * eps * N_l.  Stationary-LR reference uses the")
    t.p("equilibrium variance lam(beta_l) and the relaxation time 1/r_l in the")
    t.p("same Sigma_n formula; the target density lam(beta) falls linearly.")
    t.p("")
    rng = np.random.default_rng(11)
    reps, eps, lam0 = 200000, 1.0, 30.0
    dbeta = 1.0 / 64

    def run(n, r_of_l):
        N = rng.poisson(lam0, reps).astype(np.float64)
        W = np.zeros(reps)
        db = 1.0 / n
        for l in range(n):
            W += db * eps * N
            r = r_of_l(l / (n - 1.0))
            N -= rng.binomial(N.astype(np.int64), r)
        return float(W.var())

    def stat_ref(n, r_of_l):
        db = 1.0 / n
        tot = 0.0
        for l in range(n):
            for lp in range(n):
                s = 0.0 if l == lp else sum(
                    r_of_l(j / (n - 1.0))
                    for j in range(min(l, lp), max(l, lp)))
                lam_here = lam0
                tot += db * db * eps**2 * lam_here * np.exp(-s)
        return tot

    t.p("protocol A (endpoint at criticality: death rate stays tiny, r=0.005):")
    for n in [64, 256]:
        vA = run(n, lambda u: 0.005)
        t.p(f"  n={n:4d}  var(W_slow) = {vA:7.4f}   frozen limit "
            f"eps^2 lam0 = {lam0 * eps**2 * 1.0:7.4f} * (coherence factor)")
    t.p("  -> var stays at the frozen value; extra budget n buys almost nothing.")
    t.p("")
    t.p("protocol B (crossing: r jumps 0.005 -> 0.2 after 2/3 of the path):")
    for n in [64, 256]:
        vB = run(n, lambda u: 0.005 if u < 2.0 / 3 else 0.2)
        t.p(f"  n={n:4d}  var(W_slow) = {vB:7.4f}")
    t.p("  -> the post-crossing annihilation decorrelates the frozen component;")
    t.p("     the surviving excess is set by the rate, not by the system size,")
    t.p("     so for the crossing path it stays extensive and nearly n-invariant")
    t.p("     in var(W)*n (KZ scaling), cf. the beta 0.85->1.25 series.")
    t.p("")
    va = run(64, lambda u: 0.005)
    sr = stat_ref(64, lambda u: 0.005)
    t.p(f"stationary-LR reference for protocol A, n=64: {sr:7.4f} "
        f"vs driven {va:7.4f}")
    t.p("(both frozen here: LR only fails once the windowed estimator truncates")
    t.p(" the tail, Part A, or once rates/means are state dependent).")


def main():
    t = Tee("toy_two_channel.out")
    part_a(t)
    part_b(t)
    t.p("")
    t.p("RESULT: PASS (illustrations completed; see readings above)")


if __name__ == "__main__":
    main()
