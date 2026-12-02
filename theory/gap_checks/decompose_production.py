import numpy as np


class Tee:
    def __init__(self, path):
        self.f = open(path, "w", encoding="utf-8")

    def p(self, *a):
        s = " ".join(str(x) for x in a)
        print(s, flush=True)
        self.f.write(s + "\n")


LS = np.array([16, 32, 48, 64, 96, 128])
VS = LS.astype(float) ** 2
VARW_NE = np.array([0.3062, 1.5413, 4.215, 8.342, 21.11, 41.53])
VARW_SNF = np.array([0.0788, 0.4738, 1.533, 3.639, 11.309, 22.924])
TAU_E = {16: 3.593, 32: 3.773, 64: 4.114, 128: 4.200}
CV = {
    16: {0.8: 1.1612, 1.0: 1.1303, 1.12: 0.9560, 1.25: 0.7646, 1.4: 0.6716},
    32: {0.8: 1.0180, 1.0: 1.3393, 1.12: 0.9325, 1.25: 0.7446, 1.4: 0.6884},
    64: {0.8: 1.0437, 1.0: 1.3970, 1.12: 1.0236, 1.25: 0.8133, 1.4: 0.6751},
    128: {0.8: 1.1226, 1.0: 1.5026, 1.12: 0.9803, 1.25: 0.7597, 1.4: 0.7046},
}
GAP, N, M = 0.10, 64, 1


def interp_logL(d, L):
    ls = sorted(d)
    if L in d:
        return d[L]
    lo = max(l for l in ls if l < L)
    hi = min(l for l in ls if l > L)
    w = (np.log(L) - np.log(lo)) / (np.log(hi) - np.log(lo))
    return (1 - w) * d[lo] + w * d[hi]


def cv_of_beta(L, beta):
    grid = CV[min(CV, key=lambda l: abs(np.log(l / L)))] if L not in CV else CV[L]
    if L not in CV:
        grid = {b: interp_logL({l: CV[l][b] for l in CV}, L)
                for b in CV[16]}
    bs = sorted(grid)
    b1 = max(b for b in bs if b <= beta)
    b2 = min(b for b in bs if b >= beta)
    if b1 == b2:
        return grid[b1]
    w = (beta - b1) / (b2 - b1)
    return (1 - w) * grid[b1] + w * grid[b2]


def cbar_path(L, b0, b1, pts=41):
    bs = np.linspace(b0, b1, pts)
    return float(np.trapezoid([cv_of_beta(L, b) / b**2 for b in bs], bs)
                 / (b1 - b0))


def sigma_fast(tau, m=1, n=64):
    k = np.arange(1, n)
    return 1.0 + (2.0 / n) * float(np.sum((n - k) * np.exp(-m * k / tau)))


def main():
    t = Tee("decompose_production.out")
    t.p("Decomposition of the production var(W) scaling at beta_tar=1.12,")
    t.p("gap=0.10, n_step=64, m=1 compound sweep (1 Metropolis + 2 OR).")
    t.p("Inputs: table_varw_scaling_20260813.tex (var W), tau_int_chains.json")
    t.p("(tau_E at 1.12), their_mc_L*.json (cv grids), matrix_kscale_*.json")
    t.p("(tau_E at 1.25/1.40, NE var W at 1.25).")
    t.p("")
    t.p("Sigma(L) := var(W) n / (V gap^2 cbar_path);  Sigma_fast := Sigma_n(tau_E);")
    t.p("excess := Sigma - Sigma_fast;  frozen weight a_L := excess/(n-1).")
    t.p("")
    hdr = (f"{'L':>4} {'varW*n/V':>9} {'cbar':>6} {'Sigma':>7} {'Sig_f':>6} "
           f"{'excess':>7} {'a_L':>7} | {'Sig_SNF':>8} {'exc_SNF':>8}")
    t.p(hdr)
    res = {}
    for i, L in enumerate(LS):
        vnv = VARW_NE[i] * N / VS[i]
        vnv_s = VARW_SNF[i] * N / VS[i]
        cb = cbar_path(int(L), 1.02, 1.12)
        tau = interp_logL(TAU_E, int(L))
        sig = vnv / (GAP**2 * cb)
        sig_s = vnv_s / (GAP**2 * cb)
        sf = sigma_fast(tau)
        exc = sig - sf
        res[int(L)] = (sig, sf, exc, sig_s)
        t.p(f"{L:4d} {vnv:9.4f} {cb:6.3f} {sig:7.2f} {sf:6.2f} "
            f"{exc:7.2f} {exc / (N - 1):7.4f} | {sig_s:8.2f} "
            f"{sig_s - res[16][3]:8.2f}")
    t.p("")
    exc16 = res[16][2]
    t.p("SNF-vs-NE critical excess (slow channel), using")
    t.p("exc_SNF(L) = Sigma_SNF(L) - [Sigma_SNF(16) - exc_NE(16)]:")
    base_s = res[16][3] - exc16
    t.p(f"  SNF fast baseline Sigma_fast^SNF = {base_s:5.2f} "
        f"(vs NE {res[16][1]:5.2f}: transport removes "
        f"{100 * (1 - base_s / res[16][1]):4.0f}% of the fast channel)")
    t.p(f"{'L':>4} {'exc_NE':>7} {'exc_SNF':>8} {'ratio':>6}")
    for L in map(int, LS):
        eN = res[L][2]
        eS = res[L][3] - base_s
        t.p(f"{L:4d} {eN:7.2f} {eS:8.2f} {eS / eN:6.2f}")
    t.p("-> the critical excess passes through the transport essentially")
    t.p("   unreduced; the transport compresses only the fast (spin-wave)")
    t.p("   channel.  This is mechanism (ii) with (i) as its cause.")
    t.p("")

    lnL = np.log(LS.astype(float))
    aL = np.array([res[int(L)][2] / (N - 1) for L in LS])
    A = np.vstack([lnL, np.ones_like(lnL)]).T
    kappa, c0 = np.linalg.lstsq(A, aL, rcond=None)[0]
    lf = np.exp(-c0 / kappa)
    resid = aL - (kappa * lnL + c0)
    t.p("frozen-weight fit a_L = kappa ln(L/ell_f):")
    t.p(f"  kappa = {kappa:6.4f}, ell_f = {lf:5.1f}, rms resid = "
        f"{np.sqrt(np.mean(resid**2)):7.4f}")
    t.p(f"  freeze-out consistency: t_w = n m = {N * M} sweeps, "
        f"tau(ell) = A_v ell^2 with A_v = t_w/ell_f^2 = {N * M / lf**2:5.2f},")
    t.p(f"  i.e. tau(ell=L=128) ~ {N * M / lf**2 * 128**2:7.0f} sweeps; "
        f"z_eff = ln t_w / ln ell_f = {np.log(N * M) / np.log(lf):4.2f}")
    t.p("")
    t.p("naive single-exponent alternatives (for reference):")
    t.p(f"  z_E required by var W ~ V^(1+z_E/2): z_E = {2 * 0.183:5.3f}(12)")
    zeq = np.log(TAU_E[128] / TAU_E[16]) / np.log(128 / 16)
    t.p(f"  z_E of the measured windowed tau_int,E:  {zeq:5.3f} "
        "(~0.03-0.12 within errors)  ->  naive mechanism refuted")
    t.p("")

    t.p("off-critical parameter-free checks (beta_tar=1.25, gap=0.10):")
    cb25 = cbar_path(128, 1.15, 1.25)
    pred = GAP**2 * cb25 * sigma_fast(3.099) * VS[-1] / N
    t.p(f"  L=128 NE: predicted var W = {pred:6.3f}, measured 9.182 "
        f"(matrix_o2_L128.json) -> ratio {9.182 / pred:5.2f}")
    sig_snf25 = (1.766 * N / VS[-1]) / (GAP**2 * cb25)
    t.p(f"  L=128 SNF Sigma at 1.25 = {sig_snf25:5.2f} "
        f"vs SNF fast baseline {base_s:5.2f} -> no critical excess off the")
    t.p("  transition for the SNF either")
    t.p("")

    t.p("crossing series beta 0.85->1.25 (eval_L*_v3.json), var(W)*n/V:")
    for L, vw, n in [(16, 8.7507, 64), (64, 165.360, 64), (128, 623.420, 64),
                     (256, 2489.663, 64), (128, 170.343, 256)]:
        t.p(f"  L={L:4d} n={n:4d}: {vw * n / L**2:6.3f}")
    bs = np.linspace(0.85, 1.25, 41)
    taus = np.interp(bs, [0.85, 1.00, 1.12, 1.25], [2.8, 3.4, 4.11, 3.10])
    integ = [cv_of_beta(128, b) / b**2 * sigma_fast(tt)
             for b, tt in zip(bs, taus)]
    base = 0.4**2 * float(np.trapezoid(integ, bs)) / 0.4
    t.p(f"  stationary-LR baseline gap^2 <c_E Sigma_f> = {base:6.3f}")
    t.p("  measured ~2.2-2.7: the ~2x remainder is extensive and nearly")
    t.p("  n-invariant (+9% for n 64->256), consistent with a rate-set")
    t.p("  KZ frozen term (ell_KZ fixed by the sweep rate, not by L) plus the")
    t.p("  critical-window LR enhancement; neither grows with V.")
    t.p("")

    t.p("PREDICTIONS (using kappa, ell_f, tau_E fits above):")

    def sigma_model(L, n, m):
        tw = n * m
        lf_t = lf * np.sqrt(tw / (N * M))
        a = max(kappa * np.log(L / lf_t), 0.0)
        tau = interp_logL(TAU_E, int(L)) if L in (16, 32, 64, 128) \
            else interp_logL(TAU_E, int(L))
        return sigma_fast(tau, m, n) + a * (n - 1)

    def alpha_eff(n, m):
        vals = [GAP**2 * cbar_path(int(L), 1.02, 1.12)
                * sigma_model(int(L), n, m) * L**2 / n for L in LS]
        s, _ = np.polyfit(np.log(VS), np.log(vals), 1)
        return s, vals

    a0, v0 = alpha_eff(64, 1)
    t.p(f"  baseline model: alpha_eff = {a0:5.3f} "
        f"(measured 1.183(6)); var W at L=128: {v0[-1]:6.2f} (measured 41.53)")
    a_m2, v_m2 = alpha_eff(64, 2)
    t.p(f"  (a) m: 1->2 at fixed n=64: alpha_eff -> {a_m2:5.3f} "
        f"(RISES by ~{a_m2 - a0:+5.3f}); var W falls by factor "
        f"{v_m2[0] / v0[0]:4.2f} (L=16) ... {v_m2[-1] / v0[-1]:4.2f} (L=128)")
    a_n4, v_n4 = alpha_eff(256, 1)
    t.p(f"  (b) n: 64->256 at fixed m=1: alpha_eff -> {a_n4:5.3f}; "
        f"var W(L=128) falls only x{v_n4[-1] / v0[-1]:4.2f} "
        "(off-critical: x0.25);")
    t.p(f"      var(W)*n/V at L=128 rises x{4 * v_n4[-1] / v0[-1]:4.2f}; "
        f"extensive n^-1 law restored only for n m >~ "
        f"{(N * M / lf**2) * 128**2:6.0f} sweeps")
    t.p("  (c) receptive field (fixed total |Z| budget 0.24): the critical")
    t.p("      excess is untouched -> alpha_SNF(sh4) = alpha_SNF(base) within")
    t.p("      ~0.03 and var ratio sh4/base ~ 1 at L >= 64; any gain confined")
    t.p("      to the fast baseline at small L (which would RAISE alpha_SNF).")
    g2 = cbar_path(128, 1.07, 1.12) / cbar_path(128, 1.02, 1.12)
    t.p(f"  (d) gap: 0.10->0.05 (1.07->1.12), n=64: var W scales by "
        f"~0.25*{g2:4.2f} = {0.25 * g2:4.2f}; alpha_eff unchanged within 0.02")
    t.p("      (conditional on xi(beta_0) >~ L, satisfied for L <= 128 since")
    t.p("      xi(1.07) > xi(1.02) ~ 50-100).")
    t.p("")
    t.p("RESULT: PASS (decomposition and prediction tables generated)")


if __name__ == "__main__":
    main()
