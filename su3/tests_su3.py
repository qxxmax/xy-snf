r"""Correctness tests for the SU(3) PCM package (Part 1 of the brief).

Action normalization under test everywhere:
    S = -(beta/3) sum_{x,mu} Re Tr(U_x^dag U_{x+mu}).

Analytic limits used below, derived here so nothing is assumed:

Strong coupling.  Let t = Re Tr(U^dag V) on one bond, kappa = beta/3, and
<.>_0 the Haar average.  Character integrals for SU(3) (fund. irrep chi,
one singlet in 3x3x3, none in 3x3 or 3x3x3bar):
    <t^2>_0 = <|chi|^2 + Re chi^2>/2 ... explicitly
    t = (chi + chi*)/2:  <t^2>_0 = (2<|chi|^2> + <chi^2> + <chi*^2>)/4 = 1/2,
    <t^3>_0 = (<chi^3> + 3<chi^2 chi*> + 3<chi chi*^2> + <chi*^3>)/8
            = (1 + 0 + 0 + 1)/8 = 1/4,
    <t^4>_0 = (6<|chi|^4> + <chi^4> + <chi*^4> + 4<chi^3 chi*> + 4<chi chi*^3>)/16
            = (6*2 + 0)/16 = 3/4.
Single-bond expansion of <t> (2D: the first graph correction, a plaquette
loop, enters only at O(kappa^3), and the single-bond O(kappa^3) term
<t^4>/6 - <t^2>^2/2 = 3/24 - 1/8 = 0 vanishes):
    <t> = kappa <t^2> + (kappa^2/2) <t^3> + O(kappa^3)
        = kappa/2 + kappa^2/8 + O(kappa^3)
    E = <t>/3 = beta/18 + beta^2/216 + O(beta^3).

Weak coupling.  U_x = exp(i phi_x^a T^a) fluctuations, Tr T^aT^b = d^{ab}/2:
per bond Re Tr(U^dag U') ~ 3 - theta^2/4, theta^a = grad phi^a, so
S_quad = (beta/12) sum_bonds theta^2 : 8 free fields, equipartition with the
zero mode removed gives <theta_a^2>_bond = (3/beta)(1 - 1/V), hence
    E = 1 - (8/12)(3/beta)(1-1/V) + O(1/beta^2)
      = 1 - (2/beta)(1 - 1/V) + O(1/beta^2).

Run:  python -m su3.tests_su3 [--device cuda] [--quick]
"""
import argparse
import math
import time

import numpy as np
import torch

from su3.util import bootstrap, mem_report, save_json
from su3 import pcm3
from su3 import heatbath3 as hb
from su3 import su2_min

RESULTS = {}


def check(name, ok, detail):
    RESULTS[name] = {"pass": bool(ok), "detail": detail}
    print(f"[{'PASS' if ok else 'FAIL'}] {name}: {detail}", flush=True)
    return ok


# --------------------------------------------------------------------------- #
def test_haar(dev, gen, n=400_000):
    U = pcm3.haar_su3((n,), dev, gen)
    tr = torch.diagonal(U, dim1=-2, dim2=-1).sum(-1)
    dev_u, dev_d = pcm3.su3_deviation(U)
    ok = check("haar_in_su3", dev_u < 1e-12 and dev_d < 1e-12,
               f"unitarity dev {dev_u:.2e}, det dev {dev_d:.2e}")

    def moment(x, target, label):
        m = x.mean().item()
        s = x.std().item() / math.sqrt(x.numel())
        pull = abs(m - target) / s
        return m, s, pull, f"{label}: {m:.5f} +- {s:.5f} (target {target}, {pull:.1f} sigma)"

    stats = [moment(tr.real, 0.0, "<Re Tr U>"),
             moment(tr.imag, 0.0, "<Im Tr U>"),
             moment((tr.conj() * tr).real, 1.0, "<|Tr U|^2>"),
             moment((tr * tr).real, 0.0, "<Re (Tr U)^2>"),
             moment((tr * tr).imag, 0.0, "<Im (Tr U)^2>"),
             moment((tr ** 3).real, 1.0, "<Re (Tr U)^3>"),
             moment((tr ** 3).imag, 0.0, "<Im (Tr U)^3>")]
    worst = max(s[2] for s in stats)
    ok &= check("haar_moments", worst < 6.0,
                "; ".join(s[3] for s in stats))

    # negative control: unfixed QR must fail these moments badly
    Ubad = pcm3.haar_u3_nophasefix((n // 4,), dev, gen)
    trb = torch.diagonal(Ubad, dim1=-2, dim2=-1).sum(-1)
    m = trb.real.mean().item()
    s = trb.real.std().item() / math.sqrt(trb.numel())
    ok &= check("haar_phasefix_matters", abs(m) / s > 10.0,
                f"no-phase-fix <Re Tr U> = {m:.4f} +- {s:.4f} "
                f"({abs(m)/s:.0f} sigma from 0: correctly detected as non-Haar)")
    return ok


def test_project(dev, gen, n=20_000):
    z = torch.complex(torch.randn(n, 3, 3, dtype=torch.float64, device=dev, generator=gen),
                      torch.randn(n, 3, 3, dtype=torch.float64, device=dev, generator=gen))
    P = pcm3.project_su3(z)
    du, dd = pcm3.su3_deviation(P)
    P2 = pcm3.project_su3(P)
    idem = (P2 - P).abs().max().item()
    return check("project_su3", du < 1e-12 and dd < 1e-12 and idem < 1e-12,
                 f"U^H U dev {du:.2e}, det dev {dd:.2e}, reprojection dev {idem:.2e}")


# --------------------------------------------------------------------------- #
def _site_hb_iter(U, Sig, beta, gen, n_iter, use_or=False):
    mask = torch.ones(U.shape[0], dtype=torch.bool, device=U.device)
    for _ in range(n_iter):
        for (i, j) in hb.SUBGROUPS:
            hb._hb_subgroup(U, Sig, beta, i, j, mask, gen)
        if use_or:
            for (i, j) in hb.SUBGROUPS:
                hb._or_subgroup(U, Sig, i, j, mask)
    return U


def _site_metro_iter(U, Sig, beta, gen, n_iter, eps):
    mask = torch.ones(U.shape[0], dtype=torch.bool, device=U.device)
    for _ in range(n_iter):
        for (i, j) in hb.SUBGROUPS:
            w00, w01, w10, w11 = hb._block_w(Sig, U, i, j)
            th = eps * (2.0 * torch.rand(w00.shape, dtype=torch.float64,
                                         device=U.device, generator=gen) - 1.0)
            nd = hb._rand_unit3(w00.shape, U.device, gen)
            c, s = torch.cos(th), torch.sin(th)
            a00 = torch.complex(c, s * nd[..., 2])
            a01 = torch.complex(s * nd[..., 1], s * nd[..., 0])
            a10 = torch.complex(-s * nd[..., 1], s * nd[..., 0])
            a11 = torch.complex(c, -s * nd[..., 2])
            dre = ((a00.conj() - 1.0) * w00 + a01.conj() * w01
                   + a10.conj() * w10 + (a11.conj() - 1.0) * w11).real
            r = torch.rand(w00.shape, dtype=torch.float64, device=U.device, generator=gen)
            acc = r < torch.exp(torch.clamp((beta / 3.0) * dre, max=0.0))
            one, zero = torch.ones_like(a00), torch.zeros_like(a01)
            a00 = torch.where(acc, a00, one)
            a01 = torch.where(acc, a01, zero)
            a10 = torch.where(acc, a10, zero)
            a11 = torch.where(acc, a11, one)
            hb._apply_su2_left(U, i, j, a00, a01, a10, a11, mask)
    return U


def _s_of(U, Sig):
    return (U.conj() * Sig).real.sum(dim=(-2, -1)) / 3.0   # (1/3) Re Tr(U^dag Sigma)


def test_single_site(dev, gen, quick=False):
    """Detailed-balance / invariance test on one site with frozen neighbours.

    The stationary density of the site update must be the exact one-site
    weight p(U) dU propto exp(beta * s(U)) dU_Haar, s = (1/3)ReTr(U^dag Sigma).
    Compare long-run histograms of s from the sampler chains against the
    exact weight evaluated by Haar importance sampling (chunked, with
    jackknife errors and reported effective sample size).
    """
    nbrs = pcm3.haar_su3((4,), dev, gen)
    Sig = nbrs.sum(0)                     # frozen staple: sum of 4 random SU(3)
    B = 4096 if quick else 8192
    reps = 4 if quick else 8
    n_ref = 2_000_000 if quick else 4_000_000
    chunk = 500_000
    all_ok = True

    for beta, kernel, n_iter in ((0.35, "hb", 250), (0.9, "hb+or", 250),
                                 (5.0, "hb_vs_metro", 300)):
        # sampler-side independent draws: final state of B chains, reps times
        s_mc, s_mc2 = [], []
        for rep in range(reps):
            U = pcm3.haar_su3((B,), dev, gen)
            if kernel == "hb":
                U = _site_hb_iter(U, Sig, beta, gen, n_iter)
            elif kernel == "hb+or":
                U = _site_hb_iter(U, Sig, beta, gen, n_iter, use_or=True)
            else:
                U = _site_hb_iter(U, Sig, beta, gen, n_iter)
            s_mc.append(_s_of(U, Sig).cpu().numpy())
            if kernel == "hb_vs_metro":
                U2 = pcm3.haar_su3((B,), dev, gen)
                U2 = _site_metro_iter(U2, Sig, beta, gen, 6 * n_iter, eps=0.25)
                s_mc2.append(_s_of(U2, Sig).cpu().numpy())
        s_mc = np.concatenate(s_mc)
        lo = float(s_mc.min())
        hi = float(s_mc.max())
        pad = 0.05 * (hi - lo)
        edges = np.linspace(lo - pad, hi + pad, 27)

        if kernel == "hb_vs_metro":
            s2 = np.concatenate(s_mc2)
            h1, _ = np.histogram(s_mc, edges)
            h2, _ = np.histogram(s2, edges)
            p1, p2 = h1 / len(s_mc), h2 / len(s2)
            v1 = p1 * (1 - p1) / len(s_mc)
            v2 = p2 * (1 - p2) / len(s2)
            use = (h1 + h2) > 40
            chi2 = float((((p1 - p2) ** 2)[use] / (v1 + v2)[use]).sum())
            dof = int(use.sum())
            dm = s_mc.mean() - s2.mean()
            sd = math.sqrt(s_mc.var() / len(s_mc) + s2.var() / len(s2))
            ok = chi2 / dof < 2.0 and abs(dm) < 6 * sd
            all_ok &= check(f"site_invariance_beta{beta}_{kernel}", ok,
                            f"HB vs independent Metropolis: chi2/dof = "
                            f"{chi2:.1f}/{dof}, <s> diff {dm:.5f} +- {sd:.5f}")
            continue

        # exact reference by chunked Haar importance sampling; the weights of
        # all chunks share one scale via the exact bound
        # max_U (1/3)ReTr(U^dag Sigma) = (1/3) sum_i sigma_i(Sigma)  (polar decomp.)
        s_max = float(torch.linalg.svdvals(Sig).sum().item()) / 3.0
        nch = n_ref // chunk
        hists = np.zeros((nch, len(edges) - 1))
        wsum = np.zeros(nch)
        w2sum = np.zeros(nch)
        wssum = np.zeros(nch)
        for c in range(nch):
            Ur = pcm3.haar_su3((chunk,), dev, gen)
            sr = _s_of(Ur, Sig)
            w = torch.exp(beta * (sr - s_max))
            sr_np = sr.cpu().numpy()
            w_np = w.cpu().numpy()
            hists[c], _ = np.histogram(sr_np, edges, weights=w_np)
            wsum[c] = w_np.sum()
            w2sum[c] = (w_np ** 2).sum()
            wssum[c] = (w_np * sr_np).sum()
        p_ref = hists.sum(0) / hists.sum()
        p_jk = np.array([(hists.sum(0) - hists[c]) / (hists.sum() - hists[c].sum())
                         for c in range(nch)])
        p_err = np.sqrt((nch - 1) / nch * ((p_jk - p_jk.mean(0)) ** 2).sum(0))
        ess = wsum.sum() ** 2 / w2sum.sum()
        s_ref = wssum.sum() / wsum.sum()
        s_ref_jk = np.array([(wssum.sum() - wssum[c]) / (wsum.sum() - wsum[c])
                             for c in range(nch)])
        s_ref_err = math.sqrt((nch - 1) / nch * ((s_ref_jk - s_ref_jk.mean()) ** 2).sum())

        h_mc, _ = np.histogram(s_mc, edges)
        p_mc = h_mc / len(s_mc)
        v_mc = p_mc * (1 - p_mc) / len(s_mc)
        use = (h_mc > 25) & (p_ref * len(s_mc) > 25)
        chi2 = float((((p_mc - p_ref) ** 2)[use] / (v_mc + p_err ** 2)[use]).sum())
        dof = int(use.sum())
        dm = s_mc.mean() - s_ref
        sd = math.sqrt(s_mc.var() / len(s_mc) + s_ref_err ** 2)
        ok = (chi2 / dof < 2.0) and abs(dm) < 6 * sd and ess > 5e4
        all_ok &= check(f"site_invariance_beta{beta}_{kernel}", ok,
                        f"chi2/dof = {chi2:.1f}/{dof} vs exact weight "
                        f"(ESS {ess:.0f}); <s>: chain {s_mc.mean():.5f} vs "
                        f"exact {s_ref:.5f} +- {s_ref_err:.5f} ({abs(dm)/sd:.1f} sigma)")
    return all_ok


# --------------------------------------------------------------------------- #
def test_or_exact(dev, gen):
    B, L, beta = 8, 16, 4.0
    U, masks = hb.thermalize(B, L, beta, dev, gen, n_therm=150)
    S0 = hb.action(U, beta)
    for _ in range(5):
        U = hb.cm_overrelax_sweep(U, masks)
    S1 = hb.action(U, beta)
    rel = ((S1 - S0).abs() / S0.abs()).max().item()
    ok = check("or_action_conserved", rel < 1e-12,
               f"max relative action change over 5 OR sweeps: {rel:.2e}")

    # single masked (color, subgroup) OR step must be an involution
    V = U.clone()
    Sig = hb.staple(V)
    hb._or_subgroup(V, Sig, 0, 1, masks[0])
    Sig = hb.staple(V)      # same staple values at color-0 sites (untouched)
    hb._or_subgroup(V, Sig, 0, 1, masks[0])
    d = (V - U).abs().max().item()
    ok &= check("or_involution", d < 1e-12, f"||T(T(U)) - U||_inf = {d:.2e}")

    du, dd = pcm3.su3_deviation(U)
    ok &= check("or_stays_su3", du < 1e-11 and dd < 1e-11,
                f"unitarity dev {du:.2e}, det dev {dd:.2e}")
    return ok


def _run_E(dev, gen, L, B, beta, n_therm, n_meas, n_or=1, start="hot"):
    U, masks = hb.thermalize(B, L, beta, dev, gen, n_therm=n_therm, n_or=n_or,
                             start=start, beta_start=min(0.5, beta))
    es = []
    for k in range(n_meas):
        U, _ = hb.sweep(U, beta, masks, gen, n_or=n_or)
        es.append(pcm3.measure(U)["e"])
    es = np.stack(es)                     # (n_meas, B)
    chain_means = es.mean(0)
    return float(chain_means.mean()), float(chain_means.std(ddof=1) / math.sqrt(B))


def test_strong_coupling(dev, gen, quick=False):
    ok = True
    rows = []
    for beta in (0.15, 0.30, 0.45):
        E, err = _run_E(dev, gen, L=8, B=128 if quick else 192, beta=beta,
                        n_therm=200 if quick else 400,
                        n_meas=300 if quick else 600)
        pred = beta / 18.0 + beta ** 2 / 216.0
        tol = 5 * err + 0.05 * beta ** 3
        rows.append(f"beta={beta}: E={E:.6f} +- {err:.6f}, "
                    f"pred(2 orders)={pred:.6f}, diff={E-pred:+.2e} (tol {tol:.1e})")
        ok &= abs(E - pred) < tol
    return check("strong_coupling_E", ok, " | ".join(rows))


def test_weak_coupling(dev, gen, quick=False):
    L, V = 16, 256
    out = {}
    for beta in (12.0, 24.0):
        E, err = _run_E(dev, gen, L=L, B=64 if quick else 96, beta=beta,
                        n_therm=300 if quick else 600,
                        n_meas=600 if quick else 1200, start="cold")
        pred = 1.0 - (2.0 / beta) * (1.0 - 1.0 / V)
        out[beta] = (E, err, E - pred)
    r12, r24 = out[12.0][2], out[24.0][2]
    e12, e24 = out[12.0][1], out[24.0][1]
    msg = (f"beta=12: E={out[12.0][0]:.6f}+-{e12:.6f}, resid={r12:+.2e}; "
           f"beta=24: E={out[24.0][0]:.6f}+-{e24:.6f}, resid={r24:+.2e}")
    ok = abs(r12) < 6.0 / 12 ** 2 and abs(r24) < 6.0 / 24 ** 2
    if abs(r12) > 5 * e12 and abs(r24) > 5 * e24 and r24 != 0:
        ratio = r12 / r24
        msg += f"; resid ratio {ratio:.2f} (expect ~4 if next order is 1/beta^2)"
        ok &= 2.0 < ratio < 8.0
    else:
        msg += "; residuals not both >5 sigma, ratio test skipped"
    return check("weak_coupling_E", ok, msg)


def test_hb_vs_metropolis(dev, gen, quick=False):
    L, B, beta = 8, 128 if quick else 192, 3.0
    E1, s1 = _run_E(dev, gen, L, B, beta, n_therm=300, n_meas=400 if quick else 800)
    U = pcm3.random_config(B, L, dev, gen)
    masks = hb.bool_masks(L, L, dev)
    for _ in range(1500 if quick else 3000):
        U, acc = hb.metropolis_sweep(U, beta, masks, gen, eps=0.5)
    es = []
    for k in range(1200 if quick else 2400):
        U, acc = hb.metropolis_sweep(U, beta, masks, gen, eps=0.5)
        es.append(pcm3.measure(U)["e"])
    es = np.stack(es)
    E2 = float(es.mean(0).mean())
    s2 = float(es.mean(0).std(ddof=1) / math.sqrt(B))
    d = abs(E1 - E2) / math.sqrt(s1 ** 2 + s2 ** 2)
    return check("hb_vs_metropolis_E", d < 6.0,
                 f"beta=3: HB+OR E={E1:.6f}+-{s1:.6f}, "
                 f"Metropolis E={E2:.6f}+-{s2:.6f} (acc {acc:.2f}), pull {d:.1f}")


def test_su2_min(dev, gen, quick=False):
    ok = True
    # strong coupling: E = beta/4 + O(beta^3)  (<chi^2>_SU(2) = 1, <chi^3> = 0)
    gen2 = gen
    B, L = 128, 12
    for beta, pred, tol3 in ((0.3, 0.3 / 4, 0.05 * 0.3 ** 3),):
        U, masks = su2_min.su2_thermalize(B, L, beta, dev, gen2, n_therm=300)
        es = []
        for _ in range(400):
            U, _ = su2_min.su2_heatbath_sweep(U, beta, masks, gen2)
            es.append(su2_min.su2_energy(U).cpu().numpy())
        es = np.stack(es).mean(0)
        E, err = float(es.mean()), float(es.std(ddof=1) / math.sqrt(B))
        ok &= abs(E - pred) < 5 * err + tol3
        detail_s = f"beta={beta}: E={E:.5f}+-{err:.5f} vs {pred:.5f}"
    # weak coupling: E = 1 - 3(1-1/V)/(4 beta)
    beta, V = 8.0, L * L
    U, masks = su2_min.su2_thermalize(B, L, beta, dev, gen2, n_therm=400)
    es = []
    for _ in range(600):
        U, _ = su2_min.su2_heatbath_sweep(U, beta, masks, gen2)
        U = su2_min.su2_overrelax_sweep(U, masks)
        es.append(su2_min.su2_energy(U).cpu().numpy())
    es = np.stack(es).mean(0)
    E, err = float(es.mean()), float(es.std(ddof=1) / math.sqrt(B))
    pred = 1.0 - 3.0 * (1 - 1.0 / V) / (4 * beta)
    ok &= abs(E - pred) < 5 * err + 0.5 / beta ** 2
    return check("su2_min_sanity", ok,
                 detail_s + f" | beta={beta}: E={E:.5f}+-{err:.5f} vs {pred:.5f}(+O(1/b^2))")


# --------------------------------------------------------------------------- #
def main():
    bootstrap()
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--seed", type=int, default=20260812)
    args = ap.parse_args()

    if args.device.startswith("cuda"):
        from snf_xy.vram_gate import wait_for_vram
        wait_for_vram(min_free_mib=6000, poll_s=60)
    dev = args.device if torch.cuda.is_available() else "cpu"
    gen = torch.Generator(device=dev)
    gen.manual_seed(args.seed)
    print(f"device={dev} quick={args.quick}", flush=True)

    t0 = time.time()
    oks = []
    oks.append(test_haar(dev, gen))
    oks.append(test_project(dev, gen))
    oks.append(test_single_site(dev, gen, quick=args.quick))
    oks.append(test_or_exact(dev, gen))
    oks.append(test_strong_coupling(dev, gen, quick=args.quick))
    oks.append(test_weak_coupling(dev, gen, quick=args.quick))
    oks.append(test_hb_vs_metropolis(dev, gen, quick=args.quick))
    oks.append(test_su2_min(dev, gen, quick=args.quick))

    rep = mem_report("tests_su3")
    n_pass = sum(RESULTS[k]["pass"] for k in RESULTS)
    print(f"\n{n_pass}/{len(RESULTS)} checks passed in {time.time()-t0:.0f}s", flush=True)
    save_json(f"tests_su3{'_quick' if args.quick else ''}.json",
              {"results": RESULTS, "mem": rep,
               "elapsed_s": round(time.time() - t0, 1)})
    if not all(oks):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
