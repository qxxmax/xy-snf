#!/usr/bin/env python3
"""Multi-channel eta consistency analysis at beta=1.12 (CPU-only).

Channels, all from the SAME stored SNF configurations
(configs_eta_v2 for L=16,32,48,96; configs_eta for L=64,128):

  1. |m| FSS        : <|m|> = A L^{-eta/2} (ln L)^c        (from eta_refit_v2)
  2. chi FSS        : chi   = A L^{2-eta} (ln L)^{2c}
  3. G(r) direct    : G(r) ~ r^{-eta} + (L-r)^{-eta} per L  (amplitude-free FSS
                      bypass; one independent eta per volume)
  4. helicity       : Upsilon(L) + Weber-Minnhagen fit -> Upsilon_inf;
                      eta_sw = T / (2 pi Upsilon_inf) (spin-wave relation;
                      Kosterlitz-Nelson => 1/4 iff beta=beta_BKT)
  5. local slopes   : eta_pair = -2 ln(m_j/m_i)/ln(L_j/L_i) (amplitude-free)

Also: PSIS Pareto-khat tail diagnostic of the importance weights per L.

Outputs eta_channels.json + figures_prd/fig_eta_channels.(pdf|png).
"""
import glob
import json
import math
import os

import numpy as np
from scipy.optimize import curve_fit

BETA = 1.12
T = 1.0 / BETA
V2_DIR = 'configs_eta_v2'
V1_DIR = 'configs_eta'
LS = [16, 32, 48, 64, 96, 128]
NB = 64          # jackknife superblocks
OUT = 'eta_channels.json'


def file_list(L):
    v2 = sorted(glob.glob(os.path.join(V2_DIR, f'L{L}_snf_b{BETA:.2f}_c*.npz')))
    if v2:
        return v2, 'v2'
    return [os.path.join(V1_DIR, f'L{L}_snf_b{BETA:.2f}.npz')], 'v1'


def all_W(files):
    Ws = []
    for p in files:
        with np.load(p) as d:
            Ws.append(np.asarray(d['W']))
    return np.concatenate(Ws)


def psis_khat(logw, tail_frac=0.2):
    """Pareto k-hat of the importance-ratio tail (Vehtari et al.; Zhang &
    Stephens 2009 posterior-mean fit, following the arviz implementation).
    khat < 0.5: safe; 0.5-0.7: usable; > 0.7: unreliable tail."""
    x = np.sort(np.exp(logw - logw.max()))
    n_tail = max(int(len(x) * tail_frac), 25)
    y = x[-n_tail:] - x[-n_tail - 1]
    y = np.sort(y[y > 0])
    n = len(y)
    m = 30 + int(math.sqrt(n))
    b = 1 - np.sqrt(m / (np.arange(1, m + 1) - 0.5))
    b /= 3.0 * y[int(n / 4 + 0.5) - 1]
    b += 1.0 / y[-1]
    k = np.log1p(-b[:, None] * y).mean(axis=1)   # xi_hat(b)
    ll = n * (np.log(-(b / k)) - k - 1)          # profile log-likelihood
    w = np.exp(ll - ll.max())
    w /= w.sum()
    b_post = float(np.sum(b * w))
    k_post = float(np.log1p(-b_post * y).mean())
    return (n * k_post + 0.5 * 10) / (n + 10)   # weak prior toward 0.5


class Accum:
    """Streaming per-superblock accumulator for helicity and G(r)."""

    def __init__(self, L, n_total, shift):
        self.L = L
        self.shift = shift          # global max of logw
        self.bs = n_total // NB
        self.n_used = self.bs * NB
        self.sw = np.zeros(NB)
        self.swA = np.zeros(NB)     # helicity: sum_links cos(dtheta_x)
        self.swB2 = np.zeros(NB)    # helicity: (sum_links sin(dtheta_x))^2
        self.swS = np.zeros((NB, L, L))   # weighted power spectrum accumulator
        self.i = 0

    def add(self, th_f16, W):
        n = len(W)
        th = th_f16.astype(np.float32)
        lw = -np.asarray(W) - self.shift
        w = np.exp(lw)
        d = th - np.roll(th, -1, axis=1)
        A = np.cos(d).sum(axis=(1, 2))
        B = np.sin(d).sum(axis=(1, 2))
        import scipy.fft as sfft
        F = sfft.fft2(np.exp(1j * th).astype(np.complex64))  # stays complex64
        P = np.abs(F)                      # float32, single temp
        np.multiply(P, P, out=P)
        P /= (self.L * self.L)
        del F
        g = np.arange(self.i, self.i + n)
        keep = g < self.n_used
        bidx = g[keep] // self.bs
        wk, Ak, Bk, Pk = w[keep], A[keep], B[keep], P[keep]
        for b in np.unique(bidx):
            sel = bidx == b
            self.sw[b] += wk[sel].sum()
            self.swA[b] += (wk[sel] * Ak[sel]).sum()
            self.swB2[b] += (wk[sel] * Bk[sel] ** 2).sum()
            self.swS[b] += (wk[sel, None, None] * Pk[sel]).sum(0)
        self.i += n


def helicity_from_acc(acc):
    L = acc.L
    V = L * L

    def ups(sel):
        sw = acc.sw[sel].sum()
        mA = acc.swA[sel].sum() / sw
        mB2 = acc.swB2[sel].sum() / sw
        return (mA - BETA * mB2) / V

    full = ups(np.arange(NB) >= 0)
    jk = np.array([ups(np.arange(NB) != k) for k in range(NB)])
    err = math.sqrt((NB - 1) * np.var(jk))
    return float(full), float(err)


def gr_from_acc(acc):
    """Radially binned G(r) with jackknife errors from the block spectra,
    plus the large-distance ratio estimator eta_eff from G(L/4)/G(L/2)."""
    from scipy.optimize import brentq
    L = acc.L
    x = np.minimum(np.arange(L), L - np.arange(L))
    R = np.sqrt(x[:, None] ** 2 + x[None, :] ** 2)
    rbins = np.arange(1, L // 2 + 1)
    masks = [(R >= r - 0.5) & (R < r + 0.5) for r in rbins]

    def gr(sel):
        S = acc.swS[sel].sum(0) / acc.sw[sel].sum()
        G2 = np.fft.ifft2(S).real
        return np.array([G2[m].mean() for m in masks])

    def eta_ratio(G):
        """Solve [4^e + (4/3)^e] / (2*2^e) = G(L/4)/G(L/2) for e (two-image
        periodic power law evaluated at r=L/4 and r=L/2; large-r only, so
        short-distance lattice corrections drop out)."""
        ratio = G[L // 4 - 1] / G[L // 2 - 1]
        f = lambda e: (4.0 ** e + (4.0 / 3.0) ** e) / (2.0 * 2.0 ** e) - ratio
        try:
            return brentq(f, 1e-4, 2.0)
        except ValueError:
            return float('nan')

    full = gr(np.arange(NB) >= 0)
    jk = np.stack([gr(np.arange(NB) != k) for k in range(NB)])
    err = np.sqrt((NB - 1) * jk.var(axis=0))
    e_full = eta_ratio(full)
    e_jk = np.array([eta_ratio(j) for j in jk])
    e_err = float(np.sqrt((NB - 1) * np.nanvar(e_jk)))

    # ---- torus spin-wave fit: ln G(r) = c0 - 2*pi*eta * dGC(r) ----
    # dGC = G_C(0) - G_C(r) with G_C the massless lattice propagator on the
    # LxL torus (zero mode removed).  This is the CORRECT finite-volume form
    # (reduces to r^-eta as L->inf), so the whole r range is usable, unlike
    # the two-image power-law approximation.
    kx = 2 * np.pi * np.arange(L) / L
    ek = 4 - 2 * np.cos(kx)[:, None] - 2 * np.cos(kx)[None, :]
    ek[0, 0] = 1.0
    inv = 1.0 / ek
    inv[0, 0] = 0.0
    gc = np.fft.ifft2(inv).real
    dgc = np.array([(gc[0, 0] - gc[m].mean()) for m in masks])

    def eta_sw_fit(G, rmin=3):
        sel = (rbins >= rmin) & (G > 0)
        X = np.vstack([np.ones(sel.sum()), -2 * np.pi * dgc[sel]]).T
        yv = np.log(G[sel])
        coef, *_ = np.linalg.lstsq(X, yv, rcond=None)
        return coef[1], sel

    e_sw_full, sel = eta_sw_fit(full)
    e_sw_jk = np.array([eta_sw_fit(j)[0] for j in jk])
    e_sw_err = float(np.sqrt((NB - 1) * e_sw_jk.var()))
    # goodness of fit in sigma units (diagonal errors)
    coef_full = np.linalg.lstsq(
        np.vstack([np.ones(sel.sum()), -2 * np.pi * dgc[sel]]).T,
        np.log(full[sel]), rcond=None)[0]
    resid = np.log(full[sel]) - (coef_full[0] - 2 * np.pi * coef_full[1] * dgc[sel])
    resid_sig = resid / (err[sel] / full[sel])
    chi2_dof = float((resid_sig ** 2).sum() / max(sel.sum() - 2, 1))
    return (rbins, full, err, float(e_full), e_err,
            float(e_sw_full), e_sw_err, chi2_dof)


def fit_gr(L, r, G, Ge):
    """ln G = lnA + ln(r^-eta + (L-r)^-eta), window 3 <= r <= L/3."""
    m = (r >= 3) & (r <= L / 3) & (G > 0)
    if m.sum() < 4:
        return None

    def f(rr, lnA, eta):
        return lnA + np.log(rr ** (-eta) + (L - rr) ** (-eta))

    p, cov = curve_fit(f, r[m].astype(float), np.log(G[m]),
                       sigma=Ge[m] / G[m], p0=[0.0, 0.25], absolute_sigma=True)
    resid = (np.log(G[m]) - f(r[m], *p)) / (Ge[m] / G[m])
    dof = m.sum() - 2
    return {'eta': float(p[1]), 'eta_err': float(math.sqrt(cov[1, 1])),
            'chi2_dof': float((resid ** 2).sum() / dof), 'n_pts': int(m.sum()),
            'window': [3, int(L / 3)]}


def main():
    refit = json.load(open('eta_refit_v2.json'))
    rec = {int(k): v for k, v in refit['data'].items()}

    res = {'beta': BETA, 'channels': {}}
    per_L = {}
    for L in LS:
        files, src = file_list(L)
        W = all_W(files)
        shift = (-W).max()
        khat = psis_khat(-W)
        acc = Accum(L, len(W), shift)
        step = max(128, 1024 * 4096 // (L * L))   # keep FFT batch memory flat
        for p in files:
            with np.load(p) as d:
                th = d['theta_f16']
                Wp = d['W']
                for s in range(0, len(Wp), step):
                    acc.add(th[s:s + step], Wp[s:s + step])
                del th
        ups, ups_e = helicity_from_acc(acc)
        (r, G, Ge, e_ratio, e_ratio_err,
         e_swfit, e_swfit_err, gr_chi2) = gr_from_acc(acc)
        per_L[L] = {'src': src, 'N': int(len(W)), 'khat': float(khat),
                    'upsilon': ups, 'upsilon_err': ups_e,
                    'eta_sw_L': float(T / (2 * math.pi * ups)),
                    'eta_ratio': e_ratio, 'eta_ratio_err': e_ratio_err,
                    'eta_grsw': e_swfit, 'eta_grsw_err': e_swfit_err,
                    'eta_grsw_chi2dof': gr_chi2,
                    'gr': {'r': r.tolist(), 'G': G.tolist(), 'Gerr': Ge.tolist()}}
        print(f'L={L:>3} [{src}] khat={khat:+.3f}  '
              f'Upsilon={ups:.5f}+/-{ups_e:.5f}  eta_sw(L)={T/(2*math.pi*ups):.4f}  '
              f'eta_grsw={e_swfit:.4f}+/-{e_swfit_err:.4f} '
              f'(chi2/dof={gr_chi2:.1f})', flush=True)

    # ---- Weber-Minnhagen: Upsilon(L) = U_inf * (1 + 1/(2 ln L + C)) ----
    Ls = np.array(LS, float)
    U = np.array([per_L[L]['upsilon'] for L in LS])
    Ue = np.array([per_L[L]['upsilon_err'] for L in LS])

    def wm(L, Uinf, C):
        return Uinf * (1 + 1.0 / (2 * np.log(L) + C))

    p, cov = curve_fit(wm, Ls, U, sigma=Ue, p0=[0.56, 0.0], absolute_sigma=True)
    Uinf, C = p
    Uinf_e = math.sqrt(cov[0, 0])
    resid = (U - wm(Ls, *p)) / Ue
    wm_chi2 = float((resid ** 2).sum() / (len(Ls) - 2))
    eta_sw = T / (2 * math.pi * Uinf)
    eta_sw_e = eta_sw * Uinf_e / Uinf
    kn_ratio = Uinf / (2 * T / math.pi)
    res['channels']['helicity'] = {
        'Upsilon_inf': float(Uinf), 'Upsilon_inf_err': float(Uinf_e),
        'C': float(C), 'chi2_dof': wm_chi2,
        'eta_sw': float(eta_sw), 'eta_sw_err': float(eta_sw_e),
        'KN_ratio': float(kn_ratio),
        'universal_2T_over_pi': float(2 * T / math.pi)}
    print(f'\n[helicity] Upsilon_inf={Uinf:.5f}+/-{Uinf_e:.5f} (chi2/dof={wm_chi2:.2f})  '
          f'KN ratio={kn_ratio:.4f}  eta_sw={eta_sw:.4f}+/-{eta_sw_e:.4f}', flush=True)

    # ---- chi-channel FSS: ln chi = lnA + (2-eta) lnL + 2c lnlnL ----
    chi = np.array([rec[L]['chi'] for L in LS])
    chie = np.array([rec[L]['chi_err'] for L in LS])
    lnL = np.log(Ls); lnlnL = np.log(lnL)
    y = np.log(chi); wgt = (chi / chie) ** 2
    X = np.vstack([np.ones_like(lnL), lnL, lnlnL]).T
    Wm = np.diag(wgt)
    covX = np.linalg.inv(X.T @ Wm @ X)
    coef = covX @ (X.T @ Wm @ y)
    eta_chi = 2 - coef[1]
    eta_chi_e = math.sqrt(covX[1, 1])
    resid = (y - X @ coef) * np.sqrt(wgt)
    res['channels']['chi_fss'] = {
        'eta': float(eta_chi), 'eta_err': float(eta_chi_e),
        'c2': float(coef[2]), 'chi2_dof': float((resid ** 2).sum() / (len(Ls) - 3))}
    print(f'[chi FSS] eta={eta_chi:.4f}+/-{eta_chi_e:.4f}  2c={coef[2]:.3f}  '
          f'chi2/dof={(resid**2).sum()/(len(Ls)-3):.2f}', flush=True)

    # ---- local slopes from |m| ----
    mags = np.array([rec[L]['mag'] for L in LS])
    mage = np.array([rec[L]['mag_err'] for L in LS])
    pairs = []
    for i in range(len(LS) - 1):
        dlnL = math.log(LS[i + 1] / LS[i])
        eta_p = -2 * math.log(mags[i + 1] / mags[i]) / dlnL
        err = 2 / dlnL * math.sqrt((mage[i] / mags[i]) ** 2
                                   + (mage[i + 1] / mags[i + 1]) ** 2)
        pairs.append({'L1': LS[i], 'L2': LS[i + 1],
                      'eta': float(eta_p), 'err': float(err)})
    res['channels']['local_slopes'] = pairs
    print('[local slopes] ' + '  '.join(
        f"{p['L1']}-{p['L2']}: {p['eta']:.4f}({p['err']:.4f})" for p in pairs))

    # ---- G(r) channel summary: torus spin-wave fit per volume ----
    gs = [(per_L[L]['eta_grsw'], per_L[L]['eta_grsw_err'])
          for L in LS if L >= 32 and np.isfinite(per_L[L]['eta_grsw'])]
    wg = np.array([1 / max(e, 1e-6) ** 2 for _, e in gs])
    ge = np.array([g for g, _ in gs])
    eta_gr = float(np.sum(wg * ge) / wg.sum())
    eta_gr_e = float(1 / math.sqrt(wg.sum()))
    scatter = float(np.sqrt(np.sum(wg * (ge - eta_gr) ** 2) / wg.sum()))
    res['channels']['gr_spinwave'] = {
        'eta': eta_gr, 'eta_err_stat': eta_gr_e, 'eta_scatter': scatter,
        'per_L': {str(L): {'eta': per_L[L]['eta_grsw'],
                           'err': per_L[L]['eta_grsw_err'],
                           'chi2_dof': per_L[L]['eta_grsw_chi2dof'],
                           'eta_two_image_ratio': per_L[L]['eta_ratio']}
                  for L in LS}}
    print(f'[G(r) spin-wave, L>=32] eta={eta_gr:.4f}+/-{eta_gr_e:.4f} '
          f'(per-L scatter {scatter:.4f})')

    # ---- m FSS from refit ----
    f = refit['fits']['all6']['free']
    b = refit['fits']['all6']['bootstrap']
    res['channels']['m_fss'] = {'eta': f['eta'], 'eta_err_boot': b['eta_std'],
                                'chi2_dof': f['chi2_dof']}
    res['per_L'] = {str(L): {k: v for k, v in per_L[L].items() if k != 'gr'}
                    for L in LS}
    res['gr_data'] = {str(L): per_L[L]['gr'] for L in LS}
    json.dump(res, open(OUT, 'w'), indent=2)
    print('saved ->', OUT)

    # ---- figure: (a) G(r) with fits, (b) Upsilon(L)+WM fit, (c) eta summary ----
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 3, figsize=(9.6, 3.0))
    ax = axes[0]
    for L in [32, 64, 96, 128]:
        d = per_L[L]['gr']
        r = np.array(d['r']); G = np.array(d['G']); Ge = np.array(d['Gerr'])
        m = (r <= L / 2)
        ax.errorbar(r[m], G[m], yerr=Ge[m], fmt='o', ms=2.5, lw=0.8,
                    label=f'$L={L}$')
    rr = np.linspace(3, 64, 100)
    ax.plot(rr, 0.95 * rr ** -0.25, '--', color='0.4', lw=1,
            label=r'$\propto r^{-1/4}$')
    ax.set_xscale('log'); ax.set_yscale('log')
    ax.set_xlabel(r'$r$'); ax.set_ylabel(r'$G(r)$')
    ax.legend(fontsize=7, frameon=False)
    ax.text(0.04, 0.06, '(a)', transform=ax.transAxes, fontsize=10)

    ax = axes[1]
    ax.errorbar(Ls, U, yerr=Ue, fmt='o', ms=4, color='k', capsize=2)
    Lg = np.linspace(14, 150, 200)
    ax.plot(Lg, wm(Lg, *p), '-', color='tab:blue',
            label=rf'WM fit: $\Upsilon_\infty={Uinf:.4f}({int(round(Uinf_e*1e4))})$')
    ax.axhline(2 * T / math.pi, color='tab:red', ls='--', lw=1,
               label=r'$2T/\pi$ (KN jump)')
    ax.set_xscale('log', base=2)
    ax.set_xlabel(r'$L$'); ax.set_ylabel(r'$\Upsilon(L)$')
    ax.legend(fontsize=7, frameon=False)
    ax.text(0.04, 0.06, '(b)', transform=ax.transAxes, fontsize=10)

    ax = axes[2]
    entries = [
        (r'$|m|$ FSS', f['eta'], b['eta_std']),
        (r'$\chi$ FSS', eta_chi, eta_chi_e),
        (r'$G(r)$ torus SW', eta_gr, max(eta_gr_e, scatter)),
        (r'helicity SW', eta_sw, eta_sw_e),
    ]
    for i, (lab, e, ee) in enumerate(entries):
        ax.errorbar(e, i, xerr=ee, fmt='o', ms=5, capsize=3, color='tab:blue')
    ax.axvline(0.25, color='tab:red', ls='--', lw=1, label=r'BKT $\eta=1/4$')
    ax.set_yticks(range(len(entries)))
    ax.set_yticklabels([e[0] for e in entries], fontsize=8)
    ax.set_xlabel(r'$\eta$')
    ax.legend(fontsize=7, frameon=False)
    ax.text(0.04, 0.06, '(c)', transform=ax.transAxes, fontsize=10)
    fig.tight_layout()
    fig.savefig('figures_prd/fig_eta_channels.pdf', bbox_inches='tight')
    fig.savefig('figures_prd/fig_eta_channels.png', dpi=160, bbox_inches='tight')
    print('saved -> figures_prd/fig_eta_channels.[pdf|png]')


if __name__ == '__main__':
    main()
