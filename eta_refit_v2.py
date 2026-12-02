#!/usr/bin/env python3
"""Six-volume eta refit (2026-07-30), CPU-only.

Combines the statistics-boost data (configs_eta_v2: L=16,32,48,96, unified
g=0.10 protocol, new seeds) with the two existing same-protocol datasets
(configs_eta: L=64, 128) and refits the BKT exponent at beta=1.12 with the
SAME model as the equal-ESS analysis:

    <|m|>(L) = A * L^{-eta/2} * (ln L)^c

Fits reported (weighted LS in log space, block-jackknife errors):
  * free eta (6 points, 3 params -> 3 dof; was 4 points / 1 dof before)
  * fixed eta = 1/4 (c free)
  * pure power law (c = 0)
plus a new-protocol-only cross-check (L = 16,32,48,96) and a block-bootstrap
eta distribution.  Outputs eta_refit_v2.json and fig_eta_refit_v2.(pdf|png).
"""
import glob
import json
import math
import os

import numpy as np

BETA = 1.12
V2_DIR = 'configs_eta_v2'
V1_DIR = 'configs_eta'
OUT_JSON = 'eta_refit_v2.json'
N_SUPERBLOCK = 64
N_BOOT = 1000
RNG = np.random.default_rng(20260730)


def load_series(L):
    """Return (W, M, n_pass_rows) with rows = generation passes."""
    v2 = sorted(glob.glob(os.path.join(V2_DIR, f'L{L}_snf_b{BETA:.2f}_c*.npz')))
    if v2:
        Ws, Ms, rows = [], [], []
        for p in v2:
            with np.load(p) as d:
                b = int(d['batch'])
                Ws.append(d['W']); Ms.append(d['M'])
                rows.append((len(d['W']) // b, b))
        W = np.concatenate(Ws); M = np.concatenate(Ms)
        batch = rows[0][1]
        assert all(b == batch for _, b in rows)
        return W, M, batch, 'v2'
    p = os.path.join(V1_DIR, f'L{L}_snf_b{BETA:.2f}.npz')
    with np.load(p) as d:
        W = np.array(d['W']); M = np.array(d['M'])
        batch = int(d['batch']) if 'batch' in d else 512
    return W, M, batch, 'v1'


def block_sums(W, M, batch, n_super=N_SUPERBLOCK):
    """Per-superblock sums of (a, aM, aM^2) with a = exp(-W - max)."""
    n_pass = len(W) // batch
    Wp = W[:n_pass * batch].reshape(n_pass, batch)
    Mp = M[:n_pass * batch].reshape(n_pass, batch)
    lw = -Wp
    a = np.exp(lw - lw.max())
    per_pass = np.stack([a.sum(1), (a * Mp).sum(1), (a * Mp * Mp).sum(1)], 1)
    ns = min(n_super, n_pass)
    bs = n_pass // ns
    return per_pass[:ns * bs].reshape(ns, bs, 3).sum(axis=1)


def obs_from_sums(s, V):
    sw, swm, swm2 = s[..., 0], s[..., 1], s[..., 2]
    mag = swm / sw
    chi = BETA * V * (swm2 / sw - mag ** 2)
    return mag, chi


def jackknife(blocks, V):
    tot = blocks.sum(0)
    mag_c, chi_c = obs_from_sums(tot, V)
    deleted = tot[None, :] - blocks
    mag_d, chi_d = obs_from_sums(deleted, V)
    n = len(blocks)
    fac = (n - 1) / n
    return (float(mag_c), float(math.sqrt(fac * ((mag_d - mag_d.mean()) ** 2).sum())),
            float(chi_c), float(math.sqrt(fac * ((chi_d - chi_d.mean()) ** 2).sum())))


def wls(X, y, w):
    Wm = np.diag(w)
    cov = np.linalg.inv(X.T @ Wm @ X)
    coef = cov @ (X.T @ Wm @ y)
    return coef, cov


def fit_mag(Ls, mag, mag_err, fixed_eta=None, pure_power=False):
    Ls = np.asarray(Ls, float)
    lnL = np.log(Ls); lnlnL = np.log(lnL)
    y = np.log(np.asarray(mag))
    w = (np.asarray(mag) / np.asarray(mag_err)) ** 2
    if pure_power:
        X = np.vstack([np.ones_like(lnL), lnL]).T
        coef, cov = wls(X, y, w)
        eta = -2 * coef[1]; eta_err = 2 * math.sqrt(cov[1, 1]); c = 0.0
        pred = X @ coef
        npar = 2
        corr = float('nan')
    elif fixed_eta is None:
        X = np.vstack([np.ones_like(lnL), lnL, lnlnL]).T
        coef, cov = wls(X, y, w)
        eta = -2 * coef[1]; eta_err = 2 * math.sqrt(cov[1, 1]); c = coef[2]
        corr = float(cov[1, 2] / math.sqrt(cov[1, 1] * cov[2, 2]))
        pred = X @ coef
        npar = 3
    else:
        X = np.vstack([np.ones_like(lnL), lnlnL]).T
        coef, cov = wls(X, y - (-fixed_eta / 2) * lnL, w)
        eta = fixed_eta; eta_err = 0.0; c = coef[1]
        pred = X @ coef + (-fixed_eta / 2) * lnL
        npar = 2
        corr = float('nan')
    resid = (y - pred) * np.sqrt(w)   # in sigma units
    chi2 = float((resid ** 2).sum())
    dof = max(len(Ls) - npar, 1)
    return {'eta': float(eta), 'eta_err_cov': float(eta_err), 'c': float(c),
            'eta_c_corr': corr, 'chi2': chi2, 'dof': len(Ls) - npar,
            'chi2_dof': chi2 / dof,
            'resid_sigma': [float(r) for r in resid],
            'coef': [float(x) for x in coef]}


def main():
    Ls = [16, 32, 48, 64, 96, 128]
    rec = {}
    blocks_by_L = {}
    for L in Ls:
        W, M, batch, src = load_series(L)
        blk = block_sums(W, M, batch)
        blocks_by_L[L] = blk
        mag, mag_e, chi, chi_e = jackknife(blk, L * L)
        lw = -W; a = np.exp(lw - lw.max()); q = a / a.sum()
        rec[L] = {'src': src, 'N': int(len(W)), 'n_blocks': int(len(blk)),
                  'ESS_abs': float(1.0 / (q ** 2).sum()),
                  'mag': mag, 'mag_err': mag_e, 'chi': chi, 'chi_err': chi_e}
        print(f'L={L:>3} [{src}] N={len(W):>7} blocks={len(blk):>3} '
              f'ESS={rec[L]["ESS_abs"]:>8.0f}  |m|={mag:.5f}+/-{mag_e:.5f}  '
              f'chi={chi:.4f}+/-{chi_e:.4f}', flush=True)

    def arrays(sel):
        m = [rec[L]['mag'] for L in sel]
        e = [rec[L]['mag_err'] for L in sel]
        return sel, m, e

    fits = {}
    for tag, sel in [('all6', Ls), ('new4', [16, 32, 48, 96]),
                     ('no128', [16, 32, 48, 64, 96])]:
        s, m, e = arrays(sel)
        fits[tag] = {'Ls': sel,
                     'free': fit_mag(s, m, e),
                     'fixed_quarter': fit_mag(s, m, e, fixed_eta=0.25),
                     'pure_power': fit_mag(s, m, e, pure_power=True)}

    # block-bootstrap eta distribution for the primary (all6) view
    boot_eta, boot_c = [], []
    for _ in range(N_BOOT):
        m, e = [], []
        ok = True
        for L in Ls:
            blk = blocks_by_L[L]
            sel = RNG.integers(0, len(blk), len(blk))
            mag, mag_e, _, _ = jackknife(blk[sel], L * L)
            if not np.isfinite(mag) or mag_e <= 0:
                ok = False; break
            m.append(mag); e.append(rec[L]['mag_err'])
        if not ok:
            continue
        f = fit_mag(Ls, m, e)
        boot_eta.append(f['eta']); boot_c.append(f['c'])
    boot_eta = np.array(boot_eta)
    q = np.percentile(boot_eta, [2.5, 16, 50, 84, 97.5])
    fits['all6']['bootstrap'] = {
        'n': int(len(boot_eta)), 'eta_mean': float(boot_eta.mean()),
        'eta_std': float(boot_eta.std(ddof=1)),
        'eta_q025': float(q[0]), 'eta_q16': float(q[1]), 'eta_q50': float(q[2]),
        'eta_q84': float(q[3]), 'eta_q975': float(q[4]),
        'c_mean': float(np.mean(boot_c)), 'c_std': float(np.std(boot_c, ddof=1))}

    out = {'beta': BETA, 'model': '<|m|> = A L^{-eta/2} (ln L)^c',
           'data': {str(L): rec[L] for L in Ls}, 'fits': fits}
    json.dump(out, open(OUT_JSON, 'w'), indent=2)
    print('\n--- fits ---')
    for tag in fits:
        f = fits[tag]['free']; g = fits[tag]['fixed_quarter']
        print(f'[{tag}] free: eta={f["eta"]:.4f}+/-{f["eta_err_cov"]:.4f} '
              f'c={f["c"]:.3f} corr={f["eta_c_corr"]:.3f} '
              f'chi2/dof={f["chi2_dof"]:.2f} ({f["dof"]} dof)   '
              f'fixed 1/4: c={g["c"]:.3f} chi2/dof={g["chi2_dof"]:.2f}')
    b = fits['all6']['bootstrap']
    print(f'bootstrap (all6): eta={b["eta_q50"]:.4f} '
          f'[68%: {b["eta_q16"]:.4f},{b["eta_q84"]:.4f}] '
          f'[95%: {b["eta_q025"]:.4f},{b["eta_q975"]:.4f}]')
    print('saved ->', OUT_JSON)

    # ---- figure ----
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, (ax, axr) = plt.subplots(2, 1, figsize=(4.6, 4.8), sharex=True,
                                  gridspec_kw={'height_ratios': [3, 1.2]})
    Lg = np.linspace(14, 150, 300)
    f = fits['all6']['free']
    curve = np.exp(f['coef'][0] + f['coef'][1] * np.log(Lg)
                   + f['coef'][2] * np.log(np.log(Lg)))
    g = fits['all6']['fixed_quarter']
    curve_q = np.exp(g['coef'][0] - 0.125 * np.log(Lg)
                     + g['coef'][1] * np.log(np.log(Lg)))
    m = [rec[L]['mag'] for L in Ls]; e = [rec[L]['mag_err'] for L in Ls]
    ax.errorbar(Ls, m, yerr=e, fmt='o', ms=4, capsize=2, color='k', zorder=5,
                label='SNF (reweighted)')
    ax.plot(Lg, curve, '-', color='tab:blue',
            label=rf'free $\eta={f["eta"]:.3f}$, $\chi^2$/dof$={f["chi2_dof"]:.2f}$')
    ax.plot(Lg, curve_q, '--', color='tab:orange',
            label=rf'fixed $\eta=1/4$, $\chi^2$/dof$={g["chi2_dof"]:.2f}$')
    ax.set_xscale('log', base=2); ax.set_yscale('log')
    ax.set_ylabel(r'$\langle|m|\rangle$')
    ax.legend(fontsize=8, frameon=False)
    ax.text(0.03, 0.06, '(a)', transform=ax.transAxes, fontsize=10)
    axr.axhline(0, color='0.6', lw=0.8)
    axr.plot(Ls, f['resid_sigma'], 'o-', ms=4, color='tab:blue')
    axr.plot(Ls, g['resid_sigma'], 's--', ms=4, color='tab:orange')
    axr.set_xlabel(r'$L$'); axr.set_ylabel(r'resid. [$\sigma$]')
    axr.text(0.03, 0.12, '(b)', transform=axr.transAxes, fontsize=10)
    fig.tight_layout()
    fig.savefig('figures_prd/fig_eta_refit_v2.pdf', bbox_inches='tight')
    fig.savefig('figures_prd/fig_eta_refit_v2.png', dpi=160, bbox_inches='tight')
    print('saved -> figures_prd/fig_eta_refit_v2.[pdf|png]')


if __name__ == '__main__':
    main()
