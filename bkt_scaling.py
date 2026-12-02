#!/usr/bin/env python3
"""
BKT finite-size analysis from the SMC span curves:
  (a) chi_peak(L) ~ L^{2-eta}  ->  fit eta (BKT prediction eta=1/4 at T_BKT)
  (b) pseudocritical T*(L) = T_BKT + a/(ln L)^2  ->  extrapolate T_BKT, beta_BKT

Reads span_smc_L{L}.json, locates the chi peak (beta*, chi_peak) per L, fits,
and saves bkt_scaling.png.
"""
import argparse, json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def peak_from_curve(path):
    with open(path) as f:
        d = json.load(f)
    c = d['curve']
    betas = np.array(sorted(float(k) for k in c))
    chi = np.array([c[f'{b:.6f}']['chi'] if f'{b:.6f}' in c else c[str(b)]['chi']
                    for b in betas])
    cerr = np.array([(c.get(f'{b:.6f}', c.get(str(b), {})).get('chi_err', 0.0))
                     for b in betas])
    # light smoothing to stabilize the argmax on a dense grid
    k = 5
    ker = np.ones(k) / k
    chis = np.convolve(chi, ker, mode='same')
    i = int(np.argmax(chis))
    return float(betas[i]), float(chi[i]), float(cerr[i])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--curves', nargs='+',
                    default=['span_smc_L16.json:16', 'span_smc_L32.json:32',
                             'span_smc_L64.json:64'])
    ap.add_argument('--out', type=str, default='bkt_scaling.png')
    args = ap.parse_args()

    Ls, bstar, chip, chie = [], [], [], []
    for s in args.curves:
        path, L = s.rsplit(':', 1)
        b, cp, ce = peak_from_curve(path)
        Ls.append(int(L)); bstar.append(b); chip.append(cp); chie.append(ce)
        print(f"L={L:>3}: beta*={b:.3f} (T*={1/b:.3f})  chi_peak={cp:.3f}+/-{ce:.3f}")
    Ls = np.array(Ls, float); bstar = np.array(bstar); chip = np.array(chip)
    chie = np.array(chie); Tstar = 1.0 / bstar

    # (a) chi_peak ~ L^{2-eta}
    lnL = np.log(Ls); lnchi = np.log(chip)
    w = 1.0 / (chie / chip) ** 2  # weights from relative error
    A = np.vstack([lnL, np.ones_like(lnL)]).T
    W = np.diag(w)
    coef = np.linalg.solve(A.T @ W @ A, A.T @ W @ lnchi)
    slope, inter = coef
    eta = 2.0 - slope
    print(f"\n(a) chi_peak ~ L^(2-eta): slope = {slope:.3f} -> eta = {eta:.3f} "
          f"(BKT: 2-eta=1.75, eta=0.25)")

    # (b) T*(L) = T_BKT + a/(ln L)^2
    x = 1.0 / lnL ** 2
    p = np.polyfit(x, Tstar, 1)  # T* = p0*x + p1
    T_bkt = p[1]; beta_bkt = 1.0 / T_bkt
    print(f"(b) T*(L)=T_BKT + a/(lnL)^2: T_BKT = {T_bkt:.3f} -> beta_BKT = {beta_bkt:.3f} "
          f"(lit: T_BKT~0.893, beta_BKT~1.12)")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.5))
    # panel a
    ax1.errorbar(Ls, chip, yerr=chie, fmt='o', color='C3', capsize=3, label='SNF/SMC')
    Lf = np.linspace(Ls.min(), Ls.max(), 50)
    ax1.plot(Lf, np.exp(inter) * Lf ** slope, '-', color='C0',
             label=fr'fit $L^{{{slope:.2f}}}$ ($\eta={eta:.2f}$)')
    ax1.plot(Lf, np.exp(inter) * Lf ** 1.75, '--', color='gray',
             label=r'BKT $L^{1.75}$')
    ax1.set_xscale('log'); ax1.set_yscale('log')
    ax1.set_xlabel('L'); ax1.set_ylabel(r'$\chi_{\rm peak}$')
    ax1.set_title('(a) susceptibility peak scaling'); ax1.legend(); ax1.grid(alpha=0.3, which='both')
    # panel b
    ax2.errorbar(x, Tstar, fmt='o', color='C3', capsize=3, label=r'$T^*(L)$')
    xf = np.linspace(0, x.max() * 1.1, 50)
    ax2.plot(xf, p[0] * xf + p[1], '-', color='C0',
             label=fr'fit: $T_{{BKT}}={T_bkt:.3f}$ ($\beta_{{BKT}}={beta_bkt:.3f}$)')
    ax2.axhline(0.893, color='gray', ls='--', label=r'lit $T_{BKT}=0.893$')
    ax2.set_xlabel(r'$1/(\ln L)^2$'); ax2.set_ylabel(r'$T^*(L)=1/\beta^*$')
    ax2.set_title('(b) pseudocritical extrapolation'); ax2.legend(); ax2.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(args.out, dpi=140)
    print(f"\nsaved -> {args.out}")


if __name__ == '__main__':
    main()
