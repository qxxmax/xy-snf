"""High-statistics chi-peak scaling from the peakscan spans.
Find chi_peak(L) and beta*(L); fit chi_peak ~ L^{2-eta} and extrapolate
T*(L)=1/beta*(L) ~ T_BKT + a/(ln L)^2."""
import json, re
import numpy as np

def load(L):
    d = json.load(open(f'span_smc_peakscan_L{L}.json'))
    c = d.get('curve', d)
    betas = np.array(sorted(float(k) for k in c))
    chi = np.array([c[f'{b}'][ 'chi'] if f'{b}' in c else c[str(b)]['chi'] for b in betas])
    # robust key access
    chi = np.array([c[str(b)]['chi'] for b in betas])
    cerr = np.array([c[str(b)].get('chi_err', 0.0) for b in betas])
    return betas, chi, cerr

Ls = [16, 32, 64, 128]
bstar, chip, chie = [], [], []
for L in Ls:
    b, chi, ce = load(L)
    k = np.ones(5) / 5
    chis = np.convolve(chi, k, mode='same')
    i = int(np.argmax(chis))
    bstar.append(float(b[i])); chip.append(float(chi[i])); chie.append(float(max(ce[i], 1e-6)))
    print(f"L={L:>3}: beta*={b[i]:.3f} (T*={1/b[i]:.3f})  chi_peak={chi[i]:.3f}+/-{ce[i]:.3f}")

Ls = np.array(Ls, float); bstar = np.array(bstar); chip = np.array(chip); chie = np.array(chie)
lnL = np.log(Ls); w = (chip / chie) ** 2
A = np.vstack([lnL, np.ones_like(lnL)]).T
slope, inter = np.linalg.solve(A.T @ np.diag(w) @ A, A.T @ np.diag(w) @ np.log(chip))
eta = 2 - slope
pred = A @ np.array([slope, inter]); resid = (np.log(chip) - pred) / (chie / chip)
chi2 = float(resid @ resid)
print(f"\nchi_peak ~ L^(2-eta): slope={slope:.3f} -> eta={eta:.3f}  chi2/dof={chi2:.2f}/{len(Ls)-2}")

Tstar = 1.0 / bstar; x = 1.0 / lnL ** 2
p = np.polyfit(x, Tstar, 1); T_bkt = p[1]
print(f"T*(L)=T_BKT+a/(lnL)^2: T_BKT={T_bkt:.3f}  (helicity gave 0.885; lit 0.8935)")
