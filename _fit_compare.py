import json
import numpy as np
res = json.load(open('eta_fixed_bkt.json'))
ALL = sorted(int(k) for k in res if str(k).isdigit())

def wls_power(Ls, y, ye, mode):
    L = np.array(Ls, float); lnL = np.log(L); lny = np.log(y)
    s = ye / y; w = 1.0 / s ** 2
    A = np.vstack([lnL, np.ones_like(lnL)]).T
    cov = np.linalg.inv(A.T @ np.diag(w) @ A)
    beta = cov @ (A.T @ np.diag(w) @ lny)
    eta = (2 - beta[0]) if mode == 'chi' else (-2 * beta[0])
    eta_e = (1 if mode == 'chi' else 2) * np.sqrt(cov[0, 0])
    resid = lny - A @ beta
    chi2 = float((resid / s) @ (resid / s)); dof = len(L) - 2
    return eta, eta_e, chi2, dof

def get(name, key, Ls):
    y = np.array([res[str(L)][name][key] for L in Ls])
    ye = np.array([res[str(L)][name][key + '_err'] for L in Ls])
    return y, ye

for name in ['snf', 'ne']:
    print(f"\n================= {name.upper()} =================")
    for key, lab, mode in [('mag', '|m|', 'mag'), ('chi', 'chi', 'chi')]:
        for Ls, tag in [(ALL, 'all L  '), ([16, 32, 64], 'no-128 ')]:
            y, ye = get(name, key, Ls)
            eta, ee, chi2, dof = wls_power(Ls, y, ye, mode)
            d = max(dof, 1)
            print(f"  {lab:4s} {tag} pure power: eta={eta:6.3f}+/-{ee:5.3f}  "
                  f"chi2/dof={chi2:6.2f}/{dof} = {chi2/d:5.2f}")
print("\nESS per L (snf, ne):",
      {L: (round(res[str(L)]['snf']['ess_frac'], 4), round(res[str(L)]['ne']['ess_frac'], 4)) for L in ALL})
