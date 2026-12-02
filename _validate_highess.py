"""For each L, take the highest-ESS O2 SNF cell and check ALL observables
agree with the GPU MCMC reference (pull < 3 sigma)."""
import json, glob
import numpy as np

OBS = ['energy', 'mag', 'chi', 'cv', 'vortex']
LAB = {'energy': 'E/V', 'mag': '|m|', 'chi': 'chi', 'cv': 'Cv', 'vortex': 'rho_v'}

for L in [16, 32, 64, 128]:
    d = json.load(open(f'eval_physics_L{L}.json'))
    best = max(d['cells'].values(), key=lambda c: c['SNF']['ESS_frac'])
    ess = best['SNF']['ESS_frac']
    print(f"\n=== L={L}  best cell beta_tar={best['beta_tar']} gap={best['gap']}  "
          f"SNF ESS={ess:.3f} (var(W)={best['SNF']['W_var']:.3f}) ===")
    allok = True
    for ob in OBS:
        s = best['SNF'][ob]; se = best['SNF'][ob + '_err']
        r = best['wolff_ref'][ob]; re = best['wolff_ref'][ob + '_err']
        pull = abs(s - r) / np.sqrt(se**2 + re**2 + 1e-30)
        flag = 'OK' if pull < 3 else '*** >3sig'
        if pull >= 3: allok = False
        print(f"  {LAB[ob]:6s} SNF={s:.5f}+/-{se:.5f}  ref={r:.5f}+/-{re:.5f}  "
              f"pull={pull:.2f}  {flag}")
    print(f"  --> ALL observables within 3sig: {allok}")
