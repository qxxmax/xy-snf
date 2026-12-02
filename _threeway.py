import json, numpy as np

# their MC: use fair-thermalization runs for L=64,128 (large L needs ~15 L^2
# thermalization; the quick-budget runs under-equilibrate)
their = {}
for fn in ['their_mc_L16_64.json', 'their_mc_L128.json']:
    their.update(json.load(open(fn)))
import os
for fn in ['their_mc_L64_fair.json', 'their_mc_L128_fair.json']:
    if os.path.exists(fn):
        their.update(json.load(open(fn)))

OBS = ['energy', 'mag', 'chi', 'cv', 'vortex']
LAB = {'energy': 'E/V', 'mag': '|m|', 'chi': 'chi', 'cv': 'Cv', 'vortex': 'rho_v'}

print('THREE-WAY: their MC (FM paper code) | our MC ref | our O2-SNF')
print('(at the highest-ESS SNF cell per L)\n')
for L in [16, 32, 64, 128]:
    d = json.load(open(f'eval_physics_L{L}.json'))
    best = max(d['cells'].values(), key=lambda c: c['SNF']['ESS_frac'])
    bt = best['beta_tar']; ess = best['SNF']['ESS_frac']
    tm = their[str(L)].get(f'{bt:.2f}')
    print(f'=== L={L}  beta={bt:.2f} (T={1/bt:.3f})  SNF ESS={ess:.2f} ===')
    print(f'  {"obs":6s} {"theirMC":>11s} {"ourMC":>11s} {"ourSNF":>11s}'
          f'  {"S-vs-their":>11s}')
    for ob in OBS:
        t = tm[ob] if tm else float('nan')
        r = best['wolff_ref'][ob]
        s = best['SNF'][ob]; se = best['SNF'][ob + '_err']
        # relative diff SNF vs their MC
        rel = abs(s - t) / (abs(t) + 1e-9) * 100
        print(f'  {LAB[ob]:6s} {t:>11.4f} {r:>11.4f} {s:>11.4f}  {rel:>9.1f}%')
    print()
