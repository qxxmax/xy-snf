import json, numpy as np

def get(fn, bp, key='mag'):
    c = json.load(open(fn))['curve']
    bs = np.array(sorted(float(b) for b in c))
    i = np.argmin(abs(bs - bp)); bb = bs[i]
    rec = c.get(f'{bb:.6f}', c.get(str(bb), {}))
    return rec.get(key, np.nan)

Ls = [8, 16, 32, 64, 128]
print('eta from |m|~L^(-eta/2), L=8..128 (excluding L=256):')
for bp in [1.12, 1.25, 1.40]:
    m = np.array([get(f'span_smc_L{L}.json', bp) for L in Ls])
    s = np.polyfit(np.log(Ls), np.log(m), 1)[0]
    print(f'  beta={bp}: eta={-2*s:.3f}')

print('\nL=256: |m| and chi, old vs v2:')
for bp in [1.0, 1.12, 1.25, 1.40]:
    mo = get('span_smc_L256.json', bp); mv = get('span_smc_L256_v2.json', bp)
    co = get('span_smc_L256.json', bp, 'chi'); cv = get('span_smc_L256_v2.json', bp, 'chi')
    print(f'  beta={bp}: |m| old={mo:.4f} -> v2={mv:.4f}   chi old={co:.2f} -> v2={cv:.2f}')

# does v2 restore the smooth |m| trend? check L=8..256 v2
print('\n|m| trend with L=256 v2 included:')
for bp in [1.12, 1.25, 1.40]:
    row = []
    for L in [8, 16, 32, 64, 128]:
        row.append(get(f'span_smc_L{L}.json', bp))
    row.append(get('span_smc_L256_v2.json', bp))
    print(f'  beta={bp}: ' + ' '.join(f'{v:.3f}' for v in row) + '  (L=8,16,32,64,128,256v2)')

# error quality
print('\nchi rel err median:')
for fn in ['span_smc_L256.json', 'span_smc_L256_v2.json']:
    c = json.load(open(fn))['curve']; bs = sorted(float(b) for b in c)
    chi = np.array([c.get(f'{b:.6f}', c.get(str(b), {})).get('chi', np.nan) for b in bs])
    che = np.array([c.get(f'{b:.6f}', c.get(str(b), {})).get('chi_err', np.nan) for b in bs])
    print(f'  {fn}: {np.nanmedian(che/np.maximum(chi,1e-6)):.3f}')
