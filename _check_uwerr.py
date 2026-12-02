import json
d = json.load(open('uwerr_demo_local_L32.json'))
rows = d['rows']
print(f"L={d['L']} kind={d['kind']} n_chains={d['n_chains']} n_sweep={d['n_sweep']} N={d['n_chains']*d['n_sweep']}")
print('tau_int by beta:')
print(f"{'beta':>6} {'|m|':>7} {'E':>7} {'chi':>7} {'cv':>7} {'U4':>7}")
for b in sorted(rows, key=float):
    r = rows[b]
    def g(k): return r.get(k, {}).get('tau_int', float('nan'))
    print(f"{float(b):>6.3f} {g('mag_abs'):>7.1f} {g('energy_density'):>7.1f} "
          f"{g('chi'):>7.1f} {g('cv'):>7.1f} {g('binder'):>7.1f}")
# N_eff range
print('\nN_eff range (min over obs) by beta:')
for b in sorted(rows, key=float):
    r = rows[b]
    neffs = [v['N_eff'] for v in r.values() if isinstance(v, dict) and 'N_eff' in v]
    print(f"  beta={float(b):.3f}: N_eff min={min(neffs):.0f} max={max(neffs):.0f}")
