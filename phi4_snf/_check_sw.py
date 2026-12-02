import json, math
d = json.load(open('validate_sw_L16.json'))
print(f"L={d['L']} n_meas={d['n_meas']}")
print(f"{'kappa':>6} {'obs':>8} {'HMC':>12} {'SW+HMC':>12} {'pull':>6}")
for k in sorted(d['rows'], key=float):
    r = d['rows'][k]
    for ob in ['|m|', '<phi^2>']:
        h = r['hmc']['value'][ob]; he = r['hmc']['err'][ob]
        s = r['sw_hmc']['value'][ob]; se = r['sw_hmc']['err'][ob]
        pull = abs(h - s) / math.sqrt(he**2 + se**2 + 1e-30)
        print(f"{float(k):>6.3f} {ob:>8} {h:>12.5f} {s:>12.5f} {pull:>6.1f}")
