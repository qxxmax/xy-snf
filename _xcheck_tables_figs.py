import json, glob, os, re

# 1) raw eval data: best-ESS cell per L (what table_validation should show)
print("=== RAW eval_physics: best-ESS cell per L (SNF |m|, chi) ===")
best = {}
for L in [16, 32, 64, 128]:
    d = json.load(open(f'eval_physics_L{L}.json'))
    c = max(d['cells'].values(), key=lambda x: x['SNF']['ESS_frac'])
    best[L] = c
    print(f"  L={L:3d} bt={c['beta_tar']:.2f} g={c['gap']:.2f}  "
          f"SNF |m|={c['SNF']['mag']:.4f} chi={c['SNF']['chi']:.3f}  "
          f"ess={c['SNF']['ESS_frac']:.3f}")

# 2) physics figure source: smallest-gap cell per beta_tar (what fig_physics plots)
print("\n=== fig_physics source: smallest-gap cell per beta_tar (matches table_physics rows) ===")
for L in [16, 32, 64, 128]:
    d = json.load(open(f'eval_physics_L{L}.json'))
    by_bt = {}
    for c in d['cells'].values():
        bt = c['beta_tar']
        if bt not in by_bt or c['gap'] < by_bt[bt]['gap']:
            by_bt[bt] = c
    # report the same beta_tar as the best cell, for direct comparison
    bt = best[L]['beta_tar']
    if bt in by_bt:
        c = by_bt[bt]
        same = (abs(c['SNF']['mag'] - best[L]['SNF']['mag']) < 1e-9)
        print(f"  L={L:3d} bt={bt:.2f}: fig-cell gap={c['gap']:.2f} "
              f"SNF |m|={c['SNF']['mag']:.4f}  (== best-cell? {same})")

# 3) check table_validation.tex / table_physics.txt actually contain these numbers
print("\n=== table files contain the L=32 best-cell |m| value? ===")
m32 = f"{best[32]['SNF']['mag']:.4f}"
for fn in ['figures_prd/table_validation.txt', 'figures_prd/table_physics.txt']:
    txt = open(fn, encoding='utf-8').read()
    # look for the 4-sig value (allow rounding forms)
    found = m32[:5] in txt or f"{best[32]['SNF']['mag']:.3f}"[:5] in txt
    print(f"  {os.path.basename(fn)}: contains ~{m32}? {found}")
