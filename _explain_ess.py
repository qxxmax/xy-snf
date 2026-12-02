import json
print('=== FIG.6 (deleted): single-shell NN1 SNF, fixed n_step=64, one WIDE cell, forward-only ===')
for L in [16, 64, 128, 256]:
    d = json.load(open(f'eval_L{L}_v3.json'))
    gap = d['beta_tar'] - d['beta0']
    print(f"  L={L:3d}: beta {d['beta0']}->{d['beta_tar']} (gap={gap:.2f})  "
          f"SNF ess={d['SNF']['ESS_frac']:.4f}")
print()
print('=== MAIN paper: O2 multi-shell, narrow gap, best cell per L ===')
for L in [16, 32, 64, 128]:
    e = json.load(open(f'eval_physics_L{L}.json'))
    best = max(e['cells'].values(), key=lambda c: c['SNF']['ESS_frac'])
    print(f"  L={L:3d}: beta {best['beta0']:.2f}->{best['beta_tar']:.2f} "
          f"(gap={best['gap']:.2f})  SNF ess={best['SNF']['ESS_frac']:.4f}")
