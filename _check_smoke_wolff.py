import json
d = json.load(open('_smoke_wolff_L16.json'))
c = list(d['cells'].values())[0]
o = c['O2']
print(f"Wolff-kernel O2, L=16 bt1.12 g0.10 (REDUCED 4 eras): "
      f"ESS={o['ESS_frac']:.4f} varW={o['W_var']:.3f} train={o['train_time_s']:.0f}s")
m = json.load(open('matrix_o2_L16.json'))
for k, cc in m['cells'].items():
    if abs(cc['beta_tar'] - 1.12) < 1e-6 and abs(cc['gap'] - 0.10) < 1e-6 and 'O2' in cc:
        print(f"local-kernel O2 (full 25 eras): ESS={cc['O2']['ESS_frac']:.4f} "
              f"varW={cc['O2']['W_var']:.3f} train={cc['O2']['train_time_s']:.0f}s")
