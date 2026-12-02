import json, os, glob
for fn in sorted(glob.glob('matrix_kcmp_*.json')):
    try:
        d = json.load(open(fn))
    except Exception as e:
        print(f"{fn}: {e}"); continue
    print(f"\n{fn} (kernel={d.get('config',{}).get('kernel','?')}, L={d['L']}):")
    for k, c in d['cells'].items():
        if 'O2' in c:
            o = c['O2']
            print(f"  {k}: ESS={o['ESS_frac']:.4f} varW={o['W_var']:.3f} "
                  f"train={o['train_time_s']:.0f}s")
