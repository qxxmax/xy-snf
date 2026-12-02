import json
for L in [16, 64, 128, 256]:
    try:
        d = json.load(open(f'eval_L{L}_v3.json'))
        ck = d.get('ckpt', '?')
        print(f"L={L}: ckpt={ck}")
        print(f"   NE ess={d['NE']['ESS_frac']:.4f}  SNF ess={d['SNF']['ESS_frac']:.4f}  "
              f"gain={d.get('ESS_gain', 0):.1f}")
    except Exception as e:
        print(f"L={L}: {e}")
