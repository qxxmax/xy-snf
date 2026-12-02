import json

for L in [16, 32, 64, 128]:
    m_fp = f'matrix_o2_L{L}.json'
    e_fp = f'eval_physics_L{L}.json'
    try:
        m = json.load(open(m_fp))
        e = json.load(open(e_fp))
    except FileNotFoundError:
        continue
    print(f'\n=== L={L} ===')
    print(f'{"cell":<22s} {"train_NE_ess":>14s} {"train_O2_ess":>14s} '
          f'{"eval_NE_ess":>14s} {"eval_SNF_ess":>14s}')
    for k, c in sorted(m['cells'].items(),
                          key=lambda kv:(kv[1]['beta_tar'], kv[1]['gap'])):
        if 'O2' not in c: continue
        t_ne = c['NE']['ESS_frac']; t_o2 = c['O2']['ESS_frac']
        if k in e['cells']:
            e_ne = e['cells'][k]['NE']['ESS_frac']
            e_snf = e['cells'][k]['SNF']['ESS_frac']
            print(f'  {k:<22s} {t_ne:>14.4f} {t_o2:>14.4f} '
                  f'{e_ne:>14.4f} {e_snf:>14.4f}')
        else:
            print(f'  {k:<22s} {t_ne:>14.4f} {t_o2:>14.4f} '
                  f'{"--":>14s} {"--":>14s}')
