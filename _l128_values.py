import json
d = json.load(open('eval_physics_L128.json'))
for k, c in sorted(d['cells'].items(), key=lambda kv: kv[1]['beta_tar']):
    print(f'\n{k}:')
    for ob in ['energy', 'vortex', 'mag', 'chi']:
        ne = c['NE'][ob]; nee = c['NE'][ob+'_err']
        sn = c['SNF'][ob]; sne = c['SNF'][ob+'_err']
        rf = c['wolff_ref'][ob]; rfe = c['wolff_ref'][ob+'_err']
        print(f'  {ob:7s}  NE={ne:.5f}({nee:.5f})  SNF={sn:.5f}({sne:.5f})  '
              f'Wolff={rf:.5f}({rfe:.5f})')
