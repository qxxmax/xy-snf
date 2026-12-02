#!/usr/bin/env python3
"""Build the priority-ordered list of stored chunks for scan_stored.py."""
import glob
import os

XY = r'D:\thermohmcsnf2d\xy_snf'
GROUPS = [
    # (priority description, glob)
    ('equaless L128 production stream (manuscript N=2809856)',
     os.path.join(XY, 'configs_eta_equaless_20260728', 'L128_snf_b1.12_chunk*.npz')),
    ('equaless L64', os.path.join(XY, 'configs_eta_equaless_20260728', 'L64_snf_b1.12_chunk*.npz')),
    ('equaless L32', os.path.join(XY, 'configs_eta_equaless_20260728', 'L32_snf_b1.12_chunk*.npz')),
    ('v2 L96', os.path.join(XY, 'configs_eta_v2', 'L96_snf_b1.12_c*.npz')),
    ('v2 L128', os.path.join(XY, 'configs_eta_v2', 'L128_snf_b1.12_c*.npz')),
    ('v1 L64 snf', os.path.join(XY, 'configs_eta', 'L64_snf_b1.12.npz')),
    ('v1 L128 snf', os.path.join(XY, 'configs_eta', 'L128_snf_b1.12.npz')),
    ('v1 L128 ne', os.path.join(XY, 'configs_eta', 'L128_ne_b1.12.npz')),
    ('v1 L64 ne', os.path.join(XY, 'configs_eta', 'L64_ne_b1.12.npz')),
    ('v2 L64', os.path.join(XY, 'configs_eta_v2', 'L64_snf_b1.12_c*.npz')),
    ('v2 L48', os.path.join(XY, 'configs_eta_v2', 'L48_snf_b1.12_c*.npz')),
    ('v2 L32', os.path.join(XY, 'configs_eta_v2', 'L32_snf_b1.12_c*.npz')),
    ('v2 L16', os.path.join(XY, 'configs_eta_v2', 'L16_snf_b1.12_c*.npz')),
]

here = os.path.dirname(os.path.abspath(__file__))
out = os.path.join(here, 'scan_list.txt')
n = 0
with open(out, 'w', encoding='utf-8') as f:
    for desc, pat in GROUPS:
        hits = sorted(glob.glob(pat))
        f.write(f'# {desc}: {len(hits)} files\n')
        for h in hits:
            f.write(h + '\n')
            n += 1
print(f'wrote {out} with {n} files')
