#!/usr/bin/env python3
"""Split scan_list.txt into targeted sub-lists for parallel scanners."""
import os

here = os.path.dirname(os.path.abspath(__file__))
lines = [l.strip() for l in open(os.path.join(here, 'scan_list.txt'),
                                 encoding='utf-8')
         if l.strip() and not l.startswith('#')]

eq128 = [l for l in lines if 'L128_snf_b1.12_chunk' in l]
eq128_top = sorted(eq128)[::-1][:13]          # chunks 27 down to 15
rest = [l for l in lines
        if ('equaless' in l and 'chunk' in l and 'L128' not in l)
        or ('configs_eta_v2' in l and ('L96' in l or 'L128' in l))
        or ('configs_eta\\' in l or 'configs_eta/' in l)]

with open(os.path.join(here, 'scan_list_eq128_top.txt'), 'w',
          encoding='utf-8') as f:
    f.write('\n'.join(eq128_top) + '\n')
with open(os.path.join(here, 'scan_list_rest.txt'), 'w',
          encoding='utf-8') as f:
    f.write('\n'.join(rest) + '\n')
print(f'eq128_top: {len(eq128_top)} files; rest: {len(rest)} files')
