#!/usr/bin/env python3
"""Merge per-L eval_physics jsons into a single combined json for downstream
plotting/tables.  Optional: print a summary table to stdout."""
import json, os, glob

HERE = os.path.dirname(os.path.abspath(__file__))


def main(out='eval_physics_all.json'):
    combined = {'cells_by_L': {}}
    for fp in sorted(glob.glob(os.path.join(HERE, 'eval_physics_L*.json'))):
        with open(fp) as f:
            d = json.load(f)
        L = d['L']
        combined['cells_by_L'][L] = d['cells']
        print(f'  {os.path.basename(fp):28s}  L={L:3d}  '
              f'{len(d["cells"]):2d} cells')
    full = os.path.join(HERE, out)
    with open(full, 'w') as f:
        json.dump(combined, f, indent=2)
    print(f'\nwrote {full}')


if __name__ == '__main__':
    main()
