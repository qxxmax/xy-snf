#!/usr/bin/env python3
"""Aggregate ALL eval results into one final table."""
import json, os, glob

files = sorted(glob.glob('eval_*.json'))
rows = []
for f in files:
    with open(f) as fh: d = json.load(fh)
    L = d['L']
    ns = d['n_step']
    kernel = 'wolff' if 'wolff' in f else 'local'
    rows.append({
        'L': L, 'n_step': ns, 'kernel': kernel,
        'NE_ESS': d['NE']['ESS_frac'],
        'NE_varW': d['NE']['W_var'],
        'SNF_ESS': d['SNF']['ESS_frac'],
        'SNF_varW': d['SNF']['W_var'],
        'gain': d['ESS_gain'],
        'batch_eval': d['batch_eval'],
    })

print(f"{'L':>4s} {'n_step':>7s} {'kernel':>7s}  "
       f"{'NE ESS':>9s} {'NE varW':>9s}  {'SNF ESS':>9s} {'SNF varW':>9s}  "
       f"{'gain':>7s}  {'batch':>5s}")
for r in sorted(rows, key=lambda r: (r['L'], r['n_step'], r['kernel'])):
    print(f"{r['L']:>4d} {r['n_step']:>7d} {r['kernel']:>7s}  "
          f"{r['NE_ESS']:>9.4f} {r['NE_varW']:>9.2f}  "
          f"{r['SNF_ESS']:>9.4f} {r['SNF_varW']:>9.2f}  "
          f"{r['gain']:>6.2f}x  {r['batch_eval']:>5d}")
