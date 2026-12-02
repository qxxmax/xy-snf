#!/usr/bin/env python3
"""
Analyze the learned smearing-parameter scaling law from rho_profiles.json.

Replicates the key observation of Bulgarelli-Cellini-Nada (Phys.Rev.D 111,
074517), Fig.1: at fixed L, the per-block rho^(n) for different n_step roughly
COLLAPSE onto a single curve when rho^(n)*n_step is plotted against n/n_step.

Prints, for each L, a table of rho^(n)*n_step sampled at fixed fractions
x=n/n_step, so the collapse (rows agreeing across n_step) is directly visible.
"""
import argparse, json
import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--json', type=str, default='rho_profiles.json')
    ap.add_argument('--xs', type=str, default='0.1,0.25,0.5,0.75,0.9')
    args = ap.parse_args()
    with open(args.json) as f:
        data = json.load(f)

    xs = [float(x) for x in args.xs.split(',')]
    by_L = {}
    for v in data.values():
        by_L.setdefault(v['L'], []).append(v)

    for L in sorted(by_L):
        entries = sorted(by_L[L], key=lambda e: e['n_step'])
        print(f"\n===== L={L} : rho^(n) scaling collapse =====")
        print("(if rho^(n)*n_step vs n/n_step collapses, rows agree across n_step)")
        header = "x=n/nstep ".ljust(12) + "".join(f"ns={e['n_step']:<8}" for e in entries)
        print(header)
        for x in xs:
            row = f"{x:<12.2f}"
            for e in entries:
                rho = np.array(e['rho'])
                ns = e['n_step']
                n_idx = min(ns - 1, max(0, int(round(x * ns)) - 1))
                row += f"{rho[n_idx]*ns:<11.4f}"
            print(row)
        # raw rho at fixed fractions (not rescaled), for reference
        print("-- raw rho^(n) (not rescaled) --")
        for x in xs:
            row = f"{x:<12.2f}"
            for e in entries:
                rho = np.array(e['rho']); ns = e['n_step']
                n_idx = min(ns - 1, max(0, int(round(x * ns)) - 1))
                row += f"{rho[n_idx]:<11.5f}"
            print(row)
        print("ESS_frac: " + "  ".join(f"ns={e['n_step']}:{e['ESS_frac']:.3f}" for e in entries))


if __name__ == '__main__':
    main()
