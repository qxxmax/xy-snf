#!/usr/bin/env python3
"""Aggregate ALL matrix results into a clean summary table for the paper."""
import json, os, glob


def main():
    print("\n" + "=" * 100)
    print("COMPLETE EXPERIMENT MATRIX: NE-MCMC vs O(2) multi-shell SNF")
    print("=" * 100)
    print(f"{'L':>4s}{'beta_tar':>10s}{'gap':>7s}{'beta0':>7s}"
          f"{'NE varW':>10s}{'NE ESS':>10s}"
          f"{'O2 varW':>10s}{'O2 ESS':>10s}"
          f"{'gain':>7s}{'time(s)':>9s}")
    print("-" * 100)

    for L in [16, 32, 64, 128]:
        path = f'matrix_o2_L{L}.json'
        if not os.path.exists(path):
            continue
        with open(path) as f: d = json.load(f)
        cells = sorted(d['cells'].values(),
                         key=lambda c: (c['beta_tar'], c['gap']))
        for c in cells:
            ne = c.get('NE', {})
            o2 = c.get('O2', {})
            if not ne or not o2: continue
            gain = o2['ESS_frac'] / max(ne['ESS_frac'], 1e-12)
            t = o2.get('train_time_s', 0.0)
            print(f"{L:>4d}{c['beta_tar']:>10.3f}{c['gap']:>7.3f}"
                  f"{c['beta0']:>7.3f}"
                  f"{ne['W_var']:>10.3f}{ne['ESS_frac']:>10.5f}"
                  f"{o2['W_var']:>10.3f}{o2['ESS_frac']:>10.5f}"
                  f"{gain:>6.1f}x{t:>9.0f}")
        print("-" * 100)

    # Also list the best cell per L
    print("\nBest O2-SNF cell per L:")
    print(f"{'L':>4s}{'beta_tar':>10s}{'gap':>7s}{'ESS':>10s}{'gain':>7s}")
    for L in [16, 32, 64, 128]:
        path = f'matrix_o2_L{L}.json'
        if not os.path.exists(path):
            continue
        with open(path) as f: d = json.load(f)
        cells = [c for c in d['cells'].values()
                  if 'O2' in c and 'NE' in c]
        if not cells: continue
        best = max(cells, key=lambda c: c['O2']['ESS_frac'])
        gain = best['O2']['ESS_frac'] / max(best['NE']['ESS_frac'], 1e-12)
        print(f"{L:>4d}{best['beta_tar']:>10.3f}{best['gap']:>7.3f}"
              f"{best['O2']['ESS_frac']:>10.4f}{gain:>6.1f}x")


if __name__ == '__main__':
    main()
