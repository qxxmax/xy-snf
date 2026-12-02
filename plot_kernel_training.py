#!/usr/bin/env python3
"""Plot training curves comparing different NED kernels (local, wolff, weak)."""
import argparse, json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--inp', type=str, default='train_cluster_vs_local_L16_ns64_v3.json')
    ap.add_argument('--out', type=str, default='train_cluster_vs_local.png')
    args = ap.parse_args()
    with open(args.inp) as f:
        d = json.load(f)
    runs = d['runs']

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
    cmap = {'local': 'C0', 'wolff': 'C3', 'weak': 'C2'}

    for ax, key, ylabel, yscale in [
            (axes[0], 'ESS', 'ESS_frac', 'linear'),
            (axes[1], 'varW', 'var(W)', 'linear'),
            (axes[2], 'loss', r'$\langle W \rangle$', 'linear')]:
        for name, r in runs.items():
            h = r['history']
            if 'era' not in h or 'ESS' not in h:
                continue
            vals = np.array(h[key])
            mask = np.isfinite(vals)
            ax.plot(np.array(h['era'])[mask], vals[mask], '-',
                    color=cmap.get(name, 'gray'), lw=1.6, alpha=0.85,
                    label=f"{name}: best ESS={r.get('best_ESS', float('nan')):.3f}")
        ax.set_xlabel('era'); ax.set_ylabel(ylabel)
        ax.set_yscale(yscale)
        ax.grid(alpha=0.3); ax.legend(fontsize=9)
        ax.set_title({'ESS': '(a) ESS_frac vs era',
                       'varW': '(b) var(W) vs era',
                       'loss': r'(c) $\langle W \rangle$ vs era'}[key])

    fig.suptitle(f"SNF training with different NED kernels: L={d['L']}, "
                  f"beta {d['beta0']}->{d['beta_tar']}, n_step={d['n_step']}, "
                  f"smearing_steps={d['smearing_steps']}", fontsize=11)
    fig.tight_layout()
    fig.savefig(args.out, dpi=130, bbox_inches='tight')
    print(f"saved -> {args.out}")


if __name__ == '__main__':
    main()
