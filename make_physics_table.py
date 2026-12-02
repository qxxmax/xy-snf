#!/usr/bin/env python3
"""Print a clean comparison table of physics observables from all
physics_*.json files: NE-MCMC vs trained O(2) SNF vs Wolff reference,
with bootstrap error bars on every quantity AND pull-in-sigma against
Wolff.
"""
import json, glob, os, math


def pull(a, ae, b, be):
    s = math.sqrt(ae ** 2 + be ** 2 + 1e-30)
    return abs(a - b) / s


def fmt(v, e, fwidth=8, prec=5):
    return f"{v:>{fwidth}.{prec}f}±{e:<8.{prec}f}"


def main():
    files = sorted(glob.glob('physics_*.json'))
    obs_names = ['energy', 'mag', 'chi', 'cv', 'vortex']

    for f in files:
        with open(f) as fh: d = json.load(fh)
        L = d['L']; b0 = d['beta0']; bt = d['beta_tar']
        ne = d['NE']; snf = d['SNF']; ref = d['wolff_ref']
        Nne = ne['N_samples']; Nsnf = snf['N_samples']; Nref = ref['N_samples']
        print()
        print("=" * 104)
        print(f"  L={L:3d}, beta {b0:.3f} -> {bt:.3f},  n_step={d['n_step']},"
              f"  ckpt={os.path.basename(d['ckpt'])}")
        print(f"  Samples: NE-MCMC N={Nne},  SNF N={Nsnf},  Wolff ref N={Nref}")
        print(f"  ESS_frac: NE-MCMC={ne['ESS_frac']:.4f},  "
              f"SNF={snf['ESS_frac']:.4f}  (gain {snf['ESS_frac']/max(ne['ESS_frac'],1e-12):.1f}x)")
        print(f"  var(W) : NE-MCMC={ne['W_var']:.3f},  SNF={snf['W_var']:.3f}")
        print("-" * 104)
        print(f"  {'obs':<8s}  {'Wolff ref':>22s}    {'NE-MCMC':>22s} "
              f"{'pull':>5s}    {'SNF':>22s} {'pull':>5s}")
        for k in obs_names:
            ref_s = fmt(ref[k], ref[k + '_err'])
            ne_s = fmt(ne[k], ne[k + '_err'])
            snf_s = fmt(snf[k], snf[k + '_err'])
            p_ne = pull(ne[k], ne[k + '_err'], ref[k], ref[k + '_err'])
            p_snf = pull(snf[k], snf[k + '_err'], ref[k], ref[k + '_err'])
            print(f"  {k:<8s}  {ref_s}    {ne_s} {p_ne:>5.2f}    {snf_s} {p_snf:>5.2f}")


if __name__ == '__main__':
    main()
