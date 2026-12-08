"""Plot XY-SNF results as INDIVIDUAL vector PDFs for LaTeX inclusion.
Outputs into figs_xy/:
  ess_b112.pdf, ess_b125.pdf, ess_b140.pdf   (ESS vs L, local vs Wolff)
  train_varw.pdf                             (var(W) vs era, all L)
  train_rho.pdf                              (smearing rho vs era, all L)
CPU-only (matplotlib)."""
import json, os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

OUT = 'figs_xy'
os.makedirs(OUT, exist_ok=True)
plt.rcParams.update({'font.size': 12, 'axes.grid': True, 'grid.alpha': 0.3})


def load(f):
    return json.load(open(f))


def ess(f, cell, method='O2'):
    try:
        return (load(f)['cells'].get(cell, {}).get(method, {}) or {}).get('ESS_frac')
    except Exception:
        return None


Ls = [16, 32, 64, 128]
local_files = {16: 'matrix_kcmp_L16_local.json', 32: 'matrix_kcmp_L32_local.json',
               64: 'matrix_kscale_L64_local.json', 128: 'matrix_kscale_L128_local.json'}
wolff_files = {16: 'matrix_kcmp_L16_wolff.json', 32: 'matrix_kcmp_L32_wolff.json',
               64: 'matrix_kscale_L64_wolff.json', 128: 'matrix_kscale_L128_wolff.json'}


def ck(bt):
    return 'bt%.3f_g0.100' % bt


# ---- One separate ESS-vs-L figure per beta ----
for bt in [1.12, 1.25, 1.40]:
    fig, ax = plt.subplots(figsize=(5, 4))
    lo = [ess(local_files[L], ck(bt)) or np.nan for L in Ls]
    wo = [ess(wolff_files[L], ck(bt)) or np.nan for L in Ls]
    ax.plot(Ls, lo, 'o-', color='C0', label='local (Metropolis+OR)')
    ax.plot(Ls, wo, 's--', color='C3', label='Wolff cluster')
    ax.set_xscale('log', base=2); ax.set_yscale('log')
    ax.set_xticks(Ls); ax.set_xticklabels(Ls)
    ax.set_xlabel(r'lattice size $L$')
    ax.set_ylabel('ESS fraction')
    ax.set_title(r'$\beta_{\rm tar}=%.2f$' % bt)
    ax.legend(fontsize=10)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, 'ess_b%d.pdf' % round(bt * 100)))
    plt.close(fig)

# ---- Training trajectories: separate var(W) and rho figures ----
retr = {16: 'bt1.120_g0.200', 32: 'bt1.120_g0.100',
        64: 'bt1.120_g0.100', 128: 'bt1.120_g0.100'}
traj = {}
for L in Ls:
    th = load('matrix_retrain_L%d.json' % L)['cells'][retr[L]]['O2']['train_history']
    traj[L] = ([h['era'] for h in th],
               [h['W_var'] for h in th],
               [h['weights']['rho_mean_per_shell'][0] for h in th])

fig, ax = plt.subplots(figsize=(5, 4))
for L in Ls:
    ax.plot(traj[L][0], traj[L][1], '-', label='L=%d' % L)
ax.set_yscale('log'); ax.set_xlabel('training era'); ax.set_ylabel(r'var$(W)$')
ax.legend(fontsize=10); fig.tight_layout()
fig.savefig(os.path.join(OUT, 'train_varw.pdf')); plt.close(fig)

fig, ax = plt.subplots(figsize=(5, 4))
for L in Ls:
    ax.plot(traj[L][0], traj[L][2], '-', label='L=%d' % L)
ax.set_xlabel('training era'); ax.set_ylabel(r'$\rho_{\rm NN1}$')
ax.legend(fontsize=10); fig.tight_layout()
fig.savefig(os.path.join(OUT, 'train_rho.pdf')); plt.close(fig)

print('saved 5 PDFs in', OUT + '/:', os.listdir(OUT))
