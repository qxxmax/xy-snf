"""Reweighted estimate (central value +/- error bar) vs number of generated
configurations N, for SNF and NE at beta=1.12. Shows how the central value
converges and the error bar shrinks as more samples (operator evaluations) are
produced -- SNF stabilises with far fewer samples than NE."""
import os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

OUT = 'figs_appendix'
BETA = 1.12
rng = np.random.default_rng(0)


def reweighted(M, W, beta, V, kind):
    logw = -(W - W.min()); w = np.exp(logw); wn = w / w.sum()
    if kind == 'chi':
        return beta * V * (np.sum(wn * M * M) - np.sum(wn * M) ** 2)
    return np.sum(wn * M)            # |m|


def run_vs_N(M, W, beta, V, kind, Ns, nboot=120):
    cen, err = [], []
    for N in Ns:
        m = M[:N]; w = W[:N]
        cen.append(reweighted(m, w, beta, V, kind))
        bs = []
        for _ in range(nboot):
            idx = rng.integers(0, N, N)
            bs.append(reweighted(m[idx], w[idx], beta, V, kind))
        err.append(np.std(bs))
    return np.array(cen), np.array(err)


L = 64; V = L * L
dsnf = np.load(f'configs_eta/L{L}_snf_b1.12.npz')
dne = np.load(f'configs_eta/L{L}_ne_b1.12.npz')
Ntot = len(dsnf['W'])
Ns = np.unique(np.logspace(2, np.log10(Ntot), 16).astype(int))

fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.5))
for ax, kind, lab in [(axes[0], 'chi', r'$\chi$'), (axes[1], 'mag', r'$\langle|m|\rangle$')]:
    for d, name, c in [(dsnf, 'SNF', 'C0'), (dne, 'NE', 'C1')]:
        cen, err = run_vs_N(d['M'], d['W'], BETA, V, kind, Ns)
        ax.fill_between(Ns, cen - err, cen + err, color=c, alpha=0.25)
        ax.plot(Ns, cen, '-', color=c, label=name)
    ax.set_xscale('log'); ax.set_xlabel('number of configurations $N$')
    ax.set_ylabel(lab); ax.set_title(f'({"a" if kind=="chi" else "b"}) {lab} vs $N$  (L={L}, $\\beta=1.12$)')
    ax.legend(fontsize=9); ax.grid(alpha=0.3, which='both')
fig.tight_layout()
p = os.path.join(OUT, 'fig_app_convergence.pdf')
fig.savefig(p, bbox_inches='tight'); fig.savefig(p.replace('.pdf', '.png'), dpi=130, bbox_inches='tight')
print('saved ->', p)
# final errors
for kind in ['chi', 'mag']:
    cs, es = run_vs_N(dsnf['M'], dsnf['W'], BETA, V, kind, [Ntot])
    cn, en = run_vs_N(dne['M'], dne['W'], BETA, V, kind, [Ntot])
    print(f'  {kind}: SNF {cs[0]:.4f}+/-{es[0]:.4f}  NE {cn[0]:.4f}+/-{en[0]:.4f}  '
          f'(err ratio NE/SNF = {en[0]/es[0]:.1f})')
