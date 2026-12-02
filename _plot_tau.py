import os, json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

OUT = 'figs_appendix'
os.makedirs(OUT, exist_ok=True)
d = json.load(open('tau_int_chains.json'))
Ls = sorted(int(k) for k in d)
L = np.array(Ls, float)

def get(meth, ob):
    return np.array([d[str(int(x))][meth][ob]['tau'] for x in L])

acc = np.array([d[str(int(x))]['snf_imh'].get('snf_acc', d[str(int(x))].get('snf_acc', np.nan)) for x in L])
# snf_acc stored at top level of each L entry
acc = np.array([d[str(int(x))]['snf_acc'] for x in L])

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.6))

# Panel (a): tau_int only for L=16,32,64 (IMH valid; SNF removes CSD cleanly).
# L=128 omitted here (IMH acceptance collapses -> see panel b; use reweighting).
mask = L <= 64
Lm = L[mask]
colors = {'mag': 'C0', 'chi': 'C3', 'energy': 'C2'}
labs = {'mag': r'$|m|$', 'chi': r'$\chi$', 'energy': r'$E$'}
for ob in ['mag', 'chi', 'energy']:
    tl = get('local', ob)[mask]
    ts = get('snf_imh', ob)[mask]
    ax1.plot(Lm, tl, 'o-', color=colors[ob], label=f'local {labs[ob]}')
    ax1.plot(Lm, ts, 's--', color=colors[ob], mfc='none', label=f'SNF-IMH {labs[ob]}')
# power-law fit to local |m| (critical slowing down), L<=64
tlm = get('local', 'mag')[mask]
p = np.polyfit(np.log(Lm), np.log(tlm), 1)
Lf = np.linspace(Lm.min(), Lm.max(), 50)
ax1.plot(Lf, np.exp(p[1]) * Lf ** p[0], ':', color='C0', alpha=0.6,
         label=fr'local $|m|\sim L^{{{p[0]:.2f}}}$')
ax1.axhline(0.5, color='gray', lw=0.8, ls='-')
ax1.text(Lm[0], 0.52, 'IID limit 1/2', fontsize=8, color='gray')
ax1.set_xscale('log', base=2); ax1.set_yscale('log')
ax1.set_xticks(Lm); ax1.set_xticklabels([int(x) for x in Lm])
ax1.set_xlabel('L'); ax1.set_ylabel(r'$\tau_{\rm int}$ (saved sweeps)')
ax1.set_title(r'(a) $\tau_{\rm int}$ vs $L$ (IMH valid, $L\leq64$)')
ax1.legend(fontsize=7, ncol=2); ax1.grid(alpha=0.3, which='both')

ax2.plot(L, acc, 'D-', color='C4')
for x, a in zip(L, acc):
    ax2.annotate(f'{a:.2f}', (x, a), textcoords='offset points', xytext=(0, 6),
                 ha='center', fontsize=8)
ax2.axhline(0.0, color='gray', lw=0.6)
ax2.axvspan(90, 180, color='red', alpha=0.06)
ax2.text(128, 0.5, 'IMH collapses\n(use reweighting)', fontsize=8, color='C3',
         ha='center', va='center')
ax2.set_xscale('log', base=2); ax2.set_xticks(L); ax2.set_xticklabels([int(x) for x in L])
ax2.set_xlabel('L'); ax2.set_ylabel('SNF-IMH acceptance')
ax2.set_title('(b) SNF independence-Metropolis acceptance vs $L$')
ax2.set_ylim(-0.03, 1.0); ax2.grid(alpha=0.3)

fig.tight_layout()
path = os.path.join(OUT, 'fig_app_tau_int.pdf')
fig.savefig(path, bbox_inches='tight')
fig.savefig(path.replace('.pdf', '.png'), dpi=130, bbox_inches='tight')
print('saved ->', path, '(+ .png)')

print('\n--- local power-law exponents tau ~ L^z (L<=64) ---')
for ob in ['energy', 'mag', 'chi']:
    pp = np.polyfit(np.log(Lm), np.log(get('local', ob)[mask]), 1)
    print(f'  local {ob:7s}: z = {pp[0]:.2f}')
