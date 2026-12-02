"""Generate appendix LaTeX tables into figures_prd/:
  table_stepcount.tex   - hardware-independent execution counts (NE vs SNF)
  table_tau_int.tex     - tau_int (local-MC continuous chain vs SNF-IMH) + acceptance
  table_diag_errors.tex - best-cell reweighted observables with 1-sigma errors per L
"""
import json, os
import numpy as np

PRD = 'figures_prd'
os.makedirs(PRD, exist_ok=True)

# ---- main-experiment config (matrix_o2.py defaults; ckpt n_step=64) ----
N_era, N_epoch = 25, 6
n_step, n_or, smearing_steps = 64, 2, 2
batch = 96
opt_steps = N_era * N_epoch                 # 150
sweeps_per_ned = 1 + n_or                    # metropolis + n_or overrelax = 3
sweeps_per_cfg = n_step * sweeps_per_ned     # 192
smear_layers_cfg = n_step * smearing_steps   # 128 (SNF only)
train_ned = opt_steps * n_step * batch       # MC-kernel updates during training

# ---------- table_stepcount.tex ----------
with open(os.path.join(PRD, 'table_stepcount.tex'), 'w') as f:
    f.write(r"""\begin{tabular}{lcc}
\hline\hline
quantity (hardware-independent) & NE-MCMC & SNF \\
\hline
\multicolumn{3}{l}{\emph{Training (per grid cell)}}\\
\quad optimizer (gradient) steps & --- & %d \\
\quad batch size & --- & %d \\
\quad MC-kernel updates (detached) & --- & $%s$ \\
\hline
\multicolumn{3}{l}{\emph{Sampling (per generated configuration)}}\\
\quad annealing steps $n_{\rm step}$ & %d & %d \\
\quad MC-kernel (NED) updates & %d & %d \\
\quad full lattice sweeps ($1{+}n_{\rm or}$ each) & %d & %d \\
\quad deterministic O(2) smearing layers & 0 & %d \\
\hline\hline
\end{tabular}
""" % (opt_steps, batch, r"%.1f\times10^{5}" % (train_ned / 1e5),
       n_step, n_step, n_step, n_step,
       sweeps_per_cfg, sweeps_per_cfg, smear_layers_cfg))

# ---------- table_tau_int.tex ----------
# Errors are delete-one-chain jackknife, not the Madras-Sokal analytic formula:
# the latter assumes a linear primary observable and underestimates the error on
# tau_int(chi) by up to an order of magnitude.
acc_src = json.load(open('tau_int_chains.json'))
res = json.load(open('tau_int_reanalysis.json'))


def _pm(v, e):
    """value(err) with the error carried to two significant digits."""
    if not (e > 0) or not np.isfinite(e):
        return f"{v:.2f}"
    ex = int(np.floor(np.log10(e)))
    dec = max(0, 1 - ex)
    err2 = int(round(e / 10.0 ** (ex - 1)))
    if err2 >= 100:
        err2 //= 10
        dec = max(0, dec - 1)
    return f"{v:.{dec}f}({err2})"


def _cell(o):
    """Format one tau_int entry, demoting it to a lower bound when the Gamma
    sum has not converged inside the available chain length."""
    R = len(o['single_chain']['values'])
    n_per_chain = o['N'] // R
    capped = o['single_chain']['n_window_capped'] / R
    if o['W'] > n_per_chain / 10 or capped > 0.25:
        return rf"$\gtrsim {o['tau_int']:.0f}^{{\dagger}}$", True
    return _pm(o['tau_int'], o.get('dtau_jackknife', float('nan'))), False


rows, any_unresolved = [], False
for Ls in sorted(res, key=int):
    r = res[Ls]
    cells = []
    for arm, obs in (('local', 'mag'), ('snf_imh', 'mag'),
                     ('local', 'chi'), ('snf_imh', 'chi')):
        txt, unres = _cell(r[arm][obs])
        cells.append(txt)
        any_unresolved |= unres
    rows.append((int(Ls), cells, acc_src[Ls]['snf_acc']))

with open(os.path.join(PRD, 'table_tau_int.tex'), 'w') as f:
    f.write(r"""\begin{tabular}{cccccc}
\hline\hline
 & \multicolumn{2}{c}{$\tau_{\rm int}(|m|)$} & \multicolumn{2}{c}{$\tau_{\rm int}(\chi)$} & SNF-IMH \\
$L$ & local & SNF-IMH & local & SNF-IMH & acceptance \\
\hline
""")
    for L, cells, acc in rows:
        f.write(f"{L} & {cells[0]} & {cells[1]} & {cells[2]} & {cells[3]} "
                f"& {acc:.2f} \\\\\n")
    f.write(r"""\hline\hline
\end{tabular}
""")
if any_unresolved:
    print('  tau_int: entries marked with a dagger are truncation-limited lower '
          'bounds (automatic window exceeds one tenth of the chain length, or '
          'more than a quarter of the single-chain windows hit the cap)')

# ---------- table_diag_errors.tex ----------
def best_cell(L):
    fn = f'eval_physics_L{L}.json'
    if not os.path.exists(fn):
        return None
    cells = json.load(open(fn))['cells']
    return max(cells.values(), key=lambda c: c.get('SNF', {}).get('ESS_frac', 0))

with open(os.path.join(PRD, 'table_diag_errors.tex'), 'w') as f:
    f.write(r"""\begin{tabular}{ccccccc}
\hline\hline
$L$ & $\mathrm{ESS}_{\rm frac}$ & $\mathrm{var}(W)$ & $E/V$ & $\langle|m|\rangle$ & $\chi$ & $C_v$ \\
\hline
""")
    for L in [16, 32, 64, 128]:
        c = best_cell(L)
        if c is None:
            continue
        s = c['SNF']
        f.write(f"{L} & {s['ESS_frac']:.3f} & {s['W_var']:.2f} & "
                f"{s['energy']:.5f}({s['energy_err']*1e5:.0f}) & "
                f"{s['mag']:.4f}({s['mag_err']*1e4:.0f}) & "
                f"{s['chi']:.3f}({s['chi_err']*1e3:.0f}) & "
                f"{s['cv']:.4f}({s['cv_err']*1e4:.0f}) \\\\\n")
    f.write(r"""\hline\hline
\end{tabular}
""")

print('wrote table_stepcount.tex, table_tau_int.tex, table_diag_errors.tex to', PRD)
print(f'  config: opt_steps={opt_steps}, sweeps/cfg={sweeps_per_cfg}, '
      f'smear_layers/cfg={smear_layers_cfg}, train_ned={train_ned:.3e}')
