import os, json
res = json.load(open('eta_fixed_bkt.json'))
Ls = sorted(int(k) for k in res if str(k).isdigit())
PRD = 'figures_prd'

def fmt(v, e, nd=3):
    return f"{v:.{nd}f}({e*10**nd:.0f})"

with open(os.path.join(PRD, 'table_eta.tex'), 'w') as f:
    f.write(r"""\begin{tabular}{c|ccc|ccc}
\hline\hline
 & \multicolumn{3}{c|}{SNF} & \multicolumn{3}{c}{NE-MCMC} \\
$L$ & $\chi$ & $\langle|m|\rangle$ & ESS & $\chi$ & $\langle|m|\rangle$ & ESS \\
\hline
""")
    for L in Ls:
        s = res[str(L)]['snf']; n = res[str(L)]['ne']
        f.write(f"{L} & {fmt(s['chi'],s['chi_err'])} & {fmt(s['mag'],s['mag_err'],4)} & "
                f"{s['ess_frac']:.3f} & {fmt(n['chi'],n['chi_err'])} & "
                f"{fmt(n['mag'],n['mag_err'],4)} & {n['ess_frac']:.3f} \\\\\n")
    f.write(r"""\hline\hline
\end{tabular}
""")
print('wrote', os.path.join(PRD, 'table_eta.tex'))
