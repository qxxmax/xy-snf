import json
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
XY = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import diagnostics as D  # noqa: E402

print("=== sector_results eq128 vs v2_128")
p = os.path.join(XY, "sector_analysis", "out", "sector_results.json")
d = json.load(open(p, encoding="utf-8"))
print(" top keys:", list(d))
for k in ("eq128", "v2_128"):
    if k in d:
        n = d[k]
        flat = {kk: vv for kk, vv in n.items()
                if not isinstance(vv, (list, dict))}
        print(" --", k, json.dumps(flat, indent=1)[:900])

print("\n=== tau_int / drift on ref_wolff_L128_b1.12 fixture")
z = np.load(os.path.join(HERE, "fixtures", "ref_wolff_L128_b1.12_atoms.npz"))
nm, nc = int(z["n_meas"]), int(z["n_chains"])
V = 128 * 128
E = (-(z["Ax"] + z["Ay"]) / V).reshape(nm, nc)
M = np.hypot(z["mx"], z["my"]).reshape(nm, nc)
print(" n_meas", nm, "n_chains", nc)
for name, s in (("energy", E), ("mag", M)):
    t, W = D.tau_int_gamma(s)
    print("  tau_int_gamma %-7s = %.12f  W=%d" % (name, t, W))
    dc = D.drift_check(s)
    print("   drift z_quarter=%.10f z_trend=%.10f z_half=%.10f"
          % (dc["z_quarter"], dc["z_trend"], dc["z_half"]))
jp = r"E:\xy_snf_refs_20260812\ref_wolff_L128_b1.12.json"
if os.path.exists(jp):
    jj = json.load(open(jp, encoding="utf-8"))
    print("  stored:", json.dumps(jj["tau_int"]))
    print("  stored central:", json.dumps(jj["central"]))
    print("  stored jk:", json.dumps(jj["err_chain_jackknife"]))

print("\n=== chain_jackknife cross-check vs stored err_chain_jackknife")
lo = np.load(os.path.join(HERE, "fixtures", "ref_localor_L128_b1.12_atoms.npz"))
nm2, nc2 = int(lo["n_meas"]), int(lo["n_chains"])
link = (lo["Ax"] + lo["Ay"]).reshape(nm2, nc2)
Mag = np.hypot(lo["mx"], lo["my"]).reshape(nm2, nc2)
cols = np.stack([link, Mag, Mag * Mag, link * link], axis=-1)   # (nm, nc, 4)
S = cols.sum(axis=0)                                            # (nc, 4)
beta = 1.12
c_e, e_e = D.chain_jackknife(S, nm2, lambda m: -m[0] / V)
c_m, e_m = D.chain_jackknife(S, nm2, lambda m: m[1])
c_c, e_c = D.chain_jackknife(S, nm2,
                             lambda m: beta * V * (m[2] - m[1] * m[1]))
c_v, e_v = D.chain_jackknife(S, nm2,
                             lambda m: beta ** 2 / V * (m[3] - m[0] * m[0]))
print("  energy %.10f +/- %.6e" % (c_e, e_e))
print("  mag    %.10f +/- %.6e" % (c_m, e_m))
print("  chi    %.10f +/- %.6e" % (c_c, e_c))
print("  cv     %.10f +/- %.6e" % (c_v, e_v))
b_c, b_e = D.chain_bootstrap(S, nm2,
                             lambda m: beta * V * (m[2] - m[1] * m[1]),
                             n_boot=200, seed=20260812)
print("  chi chain_bootstrap err %.6e" % b_e)
jp2 = r"E:\xy_snf_refs_20260812\ref_localor_L128_b1.12.json"
if os.path.exists(jp2):
    jj = json.load(open(jp2, encoding="utf-8"))
    print("  stored central:", json.dumps(jj["central"]))
    print("  stored jk    :", json.dumps(jj["err_chain_jackknife"]))
    print("  stored boot  :", json.dumps(jj["err_chain_bootstrap"]))

print("\n=== su2 / su3 import surface")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
sys.path.insert(0, os.path.join(XY, "su2"))
sys.path.insert(0, os.path.join(XY, "su3"))
sys.path.insert(0, XY)
import inspect  # noqa: E402
try:
    import transport_su2 as t2
    print(" transport_su2 ok:", [n for n in dir(t2) if not n.startswith("_")][:24])
    import tests_transport_su2 as T2
    print(" tests_transport_su2 ok:",
          [n for n in dir(T2) if n.startswith(("test_", "make_", "random_",
                                               "tangent", "to_matrix"))])
    print("  make_transports sig:", inspect.signature(T2.make_transports))
    print("  test_inverse sig:", inspect.signature(T2.test_inverse))
except Exception as e:
    print(" su2 import FAILED:", repr(e))
try:
    import transport_su3 as t3
    print(" transport_su3 ok:", [n for n in dir(t3) if not n.startswith("_")][:30])
    print("  su_polar sig:", inspect.signature(t3.su_polar))
    print("  random_su sig:", inspect.signature(t3.random_su))
    import tests_transport_su3 as T3
    print(" tests_transport_su3 ok:",
          [n for n in dir(T3) if n.startswith("test_")][:24])
except Exception as e:
    print(" su3 import FAILED:", repr(e))
try:
    import pcm
    print(" su2.pcm ok:", inspect.signature(pcm.xi_2nd))
    from su3 import pcm3
    print(" su3.pcm3 ok:", inspect.signature(pcm3.xi_second))
except Exception as e:
    print(" pcm import FAILED:", repr(e))
