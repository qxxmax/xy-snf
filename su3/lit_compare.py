r"""Literature comparison for the 2D SU(3) PCM scan (Part 3).

Anchors, converted to THIS package's conventions
    S = -(beta/3) sum_{x,mu} Re Tr(U^dag U'),  E in [-1,1],
    G(x) = (1/3)<Re Tr(U_0^dag U_x)>, chi = sum_x G(x), xi_2nd from (chi/F - 1).

[RV]  Rossi & Vicari, "Two-dimensional SU(N)xSU(N) chiral models on the
      lattice", Phys. Rev. D 49 (1994) 1621 (hep-lat/9307014), Table 1 (N=3).
      Their action S = -2 beta_RV N sum Re Tr => beta_here = 6 N beta_RV
      = 18 beta_RV.  Their E is per-link with E(ordered)=1 and equals
      1 - E_here ... explicitly E_RV = 1 - <(1/N)ReTr> = 1 - E_here.
      Their chi_m and xi_G match our chi and xi_2nd definitions exactly
      (their G has the 1/N).
[MPS] Mana, Pelissetto, Sokal (via hep-lat/9602015 letter; long paper
      Phys. Rev. D 55 (1997) 3674), raw Table at matching (beta, L).
      Their H = -beta_MPS sum Re tr(U^dag U') => beta_here = 3 beta_MPS.
      Their E_F = (1/N)<tr(U_e^dag U_0)> = E_here.  Their G_F carries NO 1/N
      (E_F = G_F(e)/N), so chi_here = chi_MPS / 3; xi is normalization-free.

Both conversions were verified against the papers' own weak-coupling series:
RV Eq.(8) gives 1 - E = (N^2-1)/(4N beta_here) = 2/beta_here for N=3, matching
our derived leading order, and similarly for MPS Eq.(3.1).

Run after the scan:  python -m su3.lit_compare
"""
import glob
import json
import math
import os

from su3.util import bootstrap, save_json, OUT_DIR

bootstrap()

# beta_here, L, source, E(err), chi(err), xi(err)
ANCHORS = [
    (4.05, 24, "RV Table1 b=0.225", 0.37181, 0.00012, 9.15, 0.03, 1.87, 0.02),
    (4.50, 30, "RV Table1 b=0.25", 0.44411, 0.00004, 19.09, 0.04, 3.027, 0.014),
    (4.80, 32, "MPS raw b=1.60", 0.4912228, 0.0000772, 35.3933, 0.1533, 4.4534, 0.0233),
    (4.95, 32, "MPS raw b=1.65", 0.5132461, 0.0001078, 49.7713, 0.3607, 5.5139, 0.0420),
    (5.10, 32, "MPS raw b=1.70", 0.5341336, 0.0000884, 71.4197, 0.4160, 6.9353, 0.0386),
]


def main():
    rows = []
    for beta, L, src, E, Ee, chi, chie, xi, xie in ANCHORS:
        fn = os.path.join(OUT_DIR, f"scan_L{L}_b{beta:.3f}_or1.json")
        if not glob.glob(fn):
            print(f"missing {fn}, skipping")
            continue
        with open(fn, encoding="utf-8") as f:
            d = json.load(f)
        row = {"beta": beta, "L": L, "source": src}
        for key, mine, mine_err, lit, lit_err in (
                ("E", d["E"], d["E_err"], E, Ee),
                ("chi", d["chi"], d["chi_err"], chi, chie),
                ("xi2nd", d["xi2nd"], d["xi2nd_err"], xi, xie)):
            pull = (mine - lit) / math.sqrt(mine_err ** 2 + lit_err ** 2)
            row[key] = {"mine": mine, "mine_err": mine_err,
                        "lit": lit, "lit_err": lit_err, "pull": round(pull, 2)}
        rows.append(row)
        print(f"beta={beta} L={L} [{src}]")
        for key in ("E", "chi", "xi2nd"):
            r = row[key]
            print(f"  {key:>5}: mine {r['mine']:.6g} +- {r['mine_err']:.2g}   "
                  f"lit {r['lit']:.6g} +- {r['lit_err']:.2g}   pull {r['pull']:+.2f}")
    save_json("lit_compare.json", {"rows": rows})


if __name__ == "__main__":
    main()
