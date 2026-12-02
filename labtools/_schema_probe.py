import json
import os
import sys

ROOTS = [
    r"E:\xy_snf_refs_20260812",
    r"D:\thermohmcsnf2d\xy_snf\analysis_eta_equaless_20260729",
    r"D:\thermohmcsnf2d\xy_snf\analysis_submission_closure_20260809",
    r"D:\thermohmcsnf2d\xy_snf\sector_analysis\out",
    r"D:\thermohmcsnf2d\xy_snf\reports",
    r"D:\thermohmcsnf2d\xy_snf\sun_demo\out",
    r"C:\Users\mxq\Desktop\eft\output\transfer\xy_snf_portable_20260811_v1\data",
]
SAMPLES = [
    r"D:\thermohmcsnf2d\xy_snf\eval_physics_L128.json",
    r"D:\thermohmcsnf2d\xy_snf\physics_L128_bt1.120_g0.100.json",
    r"D:\thermohmcsnf2d\xy_snf\eta_channels.json",
    r"D:\thermohmcsnf2d\xy_snf\matrix_o2_L128.json",
    r"D:\thermohmcsnf2d\xy_snf\tau_int_chains.json",
    r"D:\thermohmcsnf2d\xy_snf\receptive_field_scaling.json",
    r"D:\thermohmcsnf2d\xy_snf\configs_eta_equaless_20260728\manifest.json",
    r"D:\thermohmcsnf2d\xy_snf\configs_eta_v2\summary_L128_snf.json",
    r"D:\thermohmcsnf2d\xy_snf\matrix_v3_L96_ada.json",
]


def shape(o, depth=0, maxd=3):
    if depth > maxd:
        return "..."
    if isinstance(o, dict):
        ks = list(o)
        out = {}
        for k in ks[:14]:
            out[k] = shape(o[k], depth + 1, maxd)
        if len(ks) > 14:
            out["...(%d more)" % (len(ks) - 14)] = ""
        return out
    if isinstance(o, list):
        return ["list[%d]" % len(o)] + ([shape(o[0], depth + 1, maxd)] if o else [])
    return type(o).__name__


def show(p):
    try:
        d = json.load(open(p, encoding="utf-8"))
    except Exception as e:
        print("  !!", p, e)
        return
    print("#### " + p)
    print(json.dumps(shape(d), indent=1, ensure_ascii=False)[:2600])
    print()


for p in SAMPLES:
    if os.path.exists(p):
        show(p)

for r in ROOTS:
    if not os.path.isdir(r):
        continue
    seen = 0
    for dp, dn, fn in os.walk(r):
        dn[:] = [d for d in dn if d != "__pycache__"]
        for f in sorted(fn):
            if f.endswith(".json") and seen < 3:
                show(os.path.join(dp, f))
                seen += 1
