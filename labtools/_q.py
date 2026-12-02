import json
import sys

d = json.load(open(r"D:\thermohmcsnf2d\xy_snf\labtools\_survey_out\survey.json",
                   encoding="utf-8"))
c = d["census"]
keys = sys.argv[1:] or list(c)
for k in keys:
    v = c.get(k, [])
    print("=== %s : %d files" % (k, len(v)))
    for r in v[:22]:
        print("   %4d  %s" % (r["n"], r["path"]))
    print()
