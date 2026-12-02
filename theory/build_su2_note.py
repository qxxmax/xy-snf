"""Build + audit driver for the archive note su2_note.tex.

Runs the canonical clean build (pdflatex, bibtex, pdflatex x2), then parses
the log/blg and cross-audits citations, references, and the merged
bibliography.  CPU only, no GPU, RAM negligible.  Never touches any process.

Usage:  python build_su2_note.py            (from anywhere)

Created 2026-08-13 (TeX integration round).  New file; edits nothing owned
by other agents.
"""
import json
import os
import re
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
JOB = "su2_note"
INPUT_TEX = ["cluster_obstruction.tex", "transport_su2.tex",
             "transport_sun.tex", "gap_closure.tex"]
WRAPPER_OWNED = [JOB + ".tex", JOB + ".bib", "fig_zgap.py",
                 "table_threeway.tex", "appendixH_pending_fill.tex",
                 "build_su2_note.py"]
# labels resolved wrapper-side from the companion manuscript's .aux
FALLBACK_LABELS = {"eq:angular-transport", "eq:jacobian", "eq:kernel-heat",
                   "eq:snf-work", "app:map-proof"}


def check_bytes(path):
    with open(path, "rb") as f:
        raw = f.read()
    ok_utf8 = True
    try:
        raw.decode("utf-8")
    except UnicodeDecodeError:
        ok_utf8 = False
    return {"file": os.path.basename(path), "bytes": len(raw),
            "null_bytes": raw.count(b"\x00"), "utf8": ok_utf8,
            "bom": raw.startswith(b"\xef\xbb\xbf")}


def run(cmd):
    p = subprocess.run(cmd, cwd=HERE, capture_output=True, text=True,
                       encoding="utf-8", errors="replace")
    return p.returncode, (p.stdout or "") + (p.stderr or "")


def strip_comments(text):
    out = []
    for line in text.splitlines():
        out.append(re.sub(r"(?<!\\)%.*$", "", line))
    return "\n".join(out)


def main():
    report = {"encoding_checks": [], "passes": [], "stats": {}, "audit": {}}

    # -- 0. encoding sanity on everything this round wrote or depends on --
    for name in WRAPPER_OWNED + INPUT_TEX:
        path = os.path.join(HERE, name)
        if os.path.exists(path):
            report["encoding_checks"].append(check_bytes(path))

    # -- 1. clean --------------------------------------------------------
    removed = []
    for ext in (".aux", ".bbl", ".blg", ".log", ".out", ".pdf", ".toc",
                "Notes.bib"):
        p = os.path.join(HERE, JOB + ext)
        if os.path.exists(p):
            os.remove(p)
            removed.append(os.path.basename(p))
    report["cleaned"] = removed

    # -- 2. build: pdflatex, bibtex, pdflatex, pdflatex -------------------
    seq = [(["pdflatex", "-interaction=nonstopmode", JOB + ".tex"], "pdflatex#1"),
           (["bibtex", JOB], "bibtex"),
           (["pdflatex", "-interaction=nonstopmode", JOB + ".tex"], "pdflatex#2"),
           (["pdflatex", "-interaction=nonstopmode", JOB + ".tex"], "pdflatex#3")]
    for cmd, tag in seq:
        rc, out = run(cmd)
        tail = "\n".join(out.splitlines()[-12:])
        report["passes"].append({"pass": tag, "rc": rc, "tail": tail})

    # If labels still moved on the last pass (page-boundary drift), settle
    # with up to two extra passes and record which aux lines changed.
    def _log():
        p = os.path.join(HERE, JOB + ".log")
        return open(p, encoding="utf-8", errors="replace").read() \
            if os.path.exists(p) else ""

    def _aux():
        p = os.path.join(HERE, JOB + ".aux")
        return open(p, encoding="utf-8", errors="replace").read().splitlines() \
            if os.path.exists(p) else []

    extra = 0
    while ("Rerun to get" in _log() or "Please rerun" in _log()) and extra < 2:
        extra += 1
        before = set(_aux())
        rc, out = run(["pdflatex", "-interaction=nonstopmode", JOB + ".tex"])
        after = set(_aux())
        diff = sorted(before.symmetric_difference(after))[:20]
        report["passes"].append({"pass": "pdflatex#extra%d" % extra, "rc": rc,
                                 "aux_lines_changed": diff})

    # -- 3. parse final log ------------------------------------------------
    logpath = os.path.join(HERE, JOB + ".log")
    log = open(logpath, encoding="utf-8", errors="replace").read() \
        if os.path.exists(logpath) else ""
    pages = re.search(r"Output written on .*?\((\d+) pages", log)
    errors = [ln for ln in log.splitlines() if ln.startswith("!")]
    overfull = [ln for ln in log.splitlines()
                if ln.startswith("Overfull \\hbox") or ln.startswith("Overfull \\vbox")]
    undef_ref = sorted(set(re.findall(
        r"LaTeX Warning: Reference `([^']+)' .*?undefined", log)))
    undef_cite = sorted(set(re.findall(
        r"Citation `([^']+)' .*?undefined", log)))
    multiply = [ln for ln in log.splitlines() if "multiply" in ln.lower()]
    badanchor = [ln for ln in log.splitlines()
                 if "pdfTeX warning (dest)" in ln]
    rerun = ("Rerun to get" in log) or ("Please rerun" in log)
    report["stats"] = {
        "pages": int(pages.group(1)) if pages else None,
        "error_lines": errors,
        "n_errors": len(errors),
        "overfull_boxes": overfull,
        "n_overfull": len(overfull),
        "undefined_references": undef_ref,
        "undefined_citations": undef_cite,
        "multiply_defined": multiply,
        "bad_pdf_anchors": badanchor,
        "needs_rerun": rerun,
    }

    # -- 4. bibtex diagnostics --------------------------------------------
    blgpath = os.path.join(HERE, JOB + ".blg")
    if os.path.exists(blgpath):
        blg = open(blgpath, encoding="utf-8", errors="replace").read()
        report["bibtex"] = {
            "warnings": [ln for ln in blg.splitlines() if ln.startswith("Warning--")],
            "errors": [ln for ln in blg.splitlines()
                       if "I couldn't" in ln or "I found no" in ln
                       or ln.startswith("---")],
        }

    # -- 5. citation / reference / bib cross-audit ------------------------
    src = ""
    for name in INPUT_TEX:
        src += strip_comments(open(os.path.join(HERE, name),
                                   encoding="utf-8", errors="replace").read()) + "\n"
    cites = set()
    for arg in re.findall(r"\\cite\{(.*?)\}", src, flags=re.S):
        for k in re.split(r"[,\s]+", arg.strip()):
            if k:
                cites.add(k)
    labels = set(re.findall(r"\\label\{([^}]*)\}", src))
    refs = set(re.findall(r"\\(?:eqref|ref|pageref)\{([^}]*)\}", src))
    bib = open(os.path.join(HERE, JOB + ".bib"),
               encoding="utf-8", errors="replace").read()
    bib = strip_comments(bib)
    bibkeys = re.findall(r"@\w+\s*\{\s*([^,\s]+)\s*,", bib)
    dupkeys = sorted({k for k in bibkeys if bibkeys.count(k) > 1})
    # same-work-different-key detection via doi / eprint
    ids = {}
    for m in re.finditer(r"@\w+\s*\{\s*([^,\s]+)\s*,(.*?)\n\}", bib, flags=re.S):
        key, body = m.group(1), m.group(2)
        for fld in ("doi", "eprint"):
            fm = re.search(fld + r"\s*=\s*\{([^}]*)\}", body)
            if fm:
                ids.setdefault(fld + ":" + fm.group(1).strip().lower(), []).append(key)
    id_collisions = {i: ks for i, ks in ids.items() if len(set(ks)) > 1}
    report["audit"] = {
        "n_cite_keys_used": len(cites),
        "cites_missing_from_bib": sorted(cites - set(bibkeys)),
        "bib_entries_never_cited": sorted(set(bibkeys) - cites),
        "duplicate_bib_keys": dupkeys,
        "doi_or_eprint_collisions": id_collisions,
        "refs_unresolved_locally": sorted(refs - labels - FALLBACK_LABELS),
        "fallback_labels_actually_used": sorted(refs & FALLBACK_LABELS),
        "n_labels_defined": len(labels),
    }

    print(json.dumps(report, indent=1))
    zero = (report["stats"]["n_errors"] == 0
            and not report["stats"]["undefined_references"]
            and not report["stats"]["undefined_citations"]
            and report["stats"]["n_overfull"] == 0)
    print("BUILD-VERDICT:", "ALL-ZERO" if zero else "NOT-ZERO")
    return 0


if __name__ == "__main__":
    sys.exit(main())
