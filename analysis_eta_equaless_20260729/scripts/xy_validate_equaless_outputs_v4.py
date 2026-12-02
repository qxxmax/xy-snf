"""Read-only validation of the XY equal-ESS postprocessing packet."""

from __future__ import annotations

import csv
import json
import math
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image


def main() -> int:
    base = Path(sys.argv[1])
    expected_png = [
        "fig_equaless_main.png",
        "fig_equaless_observables.png",
        "fig_L128_weight_stability.png",
        "fig_helicity_resampled.png",
    ]
    expected_pdf = [name.removesuffix(".png") + ".pdf" for name in expected_png]

    provenance = json.loads((base / "provenance.json").read_text(encoding="utf-8"))
    results = json.loads((base / "equaless_results.json").read_text(encoding="utf-8"))
    rows = list(csv.DictReader((base / "observables_all_views.csv").open(encoding="utf-8")))

    inputs = provenance["inputs"]
    assert len(inputs) == 31
    assert all(re.fullmatch(r"[0-9a-f]{64}", item["sha256"]) for item in inputs)
    assert all(Path(item["path"]).is_file() for item in inputs)
    assert all(Path(item["path"]).stat().st_size == item["bytes"] for item in inputs)
    assert all(item["zip_crc_prevalidated"] is True for item in inputs)
    assert results["primary_view"] == "equaless_terminal"
    assert set(results["helicity_resampling_diagnostic"]) == {"16", "32", "64", "128"}
    assert len(rows) == 12

    non_finite: list[str] = []

    def check_finite(value: object, location: str = "root") -> None:
        if isinstance(value, dict):
            for key, item in value.items():
                check_finite(item, f"{location}.{key}")
        elif isinstance(value, list):
            for index, item in enumerate(value):
                check_finite(item, f"{location}[{index}]")
        elif isinstance(value, float) and not math.isfinite(value):
            non_finite.append(location)

    check_finite(results)
    allowed_non_finite = {
        f"root.views.{view}.{size}.{observable}_err_chunk"
        for view in ("all_terminal", "equaless_terminal", "equaless_pre_tail")
        for size in ("16", "32", "64")
        for observable in ("mag", "energy", "chi", "cv", "vortex")
    } | {
        f"root.fits.{view}.fixed_eta_1_4.eta_c_correlation"
        for view in ("equaless_terminal", "all_terminal", "equaless_pre_tail")
    }
    assert set(non_finite) <= allowed_non_finite, non_finite

    with np.load(base / "fit_bootstrap_samples.npz", allow_pickle=False) as bootstrap:
        bootstrap_arrays = {
            key: {"shape": list(bootstrap[key].shape), "dtype": str(bootstrap[key].dtype)}
            for key in bootstrap.files
        }
        assert bootstrap_arrays
        assert all(np.isfinite(bootstrap[key]).all() for key in bootstrap.files)

    pngs = {}
    for name in expected_png:
        path = base / name
        assert path.stat().st_size > 0
        with Image.open(path) as image:
            image.verify()
        with Image.open(path) as image:
            pngs[name] = {"size": list(image.size), "mode": image.mode, "bytes": path.stat().st_size}

    pdfs = {}
    for name in expected_pdf:
        path = base / name
        assert path.stat().st_size > 0
        completed = subprocess.run(
            ["pdfinfo", str(path)],
            check=True,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        page_match = re.search(r"^Pages:\s+(\d+)", completed.stdout, flags=re.MULTILINE)
        assert page_match and int(page_match.group(1)) > 0
        pdfs[name] = {"pages": int(page_match.group(1)), "bytes": path.stat().st_size}

    output = {
        "status": "VALIDATION_COMPLETE",
        "input_count": len(inputs),
        "sha256_count": len(inputs),
        "csv_rows": len(rows),
        "bootstrap_arrays": bootstrap_arrays,
        "pngs": pngs,
        "pdfs": pdfs,
        "primary_view": results["primary_view"],
        "expected_non_finite_diagnostics": non_finite,
    }
    print(json.dumps(output, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
