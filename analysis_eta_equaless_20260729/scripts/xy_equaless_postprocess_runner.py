#!/usr/bin/env python3
"""Compatibility runner for xy_equaless_postprocess.py.

The analysis script records argparse Paths in provenance.  Python's standard
JSON encoder does not serialize pathlib.Path by default, so this runner adds a
Path-safe default without changing any analysis logic or raw inputs.
"""

from __future__ import annotations

import json
import runpy
from pathlib import Path


_json_dump = json.dump


def _path_safe_dump(obj, fp, *args, **kwargs):
    kwargs.setdefault("default", lambda value: str(value) if isinstance(value, Path) else repr(value))
    return _json_dump(obj, fp, *args, **kwargs)


json.dump = _path_safe_dump

runpy.run_path(
    r"D:\thermohmcsnf2d\xy_snf\analysis_eta_equaless_20260729\scripts"
    r"\xy_equaless_postprocess.py",
    run_name="__main__",
)
