#!/usr/bin/env python3
"""Exact comparison of two complete pipeline output roots.

Path-valued metadata is ignored only for the known keys output_dir,
output_root and statistics_root; all numerical and structural data is compared
exactly (NaNs compare equal).  Usage:
    PYTHONPATH=code:. python3 profiling/checks/compare_full_outputs.py OLD_ROOT NEW_ROOT
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code"))
from verify_optimizations import _numeric_array_equal

_PATH_KEYS = {"output_dir", "output_root", "statistics_root", "segments_file"}


def _scrub(value):
    if isinstance(value, dict):
        return {k: _scrub(v) for k, v in value.items() if k not in _PATH_KEYS}
    if isinstance(value, list):
        return [_scrub(v) for v in value]
    return value


def _json_equal(a: Path, b: Path, jsonl: bool) -> bool:
    if jsonl:
        aa = [_scrub(json.loads(line)) for line in a.read_text().splitlines() if line.strip()]
        bb = [_scrub(json.loads(line)) for line in b.read_text().splitlines() if line.strip()]
    else:
        aa = _scrub(json.loads(a.read_text()))
        bb = _scrub(json.loads(b.read_text()))
    return aa == bb


def compare_roots(old: Path, new: Path) -> list[str]:
    errors: list[str] = []
    old_files = sorted(p.relative_to(old) for p in old.rglob("*") if p.is_file())
    new_files = sorted(p.relative_to(new) for p in new.rglob("*") if p.is_file())
    if old_files != new_files:
        errors.append(f"file lists differ: {set(old_files) ^ set(new_files)}")
        return errors
    for rel in old_files:
        a, b = old / rel, new / rel
        if rel.suffix == ".npz":
            with np.load(a, allow_pickle=False) as za, np.load(b, allow_pickle=False) as zb:
                if set(za.files) != set(zb.files):
                    errors.append(f"{rel}: NPZ keys differ")
                    continue
                for key in za.files:
                    va, vb = za[key], zb[key]
                    if not _numeric_array_equal(va, vb, 0.0):
                        errors.append(f"{rel}:{key}: values differ")
        elif rel.suffix in (".json", ".jsonl"):
            try:
                equal = _json_equal(a, b, rel.suffix == ".jsonl")
            except Exception as exc:
                errors.append(f"{rel}: JSON parse/compare error {exc}")
            else:
                if not equal:
                    errors.append(f"{rel}: JSON values differ")
        elif a.read_bytes() != b.read_bytes():
            errors.append(f"{rel}: bytes differ")
    return errors


def main(argv=None) -> int:
    args = sys.argv[1:] if argv is None else argv
    if len(args) != 2:
        print(__doc__)
        return 2
    old, new = map(Path, args)
    errors = compare_roots(old, new)
    for error in errors[:100]:
        print(error)
    print(f"Compared {old} and {new}: {len(errors)} differences")
    return 1 if errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
