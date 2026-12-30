#!/usr/bin/env python3
"""Validate the 26 assembled SZS files and report their course KMP/KCL members."""
from __future__ import annotations

import gc
import json
from pathlib import Path

from kcl_parser.kcl_extract import list_arc_files

ROOT = Path(__file__).resolve().parents[1]
INPUT = ROOT / "inputs" / "szs_26"
MANIFEST = ROOT / "inputs" / "szs_26" / "download_manifest.json"


def main() -> int:
    downloads = json.loads(MANIFEST.read_text(encoding="utf-8"))
    expected = {record["name"]: record for record in downloads["records"]}
    files = sorted(INPUT.glob("*.szs"))
    records = []
    errors = []
    for path in files:
        name = path.stem
        record = {"track": name, "path": str(path), "size": path.stat().st_size}
        try:
            arc_files, arc = list_arc_files(path.read_bytes())
            paths = [item[0] for item in arc_files]
            course_kcls = [p for p in paths if p.lower().endswith("course.kcl")]
            course_kmps = [p for p in paths if p.lower().endswith("course.kmp")]
            kmps = [p for p in paths if p.lower().endswith(".kmp")]
            kcls = [p for p in paths if p.lower().endswith(".kcl")]
            record.update({
                "arc_file_count": len(paths),
                "kmp_paths": kmps,
                "kcl_paths": kcls,
                "course_kmp": course_kmps,
                "course_kcl": course_kcls,
            })
            if name not in expected:
                record["error"] = "not present in download manifest"
            elif not course_kmps:
                record["error"] = f"no course.kmp (KMP files: {kmps})"
            elif len(course_kcls) != 1:
                record["error"] = f"expected one course.kcl, found {course_kcls}"
            else:
                source_hash = expected[name].get("sha256")
                import hashlib
                actual_hash = hashlib.sha256(path.read_bytes()).hexdigest()
                if source_hash != actual_hash:
                    record["error"] = "SHA-256 differs from download manifest"
            if record.get("error"):
                errors.append(record)
        except Exception as exc:
            record["error"] = f"{type(exc).__name__}: {exc}"
            errors.append(record)
        records.append(record)
        print(f"{name}: KMP={record.get('course_kmp')} KCL={record.get('course_kcl')} "
              f"error={record.get('error')}", flush=True)
        del arc
        gc.collect()
    missing = sorted(set(expected) - {path.stem for path in files})
    if missing:
        errors.append({"track": "missing files", "tracks": missing})
    report = {
        "expected_tracks": 26,
        "archive_count": len(files),
        "valid_count": len(files) - len([r for r in records if r.get("error")]),
        "records": records,
        "errors": errors,
        "missing": missing,
    }
    output = INPUT / "archive_validation.json"
    output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({k: report[k] for k in ("expected_tracks", "archive_count", "valid_count", "missing")}, indent=2))
    print(f"errors={len(errors)} report={output}")
    return 1 if errors or len(files) != 26 else 0


if __name__ == "__main__":
    raise SystemExit(main())
