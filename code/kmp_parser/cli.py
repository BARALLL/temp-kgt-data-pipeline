"""Command line interface.

Examples::

    # Extract every .szs under inputs/szs/ into a JSONL file (multithreaded)
    python -m mkwtool extract inputs/szs/ -o inputs/out.jsonl

    # Inspect a single track
    python -m mkwtool info inputs/szs/Comet_Starway.szs

"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from typing import List

from .extract import extract_track

TRACK_SUFFIXES = (".szs", ".arc", ".kmp")


def _collect_inputs(patterns: List[str], suffixes) -> List[str]:
    files: List[str] = []
    seen = set()
    for p in patterns:
        if os.path.isdir(p):
            for root, _dirs, names in os.walk(p):
                for name in sorted(names):
                    if name.lower().endswith(suffixes):
                        full = os.path.join(root, name)
                        if full not in seen:
                            seen.add(full)
                            files.append(full)
        else:
            if p not in seen:
                seen.add(p)
                files.append(p)
    return sorted(files)


def _worker(path: str) -> dict:
    try:
        return extract_track(path)
    except Exception as exc:  # never kill the batch
        return {"source": path, "error": f"unhandled {type(exc).__name__}: {exc}"}


def _json_safe(obj):
    """Replace non-finite floats (NaN/inf) with None so JSON stays valid."""
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, dict):
        return {k: _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_safe(v) for v in obj]
    return obj


def cmd_extract(args) -> int:
    files = _collect_inputs(args.inputs, TRACK_SUFFIXES)
    if args.limit:
        files = files[:args.limit]
    if not files:
        print("no input files found", file=sys.stderr)
        return 2

    out_fh = sys.stdout if args.output == "-" else open(args.output, "w", encoding="utf-8")
    workers = args.workers if args.workers > 0 else (os.cpu_count() or 1)

    start = time.time()
    ok = failed = total_ckpts = warned = 0
    errors: List[str] = []

    def handle(res: dict) -> None:
        nonlocal ok, failed, total_ckpts, warned
        try:
            line = json.dumps(res, ensure_ascii=False, allow_nan=False)
        except ValueError:  # NaN/inf coordinates in a corrupt file
            line = json.dumps(_json_safe(res), ensure_ascii=False)
        out_fh.write(line + "\n")
        if res.get("error"):
            failed += 1
            errors.append(f"{res.get('source')}: {res['error']}")
        else:
            ok += 1
            counts = res.get("counts") or {}
            total_ckpts += counts.get("checkpoints", 0)
            if (res.get("validation") or {}).get("warnings"):
                warned += 1

    if workers == 1:
        for i, path in enumerate(files, 1):
            handle(extract_track(path))
            if not args.quiet and (i % 25 == 0 or i == len(files)):
                print(f"\r[{i}/{len(files)}] processed", end="", file=sys.stderr, flush=True)
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            for i, res in enumerate(pool.map(_worker, files, chunksize=8), 1):
                handle(res)
                if not args.quiet and (i % 25 == 0 or i == len(files)):
                    print(f"\r[{i}/{len(files)}] processed", end="",
                          file=sys.stderr, flush=True)
    if not args.quiet:
        print(file=sys.stderr)

    if out_fh is not sys.stdout:
        out_fh.close()

    elapsed = time.time() - start
    summary = {
        "files": len(files),
        "ok": ok,
        "failed": failed,
        "tracks_with_warnings": warned,
        "total_checkpoints": total_ckpts,
        "seconds": round(elapsed, 2),
        "output": args.output,
    }
    print(json.dumps(summary, indent=2), file=sys.stderr)
    if errors and not args.quiet:
        print("errors:", file=sys.stderr)
        for e in errors[:20]:
            print(f"  {e}", file=sys.stderr)
        if len(errors) > 20:
            print(f"  ... and {len(errors) - 20} more", file=sys.stderr)
    return 1 if failed else 0


def cmd_info(args) -> int:
    res = extract_track(args.file)
    if res.get("error"):
        print(f"ERROR: {res['error']}", file=sys.stderr)
        return 1

    if args.json:
        print(json.dumps(res, indent=2, ensure_ascii=False))
        return 0

    h = res["kmp_header"]
    c = res["counts"]
    v = res["validation"]
    print(f"source        : {res['source']}")
    print(f"sha256        : {res['sha256']}")
    print(f"kmp           : {res['kmp_path']}  magic={h['magic']} version={h['version']}")
    print(f"sections      : {', '.join(s['name'] for s in h['sections'])}")
    print(f"checkpoints   : {c['checkpoints']}  (lap counters: {c['lap_counters']}, "
          f"key: {c['key_checkpoints']})")
    print(f"groups        : {c['groups']}")
    print(f"respawn points: {c['respawn_points']}")
    print(f"start points  : {c['start_points']}")
    print(f"enemy paths   : {c['enemy_paths']} ({c['enemy_path_points']} points)")
    print(f"item paths    : {c['item_paths']} ({c['item_path_points']} points)")
    print(f"cannon points : {c['cannon_points']}")
    print(f"game objects  : {c['game_objects']} (item boxes: {c['item_boxes']})")
    if res["stage_info"]:
        s = res["stage_info"]
        print(f"stage info    : laps={s['lap_count']} pole={s['pole_position']} "
              f"narrow={s['narrow_mode']} speed={s['speed_modifier']:.3f}")
    if v["warnings"]:
        print(f"warnings      : {', '.join(v['warnings'])}")
        for key, val in v.items():
            if key != "warnings" and val:
                print(f"  {key}: {val}")
    else:
        print("warnings      : none")

    print()
    print(f"{'#':>4} {'left (x,z)':>26} {'right (x,z)':>26} "
          f"{'width':>8}  {'type':<14} {'resp':>4} {'grp':>4} {'prev':>4} {'next':>4}")
    for cp in res["checkpoints"]:
        kind = cp["type"] if cp["type"] != "key_checkpoint" else f"key#{cp['key_number']}"
        lx, lz = cp["left"]
        rx, rz = cp["right"]
        prev = "—" if cp["prev"] is None else str(cp["prev"])
        nxt = "—" if cp["next"] is None else str(cp["next"])
        grp = "—" if cp["group"] is None else str(cp["group"])
        print(f"{cp['index']:>4} [{lx:10.2f},{lz:10.2f}] [{rx:10.2f},{rz:10.2f}] "
              f"{cp['width']:8.2f}  {kind:<14} {cp['respawn_index']:>4} {grp:>4} "
              f"{prev:>4} {nxt:>4}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="mkwtool",
        description="Extract KMP data from Mario Kart Wii SZS files.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_ext = sub.add_parser("extract", help="batch extract to JSONL")
    p_ext.add_argument("inputs", nargs="+",
                       help="SZS files and/or directories to scan")
    p_ext.add_argument("-o", "--output", default="kmp.jsonl",
                       help="output JSONL path (default: kmp.jsonl, '-' = stdout)")
    p_ext.add_argument("-w", "--workers", type=int, default=0,
                       help="parallel workers (default: CPU count, 0 = auto)")
    p_ext.add_argument("-q", "--quiet", action="store_true",
                       help="no progress output")
    p_ext.add_argument("--limit", type=int, default=0,
                       help="process only the first N files (for testing)")
    p_ext.set_defaults(func=cmd_extract)

    p_info = sub.add_parser("info", help="pretty-print one track")
    p_info.add_argument("file")
    p_info.add_argument("--json", action="store_true",
                        help="dump the full JSON result instead of a table")
    p_info.set_defaults(func=cmd_info)
    return parser


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
