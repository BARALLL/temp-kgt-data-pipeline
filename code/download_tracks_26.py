#!/usr/bin/env python3
"""Download and assemble the 26-track SZS input set from the user-supplied list."""
from __future__ import annotations

import hashlib
import json
import re
import shutil
import sys
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[1]
LIST = ROOT / "uploads" / "tracks_to_download.txt"
OUT = ROOT / "inputs" / "szs_26"
OLD = ROOT / "inputs" / "szs"
SPECIAL_SLUGS = {
    "Fiery Factory, Fading Frost": "Fiery_Factory_Fading_Frost",
    "Garden of Dreams": "Garden_of_Dreams",
    "Captains' Shore": "Captains_Shore",
    "Wario's Lair": "Wario_Lair",
    "Varemi's Circle Circuit": "Varemi_Circle_Circuit",
}
OLD_SLUGS = {
    "Comet Starway": "Comet_Starway",
    "Medieval Castlegrounds": "Medieval_Castlegrounds",
    "Toad Temple": "Toad_Temple",
    "Lava Rampage": "Lava_Rampage",
    "Ghost Valley 6": "Ghost_Valley_6",
    "Secluded Island": "Secluded_Island",
    "Incendia Castle": "Incendia_Castle",
    "Fiery Factory, Fading Frost": "Fiery_Factory_Fading_Frost",
    "Aura Metropolis": "Aura_Metropolis",
}


def slug(name: str) -> str:
    if name in SPECIAL_SLUGS:
        return SPECIAL_SLUGS[name]
    return re.sub(r"[^A-Za-z0-9]+", "_", name).strip("_")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def archive_magic(path: Path) -> bool:
    with path.open("rb") as handle:
        header = handle.read(4)
    return header == b"Yaz0" or header == b"\x55\xaa\x38\x2d"


def copy_existing(source: Path, destination: Path) -> dict:
    if not source.exists():
        raise FileNotFoundError(source)
    if not destination.exists() or sha256(destination) != sha256(source):
        shutil.copy2(source, destination)
    return {
        "name": destination.stem,
        "source": "existing",
        "source_path": str(source),
        "path": str(destination),
        "size": destination.stat().st_size,
        "sha256": sha256(destination),
    }


def drive_alternative(url: str) -> str | None:
    match = re.search(r"[?&]id=([^&\s]+)", url)
    if "drive.google.com" not in url or not match:
        return None
    return f"https://drive.usercontent.google.com/download?id={match.group(1)}&export=download&confirm=t"


def download_one(job: dict) -> dict:
    name, url, destination = job["name"], job["url"], job["destination"]
    selected_member = job.get("selected_member")
    if destination.exists() and archive_magic(destination):
        return {
            "name": name, "source": "cached", "url": url, "path": str(destination),
            "selected_member": selected_member,
            "size": destination.stat().st_size, "sha256": sha256(destination),
        }
    urls = [url]
    alternative = drive_alternative(url)
    if alternative:
        urls.append(alternative)
    last_error = None
    for attempt, candidate in enumerate(urls, 1):
        temporary = destination.with_suffix(destination.suffix + ".part")
        temporary.unlink(missing_ok=True)
        try:
            print(f"DOWNLOAD {name} attempt={attempt} {candidate}", flush=True)
            with requests.get(candidate, stream=True, timeout=(30, 300), allow_redirects=True) as response:
                response.raise_for_status()
                with temporary.open("wb") as handle:
                    for block in response.iter_content(1024 * 1024):
                        if block:
                            handle.write(block)
            if temporary.stat().st_size < 1024 or temporary.read_bytes()[:15].lstrip().lower().startswith((b"<!doctype", b"<html")):
                raise ValueError("download returned HTML or an empty file")
            if temporary.read_bytes()[:2] == b"PK":
                with zipfile.ZipFile(temporary) as archive:
                    members = [item for item in archive.namelist() if item.lower().endswith((".szs", ".arc"))]
                    if selected_member:
                        if selected_member not in members:
                            raise ValueError(
                                f"Selected ZIP member {selected_member!r} not found; candidates={members}"
                            )
                        member = selected_member
                    elif len(members) == 1:
                        member = members[0]
                    else:
                        raise ValueError(f"ZIP contains {len(members)} SZS/ARC candidates: {members}")
                    with archive.open(member) as source, destination.open("wb") as target:
                        shutil.copyfileobj(source, target)
                temporary.unlink()
            else:
                temporary.replace(destination)
            if not archive_magic(destination):
                raise ValueError(f"not an SZS/ARC archive (magic={destination.read_bytes()[:4]!r})")
            return {
                "name": name, "source": "downloaded", "url": url, "path": str(destination),
                "selected_member": selected_member,
                "size": destination.stat().st_size, "sha256": sha256(destination),
            }
        except Exception as exc:
            last_error = f"{type(exc).__name__}: {exc}"
            temporary.unlink(missing_ok=True)
            destination.unlink(missing_ok=True)
            print(f"ERROR {name} attempt={attempt}: {last_error}", flush=True)
    raise RuntimeError(f"{name}: {last_error}")


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    entries = []
    for line in LIST.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        name, url = line.split(" : ", 1)
        match = re.search(r"https?://[^\s]+", url)
        if not match:
            raise ValueError(f"No URL in line: {line}")
        track_name = name.strip()
        url = match.group(0).rstrip("),;")
        selection = re.search(r"\(take\s+(.+)\)\s*$", line.split(match.group(0), 1)[1].strip())
        selected_member = selection.group(1).strip() if selection else None
        entries.append((track_name, url, selected_member))
    if len(entries) != 26:
        raise ValueError(f"Expected 26 entries, found {len(entries)}")

    records = []
    jobs = []
    for name, url, selected_member in entries:
        track = slug(name)
        destination = OUT / f"{track}.szs"
        if name in OLD_SLUGS:
            source = OLD / f"{OLD_SLUGS[name]}.szs"
            records.append(copy_existing(source, destination))
        elif name == "Garden of Dreams":
            # The old label was misleading; the archive title is
            # "Garden of Dreams by Jiyuu" and its URL is unchanged.
            records.append(copy_existing(OLD / "Jiyuu_Village.szs", destination))
        else:
            jobs.append({
                "name": track, "url": url, "destination": destination,
                "selected_member": selected_member,
            })
    print(f"Prepared {len(records)} existing tracks; downloading {len(jobs)} new tracks", flush=True)
    errors = []
    with ThreadPoolExecutor(max_workers=4) as pool:
        futures = {pool.submit(download_one, job): job["name"] for job in jobs}
        for future in as_completed(futures):
            name = futures[future]
            try:
                records.append(future.result())
            except Exception as exc:
                errors.append({"track": name, "error": str(exc)})
                print(f"FAILED {name}: {exc}", flush=True)
    records.sort(key=lambda record: record["name"])
    manifest = {
        "source_list": str(LIST),
        "expected_tracks": 26,
        "records": records,
        "errors": errors,
    }
    (OUT / "download_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"DONE records={len(records)} errors={len(errors)}", flush=True)
    return 1 if errors or len(records) != 26 else 0


if __name__ == "__main__":
    raise SystemExit(main())
