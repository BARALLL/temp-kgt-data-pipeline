"""Executable validation for the neutral track-output contract.

Only the JSON contract and NumPy are needed here.  In particular, this module
must not import ``track_pipeline``: pipeline writers, QA, visualization, and
other clients can all use the same validation rules.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np


SCHEMA_VERSION = "1.0.0"
CONTRACT_NAME = "contracts/track_output.schema.json"
CONTRACT_PATH = Path(__file__).with_name("track_output.schema.json")


class ContractError(ValueError):
    """Raised when a contract or track directory is invalid."""


def load_contract(
    path: str | Path | None = None, *, expected_version: str | None = SCHEMA_VERSION
) -> dict:
    """Load and structurally validate a contract document.

    ``expected_version=None`` disables the active-version check, which is
    useful for clients validating an explicitly selected contract revision.
    """
    contract_path = Path(path) if path is not None else CONTRACT_PATH
    try:
        document = json.loads(contract_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ContractError(f"cannot read output contract {contract_path}: {exc}") from exc
    if document.get("contract_format") != "mkw-track-output":
        raise ContractError(f"unsupported output contract format in {contract_path}")
    version = document.get("schema_version")
    if not isinstance(version, str) or not version:
        raise ContractError(f"output contract has no schema version: {contract_path}")
    if expected_version is not None and version != expected_version:
        raise ContractError(
            f"output contract version {version!r} does not match {expected_version!r}"
        )
    track_directory = document.get("track_directory")
    if not isinstance(track_directory, dict):
        raise ContractError(f"output contract has no track_directory: {contract_path}")
    if not isinstance(track_directory.get("files"), dict) or not isinstance(
        track_directory.get("required_files"), list
    ):
        raise ContractError(f"output contract has incomplete file specifications: {contract_path}")
    return document


def contract_metadata(contract: dict | None = None) -> dict:
    """Return the metadata stamped into newly written track directories."""
    document = contract if contract is not None else load_contract()
    return {"version": document["schema_version"], "contract": CONTRACT_NAME}


def _missing_fields(document: dict, required: list[str]) -> list[str]:
    return [name for name in required if name not in document]


def _check_schema_metadata(
    record: dict,
    filename: str,
    expected: dict,
    *,
    required: bool,
    errors: list[str],
) -> None:
    if "output_schema" not in record:
        if required:
            errors.append(f"{filename}: missing output_schema metadata")
        return
    actual = record["output_schema"]
    if not isinstance(actual, dict):
        errors.append(f"{filename}: output_schema is not an object")
        return
    for key, value in expected.items():
        if actual.get(key) != value:
            errors.append(
                f"{filename}: output_schema.{key} is {actual.get(key)!r}, expected {value!r}"
            )


def _validate_jsonl(
    path: Path,
    file_spec: dict,
    errors: list[str],
) -> None:
    filename = path.name
    for line_number, line in enumerate(
        path.read_text(encoding="utf-8").splitlines(), start=1
    ):
        if not line.strip():
            continue
        try:
            record = json.loads(line)
        except json.JSONDecodeError as exc:
            errors.append(f"{filename}:{line_number}: invalid JSON: {exc}")
            continue
        if not isinstance(record, dict):
            errors.append(f"{filename}:{line_number}: record is not an object")
            continue
        missing = _missing_fields(record, file_spec["required_record_fields"])
        if missing:
            errors.append(f"{filename}:{line_number}: missing fields {missing}")
        if "slices" not in record:
            continue
        slices = record["slices"]
        if not isinstance(slices, list):
            errors.append(f"{filename}:{line_number}: slices is not a list")
            continue
        for slice_index, slice_ in enumerate(slices):
            if not isinstance(slice_, dict):
                errors.append(
                    f"{filename}:{line_number}: slice {slice_index} is not an object"
                )
                continue
            missing = _missing_fields(slice_, file_spec.get("required_slice_fields", []))
            if missing:
                errors.append(
                    f"{filename}:{line_number}: slice {slice_index} missing fields {missing}"
                )


def _validate_json(
    path: Path,
    file_spec: dict,
    errors: list[str],
) -> dict | None:
    try:
        record = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        errors.append(f"{path.name}: {type(exc).__name__}: {exc}")
        return None
    if not isinstance(record, dict):
        errors.append(f"{path.name}: document is not an object")
        return None
    missing = _missing_fields(record, file_spec.get("required_fields", []))
    if missing:
        errors.append(f"{path.name}: missing fields {missing}")
    return record


def validate_track_directory(
    output_dir: str | Path,
    contract: dict | None = None,
    *,
    require_schema_metadata: bool = False,
) -> dict:
    """Validate one track directory and return a validation report.

    NPZ validation inspects archive members without loading point arrays.
    JSON and JSONL validation checks required fields, including required slice
    fields.  Schema metadata is optional by default so the retained unversioned
    dataset remains valid; set ``require_schema_metadata`` for new outputs.
    """
    root = Path(output_dir)
    document = contract if contract is not None else load_contract()
    specification = document["track_directory"]
    errors: list[str] = []

    for filename in specification["required_files"]:
        if not (root / filename).is_file():
            errors.append(f"missing required file: {filename}")

    json_records: dict[str, dict] = {}
    for filename, file_spec in specification["files"].items():
        path = root / filename
        if not path.is_file():
            continue
        try:
            if "required_arrays" in file_spec:
                with np.load(path, allow_pickle=False) as arrays:
                    missing = _missing_fields(
                        {name: None for name in arrays.files},
                        file_spec["required_arrays"],
                    )
                    if missing:
                        errors.append(f"{filename}: missing arrays {missing}")
            elif "required_record_fields" in file_spec:
                _validate_jsonl(path, file_spec, errors)
            elif "required_fields" in file_spec:
                record = _validate_json(path, file_spec, errors)
                if record is not None:
                    json_records[filename] = record
        except Exception as exc:
            errors.append(f"{filename}: {type(exc).__name__}: {exc}")

    expected_schema = contract_metadata(document)
    for filename in ("metadata.json", "track.json"):
        record = json_records.get(filename)
        if record is not None:
            _check_schema_metadata(
                record,
                filename,
                expected_schema,
                required=require_schema_metadata,
                errors=errors,
            )

    if errors:
        raise ContractError(
            f"track output validation failed for {root}:\n  - " + "\n  - ".join(errors)
        )
    return {
        "track": root.name,
        "schema_version": document["schema_version"],
        "schema_metadata_required": require_schema_metadata,
        "status": "valid",
    }


def main(argv=None) -> int:
    """Validate a track directory from the command line."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("track", type=Path, help="track output directory")
    parser.add_argument("--contract", type=Path, help="alternate contract JSON")
    parser.add_argument(
        "--require-schema-metadata",
        action="store_true",
        help="require output_schema in metadata.json and track.json",
    )
    args = parser.parse_args(argv)
    try:
        contract = load_contract(args.contract, expected_version=None if args.contract else SCHEMA_VERSION)
        report = validate_track_directory(
            args.track,
            contract,
            require_schema_metadata=args.require_schema_metadata,
        )
    except (ContractError, OSError, ValueError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
