# Track output contracts

`track_output.schema.json` is the neutral, versioned contract for a single track
directory written by `track_pipeline.writer.DatasetWriter`. It lists required
files, NPZ arrays, and required JSON/JSONL record fields, and records the
coordinate conventions. It is intentionally data-only: clients can read it
without importing pipeline code.

New outputs stamp `metadata.json` and `track.json` with:

```json
{
  "version": "1.0.0",
  "contract": "contracts/track_output.schema.json"
}
```

## Executable validation

`contracts.validator` checks required files, NPZ archive members, JSON fields,
JSONL records, nested slice fields, and schema metadata. It imports only the
standard library and NumPy, not `track_pipeline`.

```bash
# Validate the retained unversioned layout (schema metadata is optional).
python3 -m contracts.validator output/pipeline_output_final/Lava_Rampage

# Strictly require output_schema in metadata.json and track.json.
python3 -m contracts.validator output/.../Track --require-schema-metadata
```

The same API is available to pipeline writers, QA, tests, and neutral clients:

```python
from contracts.validator import load_contract, validate_track_directory

contract = load_contract()
report = validate_track_directory(
    "output/pipeline_output_final/Lava_Rampage",
    contract,
    require_schema_metadata=False,
)
```

`DatasetWriter` validates new outputs with `require_schema_metadata=True`.
QA can request the same check with `--validate-contract`; add
`--require-schema-metadata` for newly versioned outputs. The default QA mode
leaves validation optional and supports the retained dataset.

`normalization.json`, QA reports, and preview assets are optional post-pass or
visualization artifacts, not required writer outputs. The retained unversioned
dataset uses the current field layout and remains readable; old field-layout
fallbacks are not part of the contract.
