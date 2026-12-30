"""Neutral, data-only track output contract tools.

Imports are lazy so ``python -m contracts.validator`` does not preload the
validator module before Python executes it as a script.
"""

from importlib import import_module


__all__ = [
    "CONTRACT_NAME",
    "CONTRACT_PATH",
    "SCHEMA_VERSION",
    "ContractError",
    "contract_metadata",
    "load_contract",
    "validate_track_directory",
]


def __getattr__(name):
    if name in __all__:
        value = getattr(import_module(".validator", __name__), name)
        globals()[name] = value
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
