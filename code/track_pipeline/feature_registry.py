"""Declared schemas for graph node and edge features.

The registry is metadata, not a second implementation of feature computation.
It keeps feature-vector ordering, array shapes/dtypes, and normalization rules
consistent across graph assembly, serialization, normalization, and QA.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Sequence

import numpy as np


@dataclass(frozen=True)
class FeatureSpec:
    """Describe one array-backed graph feature.

    ``component`` is used for features combined into a multi-column array,
    such as x/y/z in ``node_centroid_start``.  ``shape`` describes vector-valued
    features such as edge displacement.  Normalization rules are ``none``,
    ``uniform``, or ``axis_0``/``axis_1``/``axis_2``.
    """

    name: str
    dtype: str
    array_name: str
    shape: tuple[int, ...] = ()
    component: int | None = None
    normalization: str = "none"


NODE_FEATURE_SPECS = (
    FeatureSpec("progress", "float64", "node_progress"),
    FeatureSpec("x", "float64", "node_centroid_start", component=0, normalization="axis_0"),
    FeatureSpec("y", "float64", "node_centroid_start", component=1, normalization="axis_1"),
    FeatureSpec("z", "float64", "node_centroid_start", component=2, normalization="axis_2"),
    FeatureSpec("segment_length", "float64", "node_segment_length_m", normalization="uniform"),
    FeatureSpec("quad_width", "float64", "node_quad_width_m", normalization="uniform"),
    FeatureSpec("item_box_count", "int32", "node_item_box_count"),
    FeatureSpec("is_split", "bool", "node_is_split"),
    FeatureSpec("is_merge", "bool", "node_is_merge"),
)

EDGE_FEATURE_SPECS = (
    FeatureSpec("edge_id", "int32", "edge_ids"),
    FeatureSpec("source", "int32", "edge_source"),
    FeatureSpec("target", "int32", "edge_target"),
    FeatureSpec("delta_xyz", "float64", "edge_delta", shape=(3,)),
    FeatureSpec("delta_progress", "float64", "edge_delta_progress"),
    FeatureSpec("is_reverse", "bool", "edge_is_reverse"),
    FeatureSpec("is_cycle", "bool", "edge_is_cycle"),
    FeatureSpec("split_flag", "bool", "edge_split_flag"),
    FeatureSpec("merge_flag", "bool", "edge_merge_flag"),
)

FEATURE_NAMES = [spec.name for spec in NODE_FEATURE_SPECS]
NODE_FEATURE_BY_NAME = {spec.name: spec for spec in NODE_FEATURE_SPECS}
EDGE_FEATURE_BY_NAME = {spec.name: spec for spec in EDGE_FEATURE_SPECS}

# Previous-centroid coordinates are disabled for new outputs.  Keep an explicit
# legacy schema so retained datasets and their normalized arrays remain valid;
# this schema is never used by new graph assembly.
DISABLED_NODE_FEATURES = frozenset({"prev_x", "prev_y", "prev_z"})
PREVIOUS_NODE_FEATURE_SPECS = (
    FeatureSpec("prev_x", "float64", "node_centroid_previous", component=0, normalization="axis_0"),
    FeatureSpec("prev_y", "float64", "node_centroid_previous", component=1, normalization="axis_1"),
    FeatureSpec("prev_z", "float64", "node_centroid_previous", component=2, normalization="axis_2"),
)
LEGACY_NODE_FEATURE_SPECS = (
    NODE_FEATURE_SPECS[:4] + PREVIOUS_NODE_FEATURE_SPECS + NODE_FEATURE_SPECS[4:]
)
LEGACY_FEATURE_NAMES = [spec.name for spec in LEGACY_NODE_FEATURE_SPECS]
LEGACY_NODE_FEATURE_BY_NAME = {spec.name: spec for spec in LEGACY_NODE_FEATURE_SPECS}
ALL_NODE_FEATURE_BY_NAME = {**LEGACY_NODE_FEATURE_BY_NAME, **NODE_FEATURE_BY_NAME}
_NORMALIZED_FEATURE_KEYS = frozenset({"normalized_features", "normalized_feature_vector"})


def feature_vector(features: dict, specs: Sequence[FeatureSpec] = NODE_FEATURE_SPECS) -> list:
    """Return values in the declared feature order."""
    return [features[spec.name] for spec in specs]


def ordered_feature_names(
    features: dict,
    specs: Sequence[FeatureSpec] = NODE_FEATURE_SPECS,
    *,
    include_disabled: bool = False,
) -> list[str]:
    """Order declared features by the registry and retain extension keys.

    ``include_disabled`` is only for reading/normalizing legacy outputs.  New
    graph assembly always uses the default reduced schema.
    """
    names = [spec.name for spec in specs if spec.name in features]
    declared = set(names)
    names.extend(
        name for name in features
        if name not in declared
        and name not in _NORMALIZED_FEATURE_KEYS
        and (include_disabled or name not in DISABLED_NODE_FEATURES)
    )
    return names


def raw_node_features(features: dict, *, include_disabled: bool = False) -> dict:
    """Return raw features, optionally retaining the legacy previous fields."""
    return {
        name: value for name, value in features.items()
        if name not in _NORMALIZED_FEATURE_KEYS
        and (include_disabled or name not in DISABLED_NODE_FEATURES)
    }


def active_node_features(features: dict) -> dict:
    """Return raw, enabled features, excluding disabled/derived legacy keys."""
    return raw_node_features(features)


def _array_for_records(
    records: Sequence[dict],
    specs: Sequence[FeatureSpec],
    array_name: str,
    value_getter: Callable[[dict, FeatureSpec], object],
) -> np.ndarray:
    selected = [spec for spec in specs if spec.array_name == array_name]
    if not selected:
        raise KeyError(f"no feature specification for array {array_name!r}")

    components = [spec for spec in selected if spec.component is not None]
    if components:
        if len(components) != len(selected) or sorted(
            spec.component for spec in components
        ) != list(range(len(selected))):
            raise ValueError(f"incomplete component specification for {array_name!r}")
        ordered = sorted(components, key=lambda spec: spec.component)
        values = [
            [value_getter(record, spec) for spec in ordered]
            for record in records
        ]
        return np.asarray(values, dtype=selected[0].dtype).reshape(
            len(records), len(ordered)
        )

    if len(selected) != 1:
        raise ValueError(f"ambiguous feature specification for {array_name!r}")
    spec = selected[0]
    values = [value_getter(record, spec) for record in records]
    return np.asarray(values, dtype=spec.dtype).reshape(
        (len(records),) + spec.shape
    )


def node_feature_array(records: Sequence[dict], array_name: str) -> np.ndarray:
    """Build one declared node array from assembled node records."""
    return _array_for_records(
        records,
        NODE_FEATURE_SPECS,
        array_name,
        lambda record, spec: record["features"][spec.name],
    )


def edge_feature_array(records: Sequence[dict], array_name: str) -> np.ndarray:
    """Build one declared edge array from assembled edge records."""
    return _array_for_records(
        records,
        EDGE_FEATURE_SPECS,
        array_name,
        lambda record, spec: record[spec.name],
    )


def normalize_feature_value(
    spec: FeatureSpec,
    value,
    *,
    scales: np.ndarray,
    scalar_scale: float,
):
    """Apply a feature's declared normalization rule to one value."""
    rule = spec.normalization
    if rule == "none":
        return value
    if rule == "uniform":
        return float(value) / float(scalar_scale)
    if rule.startswith("axis_"):
        axis = int(rule.rsplit("_", 1)[1])
        return float(value) / float(scales[axis])
    raise ValueError(f"unknown normalization rule {rule!r} for feature {spec.name!r}")
