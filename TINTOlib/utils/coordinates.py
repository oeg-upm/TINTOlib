"""Pure read-only spatial traceability builders and validators for TINTOlib encoders.

Implements defensive tabular and metadata construction for the three spatial
representation families in COORD-API-01:
- Family A1 (learned feature-to-pixel layouts): ``MappingMethod.coordinates_``
- Family A2 (learned entity grids): ``Clusters.entity_coordinates_`` and
  ``Clusters.get_entity_coordinates(...)``
- Family B (deterministic nominal regions/axes): ``get_feature_regions()``

Design invariants:
- Strictly stdlib + ``numpy`` + ``pandas`` (zero new third-party dependencies).
- Zero disk I/O, zero font/PIL calls, zero refit, zero layout mutation, zero
  cached mutable DataFrames or dicts.
- Never silently coerces invalid/corrupt integers or medoid indices, never
  returns an uncopied mutable label reference, and honors persisted COORD
  availability vetoes.
- Never promises tabular invertibility or causal attribution
  (``invertibility_guaranteed=False``, ``causal_attribution_guaranteed=False``).
"""

from __future__ import annotations

import copy
import math
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

SCHEMA_VERSION = 1

LAYOUT_VALIDITY_SCOPE = "valid_for_fit_schema_order_and_compatible_config_only"

_INT64_MIN = -(1 << 63)
_INT64_MAX = (1 << 63) - 1
# 2**63 is exact in IEEE-754 float64; any float64 strictly below it fits in int64.
_FLOAT64_INT64_MIN = -9223372036854775808.0
_FLOAT64_INT64_UPPER_EXCL = 9223372036854775808.0


class _InvalidCoordMetadata:
    """Sentinel marking corrupt/uncopyable COORD-only metadata without breaking legacy load."""

    __slots__ = ("reason",)

    def __init__(self, reason: str = "corrupt_or_uncopyable_coord_metadata"):
        self.reason = reason

    def __repr__(self) -> str:
        return f"_InvalidCoordMetadata({self.reason!r})"


MAPPING_COORDINATES_COLUMNS: Tuple[str, ...] = (
    "feature_index",
    "feature",
    "row",
    "column",
    "row_start",
    "row_end",
    "col_start",
    "col_end",
    "channel",
    "logical_height",
    "logical_width",
    "collision_group_size",
    "anchor_semantics",
)

CLUSTERS_ENTITY_COORDINATES_COLUMNS: Tuple[str, ...] = (
    "channel",
    "channel_name",
    "channel_algorithm",
    "cell_status",
    "slot_index",
    "row",
    "column",
    "row_start",
    "row_end",
    "col_start",
    "col_end",
    "entity_id",
    "entity_type",
    "score_semantics",
    "instance_relation",
    "train_row_position",
    "feature_index",
    "feature",
)

FEATURE_REGIONS_COLUMNS: Tuple[str, ...] = (
    "feature_index",
    "feature",
    "channel_index",
    "channel_name",
    "role",
    "correspondence_type",
    "support_semantics",
    "exclusive_ownership",
    "logical_row_start",
    "logical_row_end",
    "logical_col_start",
    "logical_col_end",
    "row_start",
    "row_end",
    "col_start",
    "col_end",
)


def strict_bool(value: Any, name: str) -> bool:
    """Validate that ``value`` is strictly a Python ``bool``."""
    if type(value) is not bool:
        raise TypeError(f"{name} must be a Python bool (got {type(value).__name__})")
    return value


def strict_int(value: Any, name: str, *, minimum: Optional[int] = None) -> int:
    """Validate an exact integer within int64 bounds for COORD query state (rejecting bool, float, str)."""
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
        raise RuntimeError(f"Invalid spatial state: {name} must be an integer (got {type(value).__name__})")
    iv = int(value)
    if iv < _INT64_MIN or iv > _INT64_MAX:
        raise RuntimeError(f"Invalid spatial state: {name} is outside int64 range (got {iv})")
    if minimum is not None and iv < minimum:
        raise RuntimeError(f"Invalid spatial state: {name} must be >= {minimum} (got {iv})")
    return iv


def check_persisted_coord_flag(variables: dict, key: str) -> Optional[bool]:
    """Inspect a persisted COORD availability flag in a loaded pickle dictionary.

    Returns:
    - ``None`` when ``key`` is absent (legacy state without COORD marker).
    - ``True`` only when ``variables[key]`` is strictly Python ``bool`` ``True``.
    - ``False`` when ``variables[key]`` is ``False`` or any malformed non-bool
      value (persistent veto: never elevated to ``True`` on reload).
    """
    if key not in variables:
        return None
    val = variables[key]
    if type(val) is bool and val is True:
        return True
    return False


def is_flag_strict_true(obj: Any, attr: str, *, default_if_absent: bool = False) -> bool:
    """Return True only when ``getattr(obj, attr)`` is strictly Python ``bool`` ``True``."""
    if not hasattr(obj, attr):
        return bool(default_if_absent)
    val = getattr(obj, attr)
    return type(val) is bool and val is True


def safe_copy_coord_payload(value: Any) -> Any:
    """Defensively copy raw COORD metadata during load without raising on corrupt objects."""
    if value is None:
        return None
    try:
        return copy.deepcopy(value)
    except Exception as exc:
        return _InvalidCoordMetadata(f"deepcopy failed: {type(exc).__name__}")


def coerce_exact_int_vector(
    values: Any,
    name: str,
    *,
    allow_exact_float: bool = True,
) -> np.ndarray:
    """Validate and convert a 1D integer sequence to a fresh ``int64`` array with zero silent coercion.

    Rejects booleans, strings, bytes, complex numbers, NaN/Inf, non-integral
    floats, and values outside ``[-2**63, 2**63 - 1]`` BEFORE casting to ``int64``
    (preventing ``uint64`` wraparound and ``float(2**63)`` overflow).
    When ``allow_exact_float=False``, rejects all floating-point inputs.
    """
    if isinstance(values, (_InvalidCoordMetadata, str, bytes, dict)):
        raise RuntimeError(f"{name} has invalid type ({type(values).__name__})")
    if isinstance(values, np.ndarray):
        arr = values
    else:
        try:
            seq = list(values)
        except TypeError as exc:
            raise RuntimeError(f"{name} is not a valid 1D sequence ({type(values).__name__})") from exc
        if len(seq) == 0:
            raise RuntimeError(f"{name} must be non-empty")
        out = np.empty(len(seq), dtype=np.int64)
        for idx, elem in enumerate(seq):
            if isinstance(elem, (bool, np.bool_)):
                raise RuntimeError(f"{name}[{idx}] cannot be a boolean")
            if isinstance(elem, (int, np.integer)):
                iv = int(elem)
                if iv < _INT64_MIN or iv > _INT64_MAX:
                    raise RuntimeError(f"{name}[{idx}] exceeds int64 range (got {iv})")
                out[idx] = iv
            elif allow_exact_float and isinstance(elem, (float, np.floating)):
                fv = float(elem)
                if not math.isfinite(fv) or fv != math.floor(fv):
                    raise RuntimeError(f"{name}[{idx}] is not a finite integer (got {elem!r})")
                if fv < _FLOAT64_INT64_MIN or fv >= _FLOAT64_INT64_UPPER_EXCL:
                    raise RuntimeError(f"{name}[{idx}] exceeds int64 range (got {elem!r})")
                out[idx] = int(fv)
            else:
                raise RuntimeError(
                    f"{name}[{idx}] is not an allowed exact integer (got {type(elem).__name__})"
                )
        return out

    if arr.ndim != 1:
        raise RuntimeError(f"{name} must be 1D (got shape {arr.shape})")
    if arr.size == 0:
        raise RuntimeError(f"{name} must be non-empty")
    kind = arr.dtype.kind
    if kind == "b":
        raise RuntimeError(f"{name} cannot have boolean dtype")
    if kind == "i":
        return np.array(arr, dtype=np.int64, copy=True)
    if kind == "u":
        if arr.dtype.itemsize >= 8 and np.any(arr > np.uint64(_INT64_MAX)):
            raise RuntimeError(f"{name} contains unsigned integer >= 2**63 (int64 overflow)")
        return np.array(arr, dtype=np.int64, copy=True)
    if kind == "f":
        if not allow_exact_float:
            raise RuntimeError(f"{name} must have integer dtype (got floating dtype {arr.dtype})")
        if not np.isfinite(arr).all():
            raise RuntimeError(f"{name} contains non-finite values")
        f64 = arr.astype(np.float64, copy=False)
        if not np.array_equal(f64, np.floor(f64)):
            raise RuntimeError(f"{name} contains non-integral floating values")
        if np.any(f64 < _FLOAT64_INT64_MIN) or np.any(f64 >= _FLOAT64_INT64_UPPER_EXCL):
            raise RuntimeError(f"{name} contains floating values outside int64 range")
        return f64.astype(np.int64, copy=True)
    if kind == "O":
        return coerce_exact_int_vector(
            arr.tolist(), name, allow_exact_float=allow_exact_float
        )
    raise RuntimeError(f"{name} has unsupported dtype {arr.dtype!r}")


def validate_numpy_int_index_vector(values: Any, name: str) -> np.ndarray:
    """Strictly validate a 1D NumPy integer-dtype index array actually accepted by ``arr[coord]``.

    Rejects Python lists/tuples, ``dtype=object``, booleans, floats, strings,
    non-1D arrays, empty arrays, and ``uint64`` values >= ``2**63`` without
    coercing incompatible containers into valid NumPy indices.
    """
    if not isinstance(values, np.ndarray):
        raise RuntimeError(
            f"{name} must be a 1D NumPy integer ndarray (got {type(values).__name__})."
        )
    if values.ndim != 1:
        raise RuntimeError(f"{name} must be a 1D ndarray (got shape {values.shape}).")
    if values.size == 0:
        raise RuntimeError(f"{name} must be non-empty.")
    kind = values.dtype.kind
    if kind not in ("i", "u"):
        raise RuntimeError(
            f"{name} must have a genuine NumPy integer dtype (got dtype {values.dtype!r})."
        )
    if kind == "u" and values.dtype.itemsize >= 8 and np.any(values > np.uint64(_INT64_MAX)):
        raise RuntimeError(f"{name} contains unsigned integer >= 2**63 (int64 overflow).")
    return np.array(values, dtype=np.int64, copy=True)


_FLOAT64_EXACT_COUNT_MAX = (1 << 53) - 1  # 9_007_199_254_740_991 (IEEE-754 binary64 consecutive int limit)
_FLOAT32_EXACT_COUNT_MAX = (1 << 24) - 1  # 16_777_215 (IEEE-754 binary32 consecutive int limit)


def _validate_accredited_sample_count(
    n_samples_seen: Any,
    k_expected: int,
    *,
    name: str,
) -> int:
    """Validate ``scale.n_samples_seen_`` from an unweighted StandardScaler fit.

    Accepts exact integer scalars (Python/NumPy, excluding bool) and exact
    finite integral real floating scalars (Python ``float`` / ``np.float64``
    within ``[1, 2**53 - 1]`` and ``np.float32`` within ``[1, 2**24 - 1]``)
    validated in their original precision before conversion to ``int``.
    Rejects booleans, ``None``, ``NaN``/``Inf``, fractions, non-positive values,
    overflow/low-precision floats, complex values, strings, and arrays (0D/1D).
    """
    if n_samples_seen is None:
        raise RuntimeError(
            f"Cannot accredit medoid bounds for {name}: scale.n_samples_seen_ is missing; "
            "refusing to publish unverified train_row_position."
        )
    if isinstance(n_samples_seen, (bool, np.bool_)):
        raise RuntimeError(
            f"Cannot accredit medoid bounds for {name}: scale.n_samples_seen_ cannot be boolean "
            f"(got {type(n_samples_seen).__name__})."
        )
    if isinstance(n_samples_seen, np.ndarray):
        raise RuntimeError(
            f"Cannot accredit medoid bounds for {name}: scale.n_samples_seen_ must be a scalar, "
            f"not ndarray (shape={n_samples_seen.shape})."
        )
    if isinstance(n_samples_seen, (int, np.integer)):
        n_seen = int(n_samples_seen)
        if n_seen <= 0 or n_seen > _INT64_MAX:
            raise RuntimeError(
                f"Cannot accredit medoid bounds for {name}: integer scale.n_samples_seen_ "
                f"is outside valid positive int64 domain (got {n_seen})."
            )
    elif type(n_samples_seen) is float or type(n_samples_seen) is np.float64:
        if not np.isfinite(n_samples_seen):
            raise RuntimeError(
                f"Cannot accredit medoid bounds for {name}: scale.n_samples_seen_ is non-finite ({n_samples_seen!r})."
            )
        if n_samples_seen <= 0.0 or n_samples_seen > float(_FLOAT64_EXACT_COUNT_MAX):
            raise RuntimeError(
                f"Cannot accredit medoid bounds for {name}: float64 scale.n_samples_seen_ "
                f"exceeds exact consecutive integer domain [1, 2**53-1] (got {n_samples_seen!r})."
            )
        if n_samples_seen != np.floor(n_samples_seen):
            raise RuntimeError(
                f"Cannot accredit medoid bounds for {name}: scale.n_samples_seen_ is fractional ({n_samples_seen!r})."
            )
        n_seen = int(n_samples_seen)
    elif type(n_samples_seen) is np.float32:
        if not np.isfinite(n_samples_seen):
            raise RuntimeError(
                f"Cannot accredit medoid bounds for {name}: float32 scale.n_samples_seen_ is non-finite ({n_samples_seen!r})."
            )
        max_f32 = np.float32(_FLOAT32_EXACT_COUNT_MAX)
        if n_samples_seen <= np.float32(0.0) or n_samples_seen > max_f32:
            raise RuntimeError(
                f"Cannot accredit medoid bounds for {name}: float32 scale.n_samples_seen_ "
                f"exceeds exact consecutive integer domain [1, 2**24-1] (got {n_samples_seen!r})."
            )
        if n_samples_seen != np.floor(n_samples_seen):
            raise RuntimeError(
                f"Cannot accredit medoid bounds for {name}: float32 scale.n_samples_seen_ is fractional ({n_samples_seen!r})."
            )
        n_seen = int(n_samples_seen)
    else:
        raise RuntimeError(
            f"Cannot accredit medoid bounds for {name}: scale.n_samples_seen_ has unsupported type "
            f"(got {type(n_samples_seen).__name__})."
        )

    if n_seen < k_expected:
        raise RuntimeError(
            f"Cannot accredit medoid bounds for {name}: scale.n_samples_seen_ ({n_seen}) "
            f"is smaller than entity count ({k_expected})."
        )
    return n_seen


def validate_medoid_indices(
    raw_indices: Any,
    k_expected: int,
    *,
    n_samples_seen: Any = None,
    name: str = "Clusters._coord_medoid_indices",
) -> np.ndarray:
    """Strictly validate PAM medoid row positions before use (zero silent coercion).

    Medoid indices themselves remain strictly integer-only (``allow_exact_float=False``).
    The accredited fit sample count ``n_samples_seen`` accepts exact integer scalars and
    exact finite integral real floating scalars (e.g. ``StandardScaler.n_samples_seen_``
    as ``np.float64``) validated in their original precision before upper-bound checks.
    """
    arr = coerce_exact_int_vector(raw_indices, name, allow_exact_float=False)
    if arr.shape[0] != k_expected:
        raise RuntimeError(
            f"{name} length ({arr.shape[0]}) does not match channel entity count ({k_expected})."
        )
    if np.any(arr < 0):
        raise RuntimeError(f"{name} contains negative training row index.")
    if len(np.unique(arr)) != k_expected:
        raise RuntimeError(f"{name} contains duplicate medoid indices (PAM medoids must be distinct).")
    n_seen = _validate_accredited_sample_count(n_samples_seen, k_expected, name=name)
    if np.any(arr >= n_seen):
        raise RuntimeError(
            f"{name} contains index >= accredited training sample count ({n_seen})."
        )
    return arr


def copy_label(value: Any) -> Any:
    """Return a defensive copy of a column label without coercing ordinary non-string labels.

    Never returns the original mutable reference if ``copy.deepcopy`` fails.
    """
    if value is None or isinstance(value, (str, bytes, int, float, bool, np.generic)):
        return value
    if isinstance(value, tuple):
        return tuple(copy_label(item) for item in value)
    try:
        copied = copy.deepcopy(value)
    except Exception as exc:
        raise RuntimeError(
            f"Feature label of type {type(value).__name__} cannot be defensively copied "
            f"for read-only spatial query ({type(exc).__name__}: {exc})."
        ) from exc
    if copied is value:
        raise RuntimeError(
            f"Feature label of type {type(value).__name__} did not produce an isolated copy; "
            "refusing to expose potentially aliased mutable label."
        )
    return copied


def validate_feature_names(names: Any, *, owner: str, expected_len: Optional[int] = None) -> List[Any]:
    """Validate and defensively copy a sequence of original feature labels."""
    if names is None or isinstance(names, (_InvalidCoordMetadata, str, bytes, dict)):
        raise RuntimeError(
            f"Spatial feature metadata is unavailable or corrupt for {owner}; "
            "fit the encoder before querying spatial coordinates/regions."
        )
    try:
        seq = list(names)
    except TypeError as exc:
        raise RuntimeError(f"Invalid feature names sequence in {owner}: {type(names).__name__}") from exc
    if len(seq) == 0:
        raise RuntimeError(f"Empty feature names metadata in {owner}")
    if expected_len is not None and len(seq) != expected_len:
        raise RuntimeError(
            f"Inconsistent feature metadata length in {owner}: "
            f"expected {expected_len}, got {len(seq)}"
        )
    return [copy_label(v) for v in seq]


def validate_features_mapping_structure(features_mapping: Any, *, owner: str) -> pd.DataFrame:
    """Verify minimal ``_features_mapping`` DataFrame structure before any column access."""
    if not isinstance(features_mapping, pd.DataFrame):
        raise RuntimeError(
            f"{owner} lacks a valid _features_mapping DataFrame; cannot construct coordinates_."
        )
    required_cols = ("feature", "row", "column")
    cols_list = list(features_mapping.columns)
    for col in required_cols:
        cnt = sum(1 for c in cols_list if c == col)
        if cnt == 0:
            raise RuntimeError(
                f"{owner}._features_mapping is missing required column {col!r} (required: {required_cols})."
            )
        if cnt > 1:
            raise RuntimeError(
                f"{owner}._features_mapping has ambiguous duplicate column {col!r} (count={cnt})."
            )
        if not isinstance(features_mapping[col], pd.Series):
            raise RuntimeError(
                f"{owner}._features_mapping[{col!r}] must resolve to a single 1D Series."
            )
    if len(features_mapping) == 0:
        raise RuntimeError(f"{owner}._features_mapping is empty.")
    return features_mapping


def validate_permutation(order: Any, size: int, *, name: str) -> np.ndarray:
    """Verify ``order`` is an exact bijection of ``0 .. size-1`` and return fresh ``int64``."""
    arr = coerce_exact_int_vector(order, name, allow_exact_float=True)
    if arr.shape[0] != size:
        raise RuntimeError(f"{name} length ({arr.shape[0]}) does not match expected size ({size})")
    if np.any(arr < 0) or np.any(arr >= size) or len(np.unique(arr)) != size:
        raise RuntimeError(f"{name} is not a valid permutation of 0..{size - 1}")
    return arr


def build_mapping_coordinates_and_metadata(
    *,
    encoder_name: str,
    features_mapping: Any,
    logical_height: int,
    logical_width: int,
    zoom: int,
    collision_rule: str,
    blur_requested: bool = False,
    blur_active: bool = False,
    blur_mode: str = "none",
    blur_radius_logical: Optional[int] = None,
    blur_parameters: Optional[Dict[str, Any]] = None,
    blur_support_semantics: str = "none",
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Validate Family A1 mapping state and construct defensive ``coordinates_`` & ``spatial_metadata_``."""
    fmap = validate_features_mapping_structure(features_mapping, owner=encoder_name)
    h = strict_int(logical_height, "logical_height", minimum=1)
    w = strict_int(logical_width, "logical_width", minimum=1)
    z = strict_int(zoom, "zoom", minimum=1)
    strict_bool(blur_requested, "blur_requested")
    strict_bool(blur_active, "blur_active")
    if blur_radius_logical is not None:
        blur_radius_logical = strict_int(blur_radius_logical, "blur_radius_logical", minimum=0)

    d = len(fmap)
    features = validate_feature_names(fmap["feature"].tolist(), owner=encoder_name, expected_len=d)
    rows = coerce_exact_int_vector(fmap["row"].to_numpy(copy=True), f"{encoder_name}.row")
    cols = coerce_exact_int_vector(fmap["column"].to_numpy(copy=True), f"{encoder_name}.column")

    if np.any(rows < 0) or np.any(rows >= h):
        raise RuntimeError(
            f"{encoder_name} row coordinates out of bounds [0, {h - 1}] "
            f"(min={int(rows.min())}, max={int(rows.max())})"
        )
    if np.any(cols < 0) or np.any(cols >= w):
        raise RuntimeError(
            f"{encoder_name} column coordinates out of bounds [0, {w - 1}] "
            f"(min={int(cols.min())}, max={int(cols.max())})"
        )

    counts: Dict[Tuple[int, int], int] = {}
    pairs = list(zip(rows.tolist(), cols.tolist()))
    for rc in pairs:
        counts[rc] = counts.get(rc, 0) + 1

    group_sizes = np.array([counts[rc] for rc in pairs], dtype=np.int64)
    n_anchor_pixels = len(counts)
    n_non_anchor_pixels = (h * w) - n_anchor_pixels
    has_anchor_collisions = bool(n_anchor_pixels < d)

    if collision_rule == "none" and has_anchor_collisions:
        raise RuntimeError(
            f"{encoder_name} reported duplicate anchor coordinates despite injective layout contract."
        )

    semantics: List[str] = []
    for gs in group_sizes.tolist():
        if blur_active:
            semantics.append("blur_anchor")
        elif gs == 1:
            semantics.append("exact_pixel")
        elif collision_rule == "last_write_wins":
            semantics.append("shared_pixel_last_write")
        elif collision_rule == "avg":
            semantics.append("shared_pixel_avg")
        elif collision_rule == "rev":
            semantics.append("shared_pixel_rev")
        else:
            semantics.append("shared_pixel")

    row_start = rows * z
    row_end = (rows + 1) * z
    col_start = cols * z
    col_end = (cols + 1) * z

    df = pd.DataFrame(
        {
            "feature_index": np.arange(d, dtype=np.int64),
            "feature": pd.Series(features, dtype="object"),
            "row": rows,
            "column": cols,
            "row_start": row_start.astype(np.int64, copy=False),
            "row_end": row_end.astype(np.int64, copy=False),
            "col_start": col_start.astype(np.int64, copy=False),
            "col_end": col_end.astype(np.int64, copy=False),
            "channel": np.zeros(d, dtype=np.int64),
            "logical_height": np.full(d, h, dtype=np.int64),
            "logical_width": np.full(d, w, dtype=np.int64),
            "collision_group_size": group_sizes,
            "anchor_semantics": pd.Series(semantics, dtype="object"),
        },
        columns=list(MAPPING_COORDINATES_COLUMNS),
    )

    metadata: Dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "family": "learned_feature_layout",
        "encoder": encoder_name,
        "logical_shape": (h, w),
        "exported_shape": (h * z, w * z),
        "npy_layout": "HW",
        "png_spatial_shape": (h * z, w * z),
        "zoom": z,
        "n_features": d,
        "n_anchor_pixels": n_anchor_pixels,
        "n_non_anchor_pixels": n_non_anchor_pixels,
        "anchor_count_semantics": "anchor_pixels_only_not_effective_background_or_blur_support",
        "has_anchor_collisions": has_anchor_collisions,
        "collision_rule": collision_rule,
        "blur_requested": blur_requested,
        "blur_active": blur_active,
        "blur_mode": blur_mode,
        "blur_radius_logical": blur_radius_logical,
        "blur_parameters": copy.deepcopy(blur_parameters) if blur_parameters is not None else None,
        "blur_support_semantics": blur_support_semantics,
        "invertibility_guaranteed": False,
        "causal_attribution_guaranteed": False,
        "layout_validity_scope": LAYOUT_VALIDITY_SCOPE,
    }
    return df, metadata


def build_clusters_entity_coordinates_df(records: List[Dict[str, Any]]) -> pd.DataFrame:
    """Build a fresh Family A2 ``Clusters`` DataFrame with exact 18 columns and stable dtypes."""
    if not records:
        return pd.DataFrame(
            {
                "channel": pd.Series([], dtype="int64"),
                "channel_name": pd.Series([], dtype="object"),
                "channel_algorithm": pd.Series([], dtype="object"),
                "cell_status": pd.Series([], dtype="object"),
                "slot_index": pd.Series([], dtype="int64"),
                "row": pd.Series([], dtype="int64"),
                "column": pd.Series([], dtype="int64"),
                "row_start": pd.Series([], dtype="int64"),
                "row_end": pd.Series([], dtype="int64"),
                "col_start": pd.Series([], dtype="int64"),
                "col_end": pd.Series([], dtype="int64"),
                "entity_id": pd.Series([], dtype="Int64"),
                "entity_type": pd.Series([], dtype="object"),
                "score_semantics": pd.Series([], dtype="object"),
                "instance_relation": pd.Series([], dtype="object"),
                "train_row_position": pd.Series([], dtype="Int64"),
                "feature_index": pd.Series([], dtype="Int64"),
                "feature": pd.Series([], dtype="object"),
            },
            columns=list(CLUSTERS_ENTITY_COORDINATES_COLUMNS),
        )

    def _col(key: str) -> List[Any]:
        return [rec[key] for rec in records]

    return pd.DataFrame(
        {
            "channel": np.array(_col("channel"), dtype=np.int64),
            "channel_name": pd.Series(_col("channel_name"), dtype="object"),
            "channel_algorithm": pd.Series(_col("channel_algorithm"), dtype="object"),
            "cell_status": pd.Series(_col("cell_status"), dtype="object"),
            "slot_index": np.array(_col("slot_index"), dtype=np.int64),
            "row": np.array(_col("row"), dtype=np.int64),
            "column": np.array(_col("column"), dtype=np.int64),
            "row_start": np.array(_col("row_start"), dtype=np.int64),
            "row_end": np.array(_col("row_end"), dtype=np.int64),
            "col_start": np.array(_col("col_start"), dtype=np.int64),
            "col_end": np.array(_col("col_end"), dtype=np.int64),
            "entity_id": pd.array(_col("entity_id"), dtype="Int64"),
            "entity_type": pd.Series(_col("entity_type"), dtype="object"),
            "score_semantics": pd.Series(_col("score_semantics"), dtype="object"),
            "instance_relation": pd.Series(_col("instance_relation"), dtype="object"),
            "train_row_position": pd.array(_col("train_row_position"), dtype="Int64"),
            "feature_index": pd.array(_col("feature_index"), dtype="Int64"),
            "feature": pd.Series([copy_label(v) for v in _col("feature")], dtype="object"),
        },
        columns=list(CLUSTERS_ENTITY_COORDINATES_COLUMNS),
    )


def build_clusters_spatial_metadata(
    *,
    algorithm: str,
    logical_shape: Tuple[int, ...],
    layout: str,
    npy_dtype: str,
    channels: List[Dict[str, Any]],
) -> Dict[str, Any]:
    """Build a fresh Family A2 ``Clusters.spatial_metadata_`` dict."""
    return {
        "schema_version": SCHEMA_VERSION,
        "family": "learned_entity_grid",
        "encoder": "Clusters",
        "algorithm": str(algorithm),
        "logical_shape": tuple(int(x) for x in logical_shape),
        "exported_shape": tuple(int(x) for x in logical_shape),
        "layout": str(layout),
        "zoom": 1,
        "npy_dtype": str(npy_dtype),
        "pre_quant_float64_unbounded": bool(npy_dtype == "float64"),
        "channels": copy.deepcopy(channels),
        "invertibility_guaranteed": False,
        "causal_attribution_guaranteed": False,
        "layout_validity_scope": LAYOUT_VALIDITY_SCOPE,
    }


def build_feature_regions_df(records: List[Dict[str, Any]]) -> pd.DataFrame:
    """Build a fresh Family B ``get_feature_regions()`` DataFrame with exact 16 columns."""
    def _col(key: str) -> List[Any]:
        return [rec[key] for rec in records]

    return pd.DataFrame(
        {
            "feature_index": np.array(_col("feature_index"), dtype=np.int64),
            "feature": pd.Series([copy_label(v) for v in _col("feature")], dtype="object"),
            "channel_index": pd.array(_col("channel_index"), dtype="Int64"),
            "channel_name": pd.Series(_col("channel_name"), dtype="object"),
            "role": pd.Series(_col("role"), dtype="object"),
            "correspondence_type": pd.Series(_col("correspondence_type"), dtype="object"),
            "support_semantics": pd.Series(_col("support_semantics"), dtype="object"),
            "exclusive_ownership": np.array(_col("exclusive_ownership"), dtype=bool),
            "logical_row_start": np.array(_col("logical_row_start"), dtype=np.int64),
            "logical_row_end": np.array(_col("logical_row_end"), dtype=np.int64),
            "logical_col_start": np.array(_col("logical_col_start"), dtype=np.int64),
            "logical_col_end": np.array(_col("logical_col_end"), dtype=np.int64),
            "row_start": np.array(_col("row_start"), dtype=np.int64),
            "row_end": np.array(_col("row_end"), dtype=np.int64),
            "col_start": np.array(_col("col_start"), dtype=np.int64),
            "col_end": np.array(_col("col_end"), dtype=np.int64),
        },
        columns=list(FEATURE_REGIONS_COLUMNS),
    )


def build_region_spatial_metadata(
    *,
    encoder_name: str,
    logical_shape: Tuple[int, ...],
    exported_shape: Tuple[int, ...],
    layout: str,
    zoom: int,
    n_features: int,
    n_region_rows: int,
    channels: List[Dict[str, Any]],
    encoder_details: Dict[str, Any],
) -> Dict[str, Any]:
    """Build a fresh Family B ``spatial_metadata_`` dict with consistent schema."""
    return {
        "schema_version": SCHEMA_VERSION,
        "family": "deterministic_region_or_axis",
        "encoder": str(encoder_name),
        "logical_shape": tuple(int(x) for x in logical_shape),
        "exported_shape": tuple(int(x) for x in exported_shape),
        "layout": str(layout),
        "zoom": strict_int(zoom, "zoom", minimum=1),
        "n_features": strict_int(n_features, "n_features", minimum=1),
        "n_region_rows": strict_int(n_region_rows, "n_region_rows", minimum=1),
        "channels": copy.deepcopy(channels),
        "encoder_details": copy.deepcopy(encoder_details),
        "invertibility_guaranteed": False,
        "causal_attribution_guaranteed": False,
        "layout_validity_scope": LAYOUT_VALIDITY_SCOPE,
    }
