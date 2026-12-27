"""Unified relocation selector normalization and native TINTO E2 relocation operator.

Canonical public API across TINTO, DeepInsight, and Fotomics:
    ``relocate: Optional[Literal["lsa", "greedy"]] = None``

Design guarantees (TINTO-RELOCATE-01 / R2):
- ``None`` disables additional relocation (preserving historical legacy paths).
  When a DeepInsight/Fotomics initial assigner requires an optimizer under
  ``relocate=None``, LSA (``"lsa"``) is used internally.
- ``TINTO`` accepts strictly ``None``, ``"lsa"``, or ``"greedy"`` (no booleans,
  no ``algorithm_opt``).
- ``DeepInsight`` / ``Fotomics`` / ``ParamImageMethod`` support a transitional
  compatibility layer for legacy boolean ``relocate`` and legacy ``algorithm_opt``
  (including independent ``algorithm_opt="greedy"`` with ``relocate=None/False``)
  without persisting internal sentinels. Since v1.4.2 these legacy arguments are
  deprecated: the ``DeepInsight`` and ``Fotomics`` constructors emit one
  ``FutureWarning``. Normalization, ``fit``, ``transform`` and
  ``loadHyperparameters`` emit no migration warning.
- Native TINTO relocation reproduces the authenticated E2 global quadratic
  Euclidean LSAP geometry and displacement cost (``TintoPcaRelocator``) on
  preprocessed TRAIN features with strict capacity, finiteness, and injectivity
  validation. Active encoder fits pass an ephemeral canonical feature order
  derived from post-transformer TRAIN column content (with typed label identity
  as secondary key) so assignment tie-breaking does not depend on input column
  storage order; direct utility calls without ``_feature_order`` retain the
  historical input-row ordering. No cost rounding or epsilon perturbation is
  introduced.
- Greedy solver dispatch (TINTOlib with optional ``numba``) is strictly
  lazy on fit only, with zero silent fallback to LSA and zero dependency during
  ``loadHyperparameters`` or ``transform``.
- ``solve_tinto_e2_relocation(..., metric=...)`` optionally replaces ONLY the
  displacement cost (see :mod:`TINTOlib.utils.relocate_metric`); ``metric=None``
  keeps the historical call verbatim.
"""

from __future__ import annotations

import hashlib
import math
import sys
import warnings
from typing import Any, Optional, Tuple

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist
from sklearn.decomposition import PCA

import TINTOlib.utils.constants as constants
from TINTOlib.utils._greedy_assignment import _TINTO_E2, _greedy_minimize
from TINTOlib.utils.relocate_metric import normalize_relocate_metric, relocation_cost_matrix


class _DefaultAlgorithmOptType:
    """Internal sentinel distinguishing omitted transitional ``algorithm_opt`` from explicit values."""

    __slots__ = ()

    def __repr__(self) -> str:
        return "<default: 'lsa'>"


_DEFAULT_ALGORITHM_OPT = _DefaultAlgorithmOptType()


class _OmittedRelocateType:
    """Private default of ``relocate`` in TINTO, DeepInsight and Fotomics; never stored on an encoder."""

    def __repr__(self) -> str:
        return "<'lsa' when possible>"


_OMITTED_RELOCATE = _OmittedRelocateType()


def _public_relocate_property(key: str):
    """``relocate`` attribute stored under ``key``; assigning it makes the value explicit.

    The encoder itself writes ``__dict__[key]`` directly, so its own updates keep
    the record that the caller omitted the argument. DeepInsight and Fotomics
    (``key="_relocate"``) also store a solver next to it; an assignment sets it as
    construction with that ``relocate`` and without ``algorithm_opt`` would.
    """

    def fget(self):
        return self.__dict__.get(key)

    def fset(self, value):
        self.__dict__[key] = value
        self.__dict__["_relocate_omitted"] = False
        if key == "_relocate":
            named = type(value) is str and value in (constants.linear_sum_assigner,
                                                     constants.greedy_assigner)
            self.__dict__["_algorithm_opt"] = value if named else constants.linear_sum_assigner

    return property(fget, fset, doc="Feature relocation applied by the encoder.")


def _user_stacklevel() -> int:
    """``stacklevel`` that makes the caller's ``warnings.warn`` point outside TINTOlib."""
    frame, level = sys._getframe(1), 1
    while frame is not None and str(frame.f_globals.get("__name__")).split(".")[0] == "TINTOlib":
        frame, level = frame.f_back, level + 1
    return level


def _warn_canvas_too_small(method: str, n_features: int, height: int, width: int) -> None:
    """Tell the user that omitted relocation is not applied only for lack of pixels."""
    height, width = int(height), int(width)
    side = math.isqrt(n_features - 1) + 1  # ceil(sqrt(n_features))
    warnings.warn(
        f"{method}: {n_features} features do not fit in {height * width} pixels "
        f"(image_size=({height}, {width})), so features are not relocated and several of them may "
        f"share a pixel. Use a larger image_size, for example image_size=({side}, {side}). "
        "relocate=None keeps this layout without this warning.",
        UserWarning,
        stacklevel=_user_stacklevel(),
    )


ALLOWED_RELOCATE_SOLVERS: Tuple[str, ...] = (
    constants.linear_sum_assigner,
    constants.greedy_assigner,
)
_ALLOWED_TINTO_BLUR_OPTIONS: Tuple[str, ...] = ("mean", "maximum")
_CANONICAL_COL_PREFIX = b"TINTOlib.relocate.col/v1\0"
_CANONICAL_HASH_CHUNK_ROWS = 65_536


def _validate_canonical_feature_order(
    order: Any,
    n_features: int,
    *,
    context: str = "relocate",
) -> np.ndarray:
    """Validate a canonical feature order as a bijection on ``0..n_features-1``."""
    if isinstance(order, (bool, np.bool_, str, bytes)):
        raise ValueError(
            f"{context}: canonical feature order must be a 1D integer permutation of 0..{n_features - 1}."
        )
    if isinstance(order, (list, tuple)):
        # ``np.asarray`` would silently promote booleans mixed with integers.
        if any(isinstance(item, (bool, np.bool_)) or getattr(item, "dtype", None) == np.bool_ for item in order):
            raise ValueError(f"{context}: canonical feature order must not contain booleans.")
        # An empty list or tuple has no integer dtype but is the only order of zero features.
        if n_features == 0 and len(order) == 0:
            return np.empty(0, dtype=np.int64)
    try:
        arr = np.asarray(order)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"{context}: canonical feature order must be a 1D integer permutation of 0..{n_features - 1}."
        ) from exc
    if arr.ndim != 1 or arr.shape[0] != n_features or arr.dtype.kind not in ("i", "u"):
        raise ValueError(
            f"{context}: canonical feature order must be a 1D genuine integer permutation of length "
            f"{n_features} (got shape={arr.shape}, dtype={arr.dtype!r})."
        )
    if arr.dtype.kind == "u" and arr.dtype.itemsize >= 8 and np.any(arr >= np.uint64(n_features)):
        raise ValueError(
            f"{context}: canonical feature order contains index >= {n_features}."
        )
    perm = np.array(arr, dtype=np.int64, order="C", copy=True)
    if n_features > 0 and (
        np.any(perm < 0) or np.any(perm >= n_features) or np.unique(perm).size != n_features
    ):
        raise ValueError(
            f"{context}: canonical feature order is not a bijection on 0..{n_features - 1}."
        )
    return perm


def _canonical_column_content_digest(column: Any) -> Optional[bytes]:
    """Return an exact SHA-256 content digest for one 1D TRAIN column, or ``None`` if unsupported.

    Supported domain: 1D NumPy arrays (and NA-free pandas nullable masked numeric/bool
    Series) with ``bool`` (1 B), signed/unsigned integers (1/2/4/8 B), or IEEE binary
    floats (2/4/8 B). Values are hashed in fixed little-endian byte order with an
    explicit type/dimension/length header, normalizing ``-0.0`` to ``+0.0`` and NaN
    payloads to canonical NaN in bounded chunks (``O(N)`` time, bounded transient
    memory). Object buffers, complex numbers, extended-precision floats with platform
    padding, and unsupported extension arrays return ``None`` without calling ``hash()``,
    ``repr()``, or lossy float conversion.
    """
    arr: Any
    if isinstance(column, pd.Series):
        dtype = column.dtype
        if isinstance(dtype, np.dtype):
            arr = column.to_numpy(copy=False)
        else:
            numpy_dtype = getattr(dtype, "numpy_dtype", None)
            if (
                isinstance(numpy_dtype, np.dtype)
                and numpy_dtype.kind in ("b", "i", "u", "f")
                and not bool(column.isna().any())
            ):
                arr = column.to_numpy(dtype=numpy_dtype, copy=False)
            else:
                return None
    elif isinstance(column, np.ndarray):
        arr = column
    else:
        return None

    if not isinstance(arr, np.ndarray) or arr.ndim != 1:
        return None

    dt = arr.dtype
    if dt.kind == "b" and dt.itemsize == 1:
        canon_dtype = np.dtype("|b1")
    elif dt.kind in ("i", "u") and dt.itemsize in (1, 2, 4, 8):
        endian = "|" if dt.itemsize == 1 else "<"
        canon_dtype = np.dtype(f"{endian}{dt.kind}{dt.itemsize}")
    elif dt.kind == "f" and dt.itemsize in (2, 4, 8):
        canon_dtype = np.dtype(f"<f{dt.itemsize}")
    else:
        return None

    n_rows = int(arr.shape[0])
    hasher = hashlib.sha256()
    hasher.update(_CANONICAL_COL_PREFIX)
    hasher.update(canon_dtype.str.encode("ascii"))
    hasher.update(f"\0ndim=1\0len={n_rows}\0".encode("ascii"))

    for start in range(0, n_rows, _CANONICAL_HASH_CHUNK_ROWS):
        chunk = arr[start : start + _CANONICAL_HASH_CHUNK_ROWS]
        if dt.kind == "f":
            buf = np.array(chunk, dtype=canon_dtype, order="C", copy=True)
            buf[buf == 0] = 0.0
            nan_mask = np.isnan(buf)
            if nan_mask.any():
                buf[nan_mask] = np.nan
            hasher.update(buf.tobytes())
        elif dt.kind == "b":
            buf = np.where(chunk, np.uint8(1), np.uint8(0))
            hasher.update(np.ascontiguousarray(buf, dtype=np.uint8).tobytes())
        else:
            buf = np.ascontiguousarray(chunk, dtype=canon_dtype)
            hasher.update(buf.tobytes())
    return hasher.digest()


def _canonical_label_key(label: Any) -> Optional[tuple]:
    """Return a type-safe total-order key for a feature label, or ``None`` if unsupported."""
    from TINTOlib.utils._coord_queries import _label_key

    try:
        return _label_key(label)
    except (TypeError, RecursionError):
        return None


def _canonical_feature_order(X: Any, labels: Any = None) -> np.ndarray:
    """Compute an ephemeral canonical permutation of feature indices ``0..F-1`` from TRAIN data.

    Primary key: exact SHA-256 content digest of each post-transformer TRAIN column
    (see :func:`_canonical_column_content_digest`). Secondary key: typed label identity
    via :func:`TINTOlib.utils._coord_queries._label_key` when supported. Unsupported
    content or label falls back deterministically to the available key without rejecting
    historically valid inputs; truly indistinguishable columns (identical content and
    equal or unsupported labels) preserve their relative input order via Timsort.

    Returns an ``int64`` 1D array ``order`` where ``order[rank] == original_feature_idx``.
    Runs in ``O(N * F + F log F)`` time with bounded transient chunk memory; nothing is
    stored on the encoder.
    """
    if isinstance(X, pd.DataFrame):
        n_features = int(X.shape[1])
        col_labels = list(X.columns) if labels is None else list(labels)
        if len(col_labels) != n_features:
            raise ValueError(
                f"Canonical feature order label count ({len(col_labels)}) does not match "
                f"feature count ({n_features})."
            )
        columns = [X.iloc[:, j] for j in range(n_features)]
    else:
        arr = np.asarray(X)
        if arr.ndim != 2:
            raise ValueError(
                f"Canonical feature order requires a 2D feature matrix (got ndim={arr.ndim})."
            )
        n_features = int(arr.shape[1])
        if labels is None:
            col_labels = None
        else:
            col_labels = list(labels)
            if len(col_labels) != n_features:
                raise ValueError(
                    f"Canonical feature order label count ({len(col_labels)}) does not match "
                    f"feature count ({n_features})."
                )
        columns = [arr[:, j] for j in range(n_features)]

    if n_features == 0:
        return np.empty(0, dtype=np.int64)

    keys = []
    for j in range(n_features):
        digest = _canonical_column_content_digest(columns[j])
        content_part = (0, digest) if digest is not None else (1, b"")
        label_key = None if col_labels is None else _canonical_label_key(col_labels[j])
        label_part = (0, label_key) if label_key is not None else (1, ())
        keys.append((content_part, label_part))

    order = sorted(range(n_features), key=keys.__getitem__)
    return np.asarray(order, dtype=np.int64)


def _strict_int_scalar(value: Any, name: str, *, minimum: int = 1) -> int:
    """Validate a genuine integer scalar (rejecting Python bool, np.bool_, float, str)."""
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
        raise TypeError(f"{name} must be an integer (got {type(value).__name__}).")
    iv = int(value)
    if iv < minimum:
        raise ValueError(f"{name} must be >= {minimum} (got {iv}).")
    return iv


def normalize_tinto_relocate(
    relocate: Any,
    *,
    context: str = "TINTO.relocate",
) -> Optional[str]:
    """Validate and normalize TINTO's strictly canonical ``relocate`` selector.

    Accepts ONLY ``None``, ``"lsa"``, or ``"greedy"``. Rejects booleans
    (including ``np.bool_``), integers (``0``/``1``), non-canonical strings,
    and any other object without warnings or silent coercion.
    """
    if relocate is None:
        return None
    if isinstance(relocate, (bool, np.bool_)):
        raise TypeError(
            f"{context} accepts None, 'lsa', or 'greedy'; booleans are not part of "
            f"the canonical API (got {relocate!r})."
        )
    if type(relocate) is not str:
        raise TypeError(
            f"{context} must be None, 'lsa', or 'greedy' (got {type(relocate).__name__})."
        )
    if relocate not in ALLOWED_RELOCATE_SOLVERS:
        raise ValueError(
            f"{context} must be None, 'lsa', or 'greedy' (got {relocate!r})."
        )
    return relocate


def normalize_param_relocate_and_opt(
    relocate: Any,
    algorithm_opt: Any = _DEFAULT_ALGORITHM_OPT,
    *,
    allow_legacy_bool: bool = True,
    context: str = "ParamImageMethod",
) -> Tuple[Optional[str], str]:
    """Normalize ``(relocate, algorithm_opt)`` for DeepInsight / Fotomics / ParamImageMethod.

    Returns ``(canonical_relocate, effective_algorithm_opt)`` where:
    - ``canonical_relocate`` is ``None``, ``"lsa"``, or ``"greedy"``.
    - ``effective_algorithm_opt`` is ``"lsa"`` or ``"greedy"`` (never a sentinel).

    Preserves historical ``ValueError`` for invalid explicit ``algorithm_opt``
    (including ``algorithm_opt=None``), strictly rejects ``int`` (``0``/``1``)
    and ``np.bool_`` for ``relocate``, and rejects explicit string conflicts.
    Emits no warnings: it is shared by constructors, ``fit``, mapping and load.
    """
    if algorithm_opt is _DEFAULT_ALGORITHM_OPT:
        explicit_opt: Optional[str] = None
    else:
        if type(algorithm_opt) is not str or algorithm_opt not in ALLOWED_RELOCATE_SOLVERS:
            raise ValueError(
                f"{context}: algorithm_opt must be in {list(ALLOWED_RELOCATE_SOLVERS)} "
                f"(got {algorithm_opt!r})."
            )
        explicit_opt = algorithm_opt

    if relocate is None:
        effective_opt = explicit_opt if explicit_opt is not None else constants.linear_sum_assigner
        return None, effective_opt

    if isinstance(relocate, np.bool_):
        raise TypeError(
            f"{context}: relocate does not accept numpy.bool_ (got {relocate!r}); "
            "use None, 'lsa', or 'greedy'."
        )

    if type(relocate) is bool:
        if not allow_legacy_bool:
            raise TypeError(
                f"{context}: relocate accepts None, 'lsa', or 'greedy'; "
                f"booleans are not accepted here (got {relocate!r})."
            )
        effective_opt = explicit_opt if explicit_opt is not None else constants.linear_sum_assigner
        if relocate is False:
            return None, effective_opt
        return effective_opt, effective_opt

    if type(relocate) is str:
        if relocate not in ALLOWED_RELOCATE_SOLVERS:
            raise ValueError(
                f"{context}: relocate must be None, 'lsa', or 'greedy' (got {relocate!r})."
            )
        if explicit_opt is not None and explicit_opt != relocate:
            raise ValueError(
                f"{context}: conflicting relocate={relocate!r} and algorithm_opt={explicit_opt!r}."
            )
        return relocate, relocate

    raise TypeError(
        f"{context}: relocate must be None, 'lsa', or 'greedy' "
        f"(got {type(relocate).__name__})."
    )


def _param_relocate_migration_message(
    class_name: str,
    raw_relocate: Any,
    raw_algorithm_opt: Any,
    relocate_mode: Optional[str],
    effective_opt: str,
) -> Optional[str]:
    """Build the DeepInsight / Fotomics migration message, or ``None`` if not needed.

    ``raw_relocate`` and ``raw_algorithm_opt`` are the caller's arguments before
    normalization; ``relocate_mode`` and ``effective_opt`` are the values already
    validated by :func:`normalize_param_relocate_and_opt`. Pure function: the
    calling constructor emits the warning so that it points at the user's call.
    """
    legacy_bool = type(raw_relocate) is bool
    if not legacy_bool and raw_algorithm_opt is _DEFAULT_ALGORITHM_OPT:
        return None

    head = (
        f"{class_name}: boolean 'relocate' and the 'algorithm_opt' parameter are "
        "deprecated as of TINTOlib 1.4.2 and kept only for temporary compatibility. "
        "The canonical API is relocate=None, 'lsa' or 'greedy'. "
    )
    if relocate_mode is not None:
        if legacy_bool:
            return head + f"Use relocate='{relocate_mode}' and omit algorithm_opt."
        return head + f"Keep relocate='{relocate_mode}' and remove algorithm_opt."
    if effective_opt == constants.linear_sum_assigner:
        return head + (
            "Use relocate=None explicitly and omit algorithm_opt. Since 1.4.3, omitting "
            "relocate as well applies 'lsa' when possible."
        )
    return head + (
        "The legacy independent initial-assignment optimizer "
        f"(algorithm_opt='{effective_opt}' without relocation) is retained for "
        "compatibility and has no universally equivalent canonical replacement. "
        f"Do not switch to relocate='{effective_opt}' just to remove this warning: "
        "that enables additional relocation."
    )


def _grid_sides(pixels: Any, image_shape: Any, context: str) -> Tuple[int, int]:
    """``(height, width)`` of the relocation grid; ``pixels`` is the side of a square one."""
    if pixels is None and image_shape is not None:
        return (
            _strict_int_scalar(image_shape[0], f"{context}.image_size height", minimum=2),
            _strict_int_scalar(image_shape[1], f"{context}.image_size width", minimum=2),
        )
    p = _strict_int_scalar(pixels, f"{context}.pixels", minimum=2)
    return (p, p)


def validate_tinto_active_relocate_config(
    *,
    relocate: Any,
    algorithm: Any,
    submatrix: Any,
    blur: Any,
    pixels: Any,
    distance: Any = 2,
    steps: Any = 4,
    amplification: Any = np.pi,
    option: Any = "mean",
    train_m: Any = True,
    context: str = "TINTO",
    image_shape: Any = None,
) -> Optional[str]:
    """Validate TINTO ``relocate`` and active-relocate domain invariants.

    When ``relocate`` is ``None``, returns ``None`` immediately without adding
    restrictions to legacy TINTO configurations.
    When ``relocate`` is ``"lsa"`` or ``"greedy"``, enforces identical domain
    invariants across ``__init__``, ``fit``, ``loadHyperparameters``,
    ``transform``, and ``coordinates_``:
    - ``algorithm == 'PCA'`` (rejects ``'t-SNE'`` and unknown algorithms),
    - ``submatrix is True`` (strict Python bool; rejects ``submatrix=False``),
    - ``blur`` and ``train_m`` are strict Python bools (``train_m`` is consumed
      by COORD validation and blur metadata),
    - ``option in ('mean', 'maximum')`` (consumed by submatrix renderer and
      blur metadata even when ``blur=False``),
    - ``pixels`` is a strict integer ``>= 2`` (or, when it is ``None``, both
      sides of the non-square ``image_shape`` are),
    - when ``blur is True``, accredited submatrix blur parameters (strict positive
      integer ``distance`` and ``steps``, positive finite ``amplification``).
    """
    mode = normalize_tinto_relocate(relocate, context=f"{context}.relocate")
    if mode is None:
        return None

    if type(algorithm) is not str or algorithm != constants.pca_algorithm:
        raise ValueError(
            f"{context}: relocate={mode!r} is supported only with algorithm='PCA' "
            f"(got algorithm={algorithm!r})."
        )
    if type(submatrix) is not bool or submatrix is not True:
        raise ValueError(
            f"{context}: relocate={mode!r} requires submatrix=True "
            f"(got submatrix={submatrix!r})."
        )
    if type(blur) is not bool:
        raise TypeError(
            f"{context}: blur must be a Python bool when relocate={mode!r} "
            f"(got {type(blur).__name__})."
        )
    if type(train_m) is not bool:
        raise TypeError(
            f"{context}: train_m must be a Python bool when relocate={mode!r} "
            f"(got {type(train_m).__name__})."
        )
    if type(option) is not str or option not in _ALLOWED_TINTO_BLUR_OPTIONS:
        raise ValueError(
            f"{context}: option must be in {_ALLOWED_TINTO_BLUR_OPTIONS} when "
            f"relocate={mode!r} (got {option!r})."
        )
    _grid_sides(pixels, image_shape, context)

    if blur is True:
        _strict_int_scalar(distance, f"{context}.distance", minimum=1)
        _strict_int_scalar(steps, f"{context}.steps", minimum=1)
        if isinstance(amplification, (bool, np.bool_)) or not isinstance(
            amplification, (int, float, np.integer, np.floating)
        ):
            raise TypeError(
                f"{context}: amplification must be a finite positive real number when "
                f"blur=True and relocate={mode!r} (got {type(amplification).__name__})."
            )
        amp_f = float(amplification)
        if not math.isfinite(amp_f) or amp_f <= 0.0:
            raise ValueError(
                f"{context}: amplification must be finite and > 0 when blur=True and "
                f"relocate={mode!r} (got {amplification!r})."
            )
    return mode


REQUIRED_TINTO_ACTIVE_PIPELINE_KEYS: Tuple[str, ...] = (
    "algorithm",
    "submatrix",
    "blur",
    "pixels",
    "distance",
    "steps",
    "amplification",
    "option",
    "train_m",
    "problem",
    "transformer",
    "zoom",
    "format",
    "cmap",
    "png_clip",
    "png_range",
    "_fitted",
)


def validate_tinto_active_pipeline_fields(
    variables: dict,
    *,
    context: str = "TINTO",
) -> None:
    """Validate explicit presence and narrow domain of effective pipeline/render fields on active pickle load.

    Prevents silent inheritance of ``transformer`` or pipeline/render config from
    a previously configured or fitted receiver. Explicit ``None`` is accepted for
    ``transformer``, ``cmap``, and ``png_range`` (key presence is required, not
    non-None). Does not claim to inspect opaque internal state of arbitrary
    third-party transformers beyond checking a callable ``transform`` method when
    non-None.
    """
    mode = variables.get("relocate")
    for key in REQUIRED_TINTO_ACTIVE_PIPELINE_KEYS:
        if key not in variables:
            raise ValueError(
                f"Loaded {context} state with relocate={mode!r} is missing required "
                f"pipeline/render field {key!r} (receiver inheritance is forbidden)."
            )

    raw_fitted = variables["_fitted"]
    if type(raw_fitted) is not bool:
        raise ValueError(
            f"Loaded {context} state with relocate={mode!r} has invalid '_fitted' indicator "
            f"(expected bool, got {type(raw_fitted).__name__}: {raw_fitted!r})."
        )

    prob = variables["problem"]
    if type(prob) is not str or prob not in constants.allowed_values_for_problem:
        raise ValueError(
            f"Loaded {context} state with relocate={mode!r} has invalid problem={prob!r} "
            f"(allowed: {constants.allowed_values_for_problem})."
        )

    _strict_int_scalar(variables["zoom"], f"{context}.zoom", minimum=1)

    tr = variables["transformer"]
    if tr is not None and not callable(getattr(tr, "transform", None)):
        raise TypeError(
            f"Loaded {context} state with relocate={mode!r} has invalid transformer "
            f"of type {type(tr).__name__} (expected None or object with callable transform())."
        )

    cmap_val = variables["cmap"]
    if cmap_val is not None:
        import matplotlib.pyplot as plt

        if type(cmap_val) is not str or cmap_val not in plt.colormaps():
            raise ValueError(
                f"Loaded {context} state with relocate={mode!r} has invalid cmap={cmap_val!r}."
            )


def validate_unique_feature_labels(columns: Any, *, context: str = "TINTO") -> list:
    """Validate that feature column labels are unambiguous (no duplicates) for active relocate."""
    cols = list(columns)
    try:
        has_dup = len(set(cols)) != len(cols)
    except TypeError:
        has_dup = any(cols[i] == cols[j] for i in range(len(cols)) for j in range(i + 1, len(cols)))
    if has_dup:
        raise ValueError(
            f"{context}: active relocate requires unique feature column names "
            "(duplicate feature labels make transform schema alignment ambiguous)."
        )
    return cols


def validate_tinto_relocated_coords_state(
    pos_pixel_caract: Any,
    m_matrix: Any,
    pixels: Any,
    *,
    expected_n_features: Optional[int] = None,
    context: str = "TINTO",
    image_shape: Any = None,
) -> np.ndarray:
    """Validate learned TINTO relocated coordinates and occupancy matrix ``m``.

    Requires real NumPy ndarrays actually consumed by the submatrix renderer
    (rejecting Python lists/tuples that lack ``.shape``) and genuine integer
    dtypes for ``pos_pixel_caract``.
    """
    height, width = _grid_sides(pixels, image_shape, context)
    if pos_pixel_caract is None:
        raise ValueError(f"{context}: active relocate state is missing pos_pixel_caract.")
    if not isinstance(pos_pixel_caract, np.ndarray):
        raise ValueError(
            f"{context}: pos_pixel_caract must be a NumPy ndarray under active relocate "
            f"(got {type(pos_pixel_caract).__name__})."
        )
    if pos_pixel_caract.ndim != 2 or pos_pixel_caract.shape[1] != 2 or pos_pixel_caract.shape[0] < 2:
        raise ValueError(
            f"{context}: invalid pos_pixel_caract shape {pos_pixel_caract.shape} for active relocate."
        )
    if pos_pixel_caract.dtype.kind not in ("i", "u"):
        raise ValueError(
            f"{context}: pos_pixel_caract must have a genuine integer dtype under active relocate "
            f"(got dtype {pos_pixel_caract.dtype!r})."
        )
    if (
        pos_pixel_caract.dtype.kind == "u"
        and pos_pixel_caract.dtype.itemsize >= 8
        and np.any(pos_pixel_caract >= np.uint64(max(height, width)))
    ):
        raise ValueError(
            f"{context}: pos_pixel_caract unsigned integer coordinates exceed grid size "
            f"{height if height == width else (height, width)}."
        )
    coords = np.array(pos_pixel_caract, dtype=np.int64, copy=True)
    n_features = coords.shape[0]
    if expected_n_features is not None and n_features != expected_n_features:
        raise ValueError(
            f"{context}: pos_pixel_caract length ({n_features}) disagrees with expected "
            f"feature count ({expected_n_features})."
        )
    if n_features > height * width:
        raise ValueError(
            f"{context}: CAPACITY_EXCEEDED in persisted state: F={n_features} > pixels^2={height * width}."
        )
    if np.any(coords < 0) or np.any(coords >= (height, width)):
        limit = str(height - 1) if height == width else f"({height - 1}, {width - 1})"
        raise ValueError(
            f"{context}: pos_pixel_caract coordinates out of bounds [0, {limit}]."
        )
    if len(np.unique(coords, axis=0)) != n_features:
        raise ValueError(
            f"{context}: active relocate state violates injectivity (duplicate coordinates detected)."
        )
    if m_matrix is None:
        raise ValueError(f"{context}: active relocate state is missing raster template matrix m.")
    if not isinstance(m_matrix, np.ndarray):
        raise ValueError(
            f"{context}: matrix m must be a NumPy ndarray exposing .shape under active relocate "
            f"(got {type(m_matrix).__name__})."
        )
    if m_matrix.ndim != 2 or m_matrix.shape != (height, width):
        raise ValueError(
            f"{context}: matrix m shape {m_matrix.shape} disagrees with pixels ({height}, {width})."
        )
    if m_matrix.dtype.kind not in ("f", "i", "u"):
        raise ValueError(
            f"{context}: matrix m must have a numeric dtype under active relocate "
            f"(got dtype {m_matrix.dtype!r})."
        )
    if not np.isfinite(m_matrix).all():
        raise ValueError(f"{context}: matrix m contains non-finite values under active relocate.")
    return coords


def validate_tinto_active_relocated_state(
    *,
    relocate: Any,
    relocate_fit_mode: Any,
    algorithm: Any,
    submatrix: Any,
    blur: Any,
    pixels: Any,
    distance: Any,
    steps: Any,
    amplification: Any,
    option: Any,
    train_m: Any,
    pos_pixel_caract: Any,
    m_matrix: Any,
    features_mapping: Any,
    context: str = "TINTO",
    image_shape: Any = None,
) -> Tuple[str, np.ndarray, list]:
    """Unified validator for fitted active-relocate TINTO state across load, transform, and COORD.

    Enforces:
    1. Active configuration invariants (``relocate in ('lsa', 'greedy')``,
       ``algorithm == 'PCA'``, ``submatrix is True``, strict ``bool`` ``blur``
       and ``train_m``, valid ``option``, ``pixels >= 2``, and accredited blur
       parameters when ``blur is True``).
    2. Fit-mode binding: persisted ``_relocate_fit_mode`` must strictly match
       current ``relocate`` (preventing post-fit mode switching without refit).
    3. Real runtime layout structures: ``pos_pixel_caract`` and ``m`` are real
       NumPy ndarrays, ``_features_mapping`` is a valid DataFrame with unique
       feature labels and genuine integer ``row``/``column`` dtypes
       (``allow_exact_float=False``), coordinates match ``pos_pixel_caract``,
       and centers are strictly injective even when ``blur=True``.
    """
    mode = validate_tinto_active_relocate_config(
        relocate=relocate,
        algorithm=algorithm,
        submatrix=submatrix,
        blur=blur,
        pixels=pixels,
        distance=distance,
        steps=steps,
        amplification=amplification,
        option=option,
        train_m=train_m,
        context=context,
        image_shape=image_shape,
    )
    if mode is None:
        raise ValueError(f"{context}: active relocate state validation requires relocate='lsa' or 'greedy'.")

    if type(relocate_fit_mode) is not str or relocate_fit_mode != mode:
        raise ValueError(
            f"{context}: active relocate selector ({mode!r}) does not match fitted mode "
            f"(_relocate_fit_mode={relocate_fit_mode!r}); refit the encoder."
        )

    from TINTOlib.utils.coordinates import (
        coerce_exact_int_vector,
        validate_features_mapping_structure,
    )

    try:
        fmap = validate_features_mapping_structure(features_mapping, owner=context)
    except RuntimeError as exc:
        raise ValueError(str(exc)) from exc

    expected_features = validate_unique_feature_labels(
        fmap["feature"].tolist(), context=context
    )
    if len(expected_features) < 2:
        raise ValueError(
            f"{context}: active relocate state requires at least 2 features (got {len(expected_features)})."
        )

    coords = validate_tinto_relocated_coords_state(
        pos_pixel_caract,
        m_matrix,
        pixels,
        expected_n_features=len(expected_features),
        context=context,
        image_shape=image_shape,
    )

    try:
        map_r = coerce_exact_int_vector(
            fmap["row"].to_numpy(copy=True),
            f"{context}.map_row",
            allow_exact_float=False,
        )
        map_c = coerce_exact_int_vector(
            fmap["column"].to_numpy(copy=True),
            f"{context}.map_column",
            allow_exact_float=False,
        )
    except RuntimeError as exc:
        raise ValueError(str(exc)) from exc

    if not (np.array_equal(coords[:, 0], map_r) and np.array_equal(coords[:, 1], map_c)):
        raise ValueError(
            f"{context}: active relocate _features_mapping disagrees with pos_pixel_caract."
        )

    return mode, coords, expected_features


def _validate_solver_assignment(
    row_idx: Any,
    col_idx: Any,
    n_features: int,
    n_pixels: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """Strictly verify solver output indices: 1D genuine integers, bijective rows, unique cols."""
    r_arr = np.asarray(row_idx)
    c_arr = np.asarray(col_idx)
    if r_arr.ndim != 1 or c_arr.ndim != 1:
        raise RuntimeError(
            f"Relocation solver returned non-1D indices: row={r_arr.shape}, col={c_arr.shape}."
        )
    if r_arr.dtype.kind not in ("i", "u") or c_arr.dtype.kind not in ("i", "u"):
        raise RuntimeError(
            "Relocation solver returned non-integer index dtypes: "
            f"row={r_arr.dtype!r}, col={c_arr.dtype!r}."
        )
    if r_arr.shape[0] != n_features or c_arr.shape[0] != n_features:
        raise RuntimeError(
            "Relocation solver returned incomplete assignment: "
            f"got ({r_arr.shape[0]}, {c_arr.shape[0]}), expected {n_features}."
        )
    if r_arr.dtype.kind == "u" and r_arr.dtype.itemsize >= 8 and np.any(r_arr >= np.uint64(n_features)):
        raise RuntimeError("Relocation solver row_idx out of bounds.")
    if c_arr.dtype.kind == "u" and c_arr.dtype.itemsize >= 8 and np.any(c_arr >= np.uint64(n_pixels)):
        raise RuntimeError("Relocation solver col_idx out of bounds.")

    r_i64 = np.array(r_arr, dtype=np.int64, copy=True)
    c_i64 = np.array(c_arr, dtype=np.int64, copy=True)
    if np.any(r_i64 < 0) or np.any(r_i64 >= n_features) or len(np.unique(r_i64)) != n_features:
        raise RuntimeError("Relocation solver row_idx does not bijectively cover 0..F-1.")
    if np.any(c_i64 < 0) or np.any(c_i64 >= n_pixels) or len(np.unique(c_i64)) != n_features:
        raise RuntimeError("Relocation solver col_idx is out of range or not injective.")
    return r_i64, c_i64


def _dispatch_tinto_assignment_solver(
    cost_matrix: np.ndarray,
    solver: str,
    *,
    random_seed=1,
) -> Tuple[Any, Any]:
    """Dispatch TINTO E2 global assignment to LSA or lazy optional greedy backend (zero fallback)."""
    if solver == constants.linear_sum_assigner:
        return linear_sum_assignment(cost_matrix)
    if solver == constants.greedy_assigner:
        return _greedy_minimize(cost_matrix, random_seed=random_seed, role=_TINTO_E2)
    raise ValueError(f"Unsupported relocation solver: {solver!r}")


def solve_tinto_e2_relocation(
    X_train: Any,
    *,
    pixels: int,
    random_seed: int,
    solver: str,
    metric: Any = None,
    _feature_order: Any = None,
    _image_shape: Any = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Execute the TINTO-PCA E2 global relocation operator with faithful geometry/cost and optional canonical assignment ordering.

    Geometry and displacement cost reproduce
    ``tinto_pca_relocator_referencia_E2_20261017.py`` (SHA-256
    ``f88d8b9ffb33151812aee4a972fbf6c5da54695e5af4d7d91a7366baf7ea0e28``) without
    rounding or epsilon perturbation:
    1. Validate 2D finite float64 preprocessed ``X_train``, ``pixels >= 2``,
       ``min(N, F) >= 2``, ``F <= pixels * pixels``, ``metric``, and (when
       supplied) internal ``_feature_order`` BEFORE PCA or cost allocation.
    2. Compute ``Z = PCA(n_components=2, random_state=random_seed).fit(X.T).transform(X.T)``
       on the original feature order (never reordered before PCA).
    3. Center ``Z``, compute enclosing square ``maxi = math.ceil(float(radius.max()))``
       (rejecting ``maxi <= 0`` with ``ValueError("PCA_DEGENERATE: ...")``),
       shift to quadrant vertices, and compute continuous grid coords ``q`` in
       ``[0, pixels - 1]``. ``Z``, ``shifted``, and ``vertices`` remain in the
       original feature order.
    4. Materialize row-major grid ``[(r, c) for r in range(p) for c in range(p)]``
       and the exact unperturbed displacement cost. With ``metric=None`` it is
       the historical squared Euclidean ``cdist(q_rows, grid, metric="sqeuclidean")``;
       with an explicit ``metric`` (``"manhattan"``, ``"euclidean"``,
       ``"sqeuclidean"``, ``"chebyshev"`` or ``("minkowski", p)``) it is
       :func:`TINTOlib.utils.relocate_metric.relocation_cost_matrix` on the same
       ``q_rows`` and ``grid`` (unweighted). When internal ``_feature_order`` is
       provided (active ``TINTO._fitAlg``), ``q_rows = q[_feature_order]`` so the
       assignment solver sees rows in canonical feature order without duplicating
       the ``F x P`` cost matrix; when omitted (direct utility calls),
       ``q_rows = q`` preserves historical input-row tie-breaking.
    5. Solve global injective assignment via ``solver`` (``"lsa"`` or lazy
       optional ``"greedy"`` without fallback), validate integer indices in the
       solver domain, remap ``row_idx`` through ``_feature_order`` back to
       original feature indices before building ``coords`` and ``m_matrix``, and
       verify postconditions (``U == F``) without retaining the ``O(F * P)`` cost
       matrix or raw training data.

    A non-square grid is requested with ``pixels=None`` and ``_image_shape=(h, w)``:
    the first projected axis spans ``[0, h - 1]``, the second ``[0, w - 1]``, and the
    row-major grid has ``h * w`` cells.

    Tie-breaking and solver scope:
    - For ``solver="lsa"``, canonical row ordering preserves the global minimum
      objective of the exact same unperturbed problem; when multiple optimal
      assignments tie on cost, the chosen layout can differ from historical
      input-order tie-breaking.
    - For ``solver="greedy"``, canonical row ordering can change the heuristic
      search trajectory and final cost even without ties; no global optimality
      or universal parity across versions/backends/embeddings is claimed.

    Returns:
        ``(coords, m_matrix, shifted_coords, vertices, pca_coords)`` where
        ``coords`` has shape ``(F, 2)`` and dtype ``int64`` in ``(row, col)``
        order aligned with TINTO's submatrix renderer.
    """
    solver_mode = normalize_tinto_relocate(solver, context="TINTO.relocate")
    if solver_mode is None:
        raise ValueError("solve_tinto_e2_relocation requires an active solver ('lsa' or 'greedy').")

    height, width = _grid_sides(pixels, _image_shape, "TINTO")

    X = np.asarray(X_train, dtype=np.float64)
    if X.ndim != 2 or X.size == 0 or not np.isfinite(X).all():
        raise ValueError("X_train debe ser una matriz numerica finita de rango 2")
    n_samples, n_features = X.shape
    if min(n_samples, n_features) < 2:
        raise ValueError("Se requieren 2 componentes PCA y una rejilla valida")
    n_pixels = height * width
    if n_features > n_pixels:
        limit = "pixels * pixels" if height == width else "height * width"
        raise ValueError(
            f"CAPACITY_EXCEEDED: F={n_features} > {limit} ({n_pixels})"
        )
    # After every pre-existing input check and before any PCA or cost allocation.
    metric_mode = normalize_relocate_metric(metric, context="TINTO.relocate_metric")
    feature_order: Optional[np.ndarray] = None
    if _feature_order is not None:
        feature_order = _validate_canonical_feature_order(
            _feature_order, n_features, context="TINTO._feature_order"
        )

    X_trans = X.T
    Z = PCA(n_components=2, random_state=random_seed).fit(X_trans).transform(X_trans)
    if Z.shape != (n_features, 2) or not np.isfinite(Z).all():
        raise ValueError("PCA_NONFINITE: PCA projection produced non-finite coordinates")

    centered = Z - Z.mean(axis=0, keepdims=True)
    radius = np.sqrt((centered * centered).sum(axis=1))
    max_radius = float(radius.max())
    if not math.isfinite(max_radius):
        raise ValueError("PCA_NONFINITE: non-finite projection radius")
    maxi = math.ceil(max_radius)
    if maxi <= 0:
        raise ValueError("PCA_DEGENERATE: centroide y radio no validos")

    vertices = np.array(
        [
            [-maxi, maxi],
            [-maxi, -maxi],
            [maxi, -maxi],
            [maxi, maxi],
        ],
        dtype=np.float64,
    )
    shifted = centered - vertices[0]
    shifted_vertices = vertices - vertices[0]
    span = height - 1 if height == width else np.array([height - 1, width - 1])
    q = np.abs((shifted / shifted_vertices[2, 0]) * span)
    if not np.isfinite(q).all() or (q < 0).any() or (q > span + 1e-10).any():
        raise ValueError("Invalid continuous grid coordinates")

    grid = np.array([(r, c) for r in range(height) for c in range(width)], dtype=np.float64)
    q_rows = q if feature_order is None else q[feature_order]
    if metric_mode is None:
        cost = cdist(q_rows, grid, metric="sqeuclidean")
    else:
        cost = relocation_cost_matrix(q_rows, grid, metric_mode)
    if cost.shape != (n_features, n_pixels) or not np.isfinite(cost).all():
        raise ValueError("Relocation cost matrix is non-finite or has invalid shape")

    if solver_mode == constants.greedy_assigner:
        raw_row_idx, raw_col_idx = _dispatch_tinto_assignment_solver(
            cost, solver_mode, random_seed=random_seed
        )
    else:
        raw_row_idx, raw_col_idx = _dispatch_tinto_assignment_solver(cost, solver_mode)
    row_idx, col_idx = _validate_solver_assignment(raw_row_idx, raw_col_idx, n_features, n_pixels)
    orig_row_idx = row_idx if feature_order is None else feature_order[row_idx]

    coords = np.empty((n_features, 2), dtype=np.int64)
    coords[orig_row_idx] = grid[col_idx].astype(np.int64)
    if (
        coords.shape != (n_features, 2)
        or np.any(coords < 0)
        or np.any(coords >= (height, width))
        or len(np.unique(coords, axis=0)) != n_features
    ):
        raise RuntimeError("Relocation solver no produjo una inyeccion valida")

    m_matrix = np.zeros((height, width), dtype=np.float64)
    m_matrix[coords[:, 0], coords[:, 1]] = 1.0
    return coords, m_matrix, shifted, vertices, Z
