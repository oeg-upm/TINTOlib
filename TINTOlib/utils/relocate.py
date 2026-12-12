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
  Euclidean LSAP operator (``TintoPcaRelocator``) verbatim on preprocessed TRAIN
  features with strict capacity, finiteness, and injectivity validation.
- Greedy solver dispatch (``asymmetric_greedy_search`` / ``numba``) is strictly
  lazy on fit only, with zero silent fallback to LSA and zero dependency during
  ``loadHyperparameters`` or ``transform``.
- ``solve_tinto_e2_relocation(..., metric=...)`` optionally replaces ONLY the
  displacement cost (see :mod:`TINTOlib.utils.relocate_metric`); ``metric=None``
  keeps the historical call verbatim.
"""

from __future__ import annotations

import math
from typing import Any, Optional, Tuple

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist
from sklearn.decomposition import PCA

import TINTOlib.utils.constants as constants
from TINTOlib.utils.relocate_metric import normalize_relocate_metric, relocation_cost_matrix


class _DefaultAlgorithmOptType:
    """Internal sentinel distinguishing omitted transitional ``algorithm_opt`` from explicit values."""

    __slots__ = ()

    def __repr__(self) -> str:
        return "<default: 'lsa'>"


_DEFAULT_ALGORITHM_OPT = _DefaultAlgorithmOptType()

ALLOWED_RELOCATE_SOLVERS: Tuple[str, ...] = (
    constants.linear_sum_assigner,
    constants.greedy_assigner,
)
_ALLOWED_TINTO_BLUR_OPTIONS: Tuple[str, ...] = ("mean", "maximum")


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
        return head + "Use relocate=None (the default) and omit algorithm_opt."
    return head + (
        "The legacy independent initial-assignment optimizer "
        f"(algorithm_opt='{effective_opt}' without relocation) is retained for "
        "compatibility and has no universally equivalent canonical replacement. "
        f"Do not switch to relocate='{effective_opt}' just to remove this warning: "
        "that enables additional relocation."
    )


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
    - ``pixels`` is a strict integer ``>= 2``,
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
    _strict_int_scalar(pixels, f"{context}.pixels", minimum=2)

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
) -> np.ndarray:
    """Validate learned TINTO relocated coordinates and occupancy matrix ``m``.

    Requires real NumPy ndarrays actually consumed by the submatrix renderer
    (rejecting Python lists/tuples that lack ``.shape``) and genuine integer
    dtypes for ``pos_pixel_caract``.
    """
    p = _strict_int_scalar(pixels, f"{context}.pixels", minimum=2)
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
        and np.any(pos_pixel_caract >= np.uint64(p))
    ):
        raise ValueError(
            f"{context}: pos_pixel_caract unsigned integer coordinates exceed grid size {p}."
        )
    coords = np.array(pos_pixel_caract, dtype=np.int64, copy=True)
    n_features = coords.shape[0]
    if expected_n_features is not None and n_features != expected_n_features:
        raise ValueError(
            f"{context}: pos_pixel_caract length ({n_features}) disagrees with expected "
            f"feature count ({expected_n_features})."
        )
    if n_features > p * p:
        raise ValueError(
            f"{context}: CAPACITY_EXCEEDED in persisted state: F={n_features} > pixels^2={p * p}."
        )
    if np.any(coords < 0) or np.any(coords >= p):
        raise ValueError(
            f"{context}: pos_pixel_caract coordinates out of bounds [0, {p - 1}]."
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
    if m_matrix.ndim != 2 or m_matrix.shape != (p, p):
        raise ValueError(
            f"{context}: matrix m shape {m_matrix.shape} disagrees with pixels ({p}, {p})."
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
) -> Tuple[Any, Any]:
    """Dispatch TINTO E2 global assignment to LSA or lazy optional greedy backend (zero fallback)."""
    if solver == constants.linear_sum_assigner:
        return linear_sum_assignment(cost_matrix)
    if solver == constants.greedy_assigner:
        try:
            from asymmetric_greedy_search import AsymmetricGreedySearch
        except ImportError as exc:
            raise ImportError(
                "The greedy assignment algorithm requires optional dependencies. "
                "Install them with: pip install 'TINTOlib[greedy]'"
            ) from exc
        ags = AsymmetricGreedySearch(backend="numba")
        return ags.optimize(cost_matrix, minimize=True, shuffle=True)
    raise ValueError(f"Unsupported relocation solver: {solver!r}")


def solve_tinto_e2_relocation(
    X_train: Any,
    *,
    pixels: int,
    random_seed: int,
    solver: str,
    metric: Any = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Execute the faithful TINTO-PCA E2 global quadratic relocation operator.

    Reproduces ``tinto_pca_relocator_referencia_E2_20261017.py`` (SHA-256
    ``f88d8b9ffb33151812aee4a972fbf6c5da54695e5af4d7d91a7366baf7ea0e28``):
    1. Validate 2D finite float64 preprocessed ``X_train``, ``pixels >= 2``,
       ``min(N, F) >= 2``, and ``F <= pixels * pixels`` BEFORE cost allocation.
    2. Compute ``Z = PCA(n_components=2, random_state=random_seed).fit(X.T).transform(X.T)``.
    3. Center ``Z``, compute enclosing square ``maxi = math.ceil(float(radius.max()))``
       (rejecting ``maxi <= 0`` with ``ValueError("PCA_DEGENERATE: ...")``),
       shift to quadrant vertices, and compute continuous grid coords ``q`` in
       ``[0, pixels - 1]``.
    4. Materialize row-major grid ``[(r, c) for r in range(p) for c in range(p)]``
       and the displacement cost. With ``metric=None`` it is the historical
       squared Euclidean ``cdist(q, grid, metric="sqeuclidean")``; with an
       explicit ``metric`` (``"manhattan"``, ``"euclidean"``, ``"sqeuclidean"``,
       ``"chebyshev"`` or ``("minkowski", p)``) it is
       :func:`TINTOlib.utils.relocate_metric.relocation_cost_matrix` on the same
       ``q`` and ``grid`` (unweighted; the explicit ``"sqeuclidean"`` is the same
       ``cdist`` call). Only this cost changes: the PCA embedding, ``q``, the
       grid, the global ``F x P`` problem and the solver are the same.
    5. Solve global injective assignment via ``solver`` (``"lsa"`` or lazy
       optional ``"greedy"`` without fallback), validate integer indices and
       postconditions (``U == F``), and return compact layout arrays without
       retaining the ``O(F * P)`` cost matrix or raw training data.

    Returns:
        ``(coords, m_matrix, shifted_coords, vertices, pca_coords)`` where
        ``coords`` has shape ``(F, 2)`` and dtype ``int64`` in ``(row, col)``
        order aligned with TINTO's submatrix renderer.
    """
    solver_mode = normalize_tinto_relocate(solver, context="TINTO.relocate")
    if solver_mode is None:
        raise ValueError("solve_tinto_e2_relocation requires an active solver ('lsa' or 'greedy').")

    p = _strict_int_scalar(pixels, "TINTO.pixels", minimum=2)

    X = np.asarray(X_train, dtype=np.float64)
    if X.ndim != 2 or X.size == 0 or not np.isfinite(X).all():
        raise ValueError("X_train debe ser una matriz numerica finita de rango 2")
    n_samples, n_features = X.shape
    if min(n_samples, n_features) < 2:
        raise ValueError("Se requieren 2 componentes PCA y una rejilla valida")
    n_pixels = p * p
    if n_features > n_pixels:
        raise ValueError(
            f"CAPACITY_EXCEEDED: F={n_features} > pixels * pixels ({n_pixels})"
        )
    # After every pre-existing input check and before any PCA or cost allocation.
    metric_mode = normalize_relocate_metric(metric, context="TINTO.relocate_metric")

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
    q = np.abs((shifted / shifted_vertices[2, 0]) * (p - 1))
    if not np.isfinite(q).all() or (q < 0).any() or (q > (p - 1) + 1e-10).any():
        raise ValueError("Invalid continuous grid coordinates")

    grid = np.array([(r, c) for r in range(p) for c in range(p)], dtype=np.float64)
    if metric_mode is None:
        cost = cdist(q, grid, metric="sqeuclidean")
    else:
        cost = relocation_cost_matrix(q, grid, metric_mode)
    if cost.shape != (n_features, n_pixels) or not np.isfinite(cost).all():
        raise ValueError("Relocation cost matrix is non-finite or has invalid shape")

    raw_row_idx, raw_col_idx = _dispatch_tinto_assignment_solver(cost, solver_mode)
    row_idx, col_idx = _validate_solver_assignment(raw_row_idx, raw_col_idx, n_features, n_pixels)

    coords = np.empty((n_features, 2), dtype=np.int64)
    coords[row_idx] = grid[col_idx].astype(np.int64)
    if (
        coords.shape != (n_features, 2)
        or np.any(coords < 0)
        or np.any(coords >= p)
        or len(np.unique(coords, axis=0)) != n_features
    ):
        raise RuntimeError("Relocation solver no produjo una inyeccion valida")

    m_matrix = np.zeros((p, p), dtype=np.float64)
    m_matrix[coords[:, 0], coords[:, 1]] = 1.0
    return coords, m_matrix, shifted, vertices, Z
