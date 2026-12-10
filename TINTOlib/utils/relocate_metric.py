"""Geometric cost of the displacement made by the ``relocate`` operator.

``relocate_metric`` selects ONLY the cost of moving a variable from a source
position to a destination pixel. It never touches the embedding/projection
distance, the blur distance, the initial-assignment cost, the selection of the
variables that move, their relevance weights, the capacity rules or the
rasterization.

Accepted selector (strict, no normalization of strings):

* ``None``                  native cost of each encoder (decided by the caller)
* ``"manhattan"``           d1 = |dr| + |dc|
* ``"euclidean"``           d2 = sqrt(dr^2 + dc^2)
* ``"sqeuclidean"``         d2^2 (squared cost; NOT a strict metric)
* ``"chebyshev"``           d_inf = max(|dr|, |dc|)
* ``("minkowski", p)``      dp = (|dr|^p + |dc|^p)^(1/p), real ``1 <= p <= 64``

``p == 1`` and ``p == 2`` are canonicalized to ``"manhattan"`` and
``"euclidean"``. The bound ``p <= 64`` is an explicit API policy, not a
mathematical limit: ``dp`` tends to ``d_inf`` only as ``p -> infinity`` and
``p == 64`` is NOT exactly Chebyshev (use ``"chebyshev"`` for that).

Points are ``(row, col)`` pairs expressed in pixel units. The cost is never
normalized, rescaled or perturbed (no epsilon tie-breaking).

All helpers are pure: they never mutate their inputs and keep no state. This
module imports nothing from the rest of the package (no import cycles).
"""

from __future__ import annotations

from typing import Any, Optional, Tuple, Union

import numpy as np
from scipy.spatial.distance import cdist

RELOCATE_METRIC_NAMES: Tuple[str, ...] = ("manhattan", "euclidean", "sqeuclidean", "chebyshev")
MINKOWSKI_TAG = "minkowski"
MINKOWSKI_P_MIN = 1
MINKOWSKI_P_MAX = 64

# scipy.spatial.distance.cdist names for the four named costs.
_CDIST_NAME = {
    "manhattan": "cityblock",
    "euclidean": "euclidean",
    "sqeuclidean": "sqeuclidean",
    "chebyshev": "chebyshev",
}

# Minkowski is evaluated in row blocks of at most this many matrix elements.
# Each block allocates a handful of float64 temporaries (|dr|, |dc|, their
# maximum, a positivity mask, two ratios and two powers: at most 8 live arrays
# of ``block`` elements, i.e. about 8 * 8 B * 2**18 = 16 MiB) on top of the
# final (n, m) float64 result. A single row is the minimum block, so the
# temporaries of a very wide target set scale with its width only.
_MINKOWSKI_BLOCK_ELEMENTS = 1 << 18

RelocateMetric = Union[None, str, Tuple[str, float]]


def _valid_values_text() -> str:
    return (
        "None, 'manhattan', 'euclidean', 'sqeuclidean', 'chebyshev' or "
        f"('minkowski', p) with a real {MINKOWSKI_P_MIN} <= p <= {MINKOWSKI_P_MAX}"
    )


def _minkowski_p(p: Any, context: str) -> float:
    """Validate ``p`` and return it as a Python float (checked on the original value)."""
    if isinstance(p, (bool, np.bool_)):
        raise TypeError(f"{context}: Minkowski p must be a real number, not a boolean (got {p!r}).")
    try:
        if isinstance(p, (int, np.integer)):
            iv = int(p)
            if iv < MINKOWSKI_P_MIN or iv > MINKOWSKI_P_MAX:
                raise ValueError(
                    f"{context}: Minkowski p must satisfy {MINKOWSKI_P_MIN} <= p <= "
                    f"{MINKOWSKI_P_MAX} (got {iv}); use 'chebyshev' for the limit p -> infinity."
                )
            return float(iv)
        if isinstance(p, (float, np.floating)):
            # Domain checks use the original value so that narrowing to float64
            # cannot admit a p that is out of domain in its own precision.
            if bool(np.isnan(p)) or bool(np.isinf(p)):
                raise ValueError(
                    f"{context}: Minkowski p must be finite (got {p!r}); "
                    "use 'chebyshev' for the limit p -> infinity."
                )
            if p < MINKOWSKI_P_MIN or p > MINKOWSKI_P_MAX:
                raise ValueError(
                    f"{context}: Minkowski p must satisfy {MINKOWSKI_P_MIN} <= p <= "
                    f"{MINKOWSKI_P_MAX} (got {p!r}); use 'chebyshev' for the limit p -> infinity."
                )
            return float(p)
    except OverflowError as exc:  # defensive: conversion overflow is a domain error
        raise ValueError(f"{context}: Minkowski p is not representable as a float (got {p!r}).") from exc
    raise TypeError(
        f"{context}: Minkowski p must be a Python/NumPy int or float scalar "
        f"(got {type(p).__name__})."
    )


def normalize_relocate_metric(value: Any, *, context: str = "relocate_metric") -> RelocateMetric:
    """Validate a ``relocate_metric`` selector and return its canonical form.

    Returns ``None``, one of :data:`RELOCATE_METRIC_NAMES`, or the tuple
    ``("minkowski", p)`` with ``p`` a Python float other than 1.0 and 2.0
    (those two are returned as ``"manhattan"`` and ``"euclidean"``).
    Idempotent: canonical output is accepted and returned unchanged.

    Errors: wrong external type (list, int, bool, dict, array, str/tuple
    subclasses...) or a ``p`` of inadmissible type -> ``TypeError``; unknown
    name, malformed tuple/tag or ``p`` outside the domain -> ``ValueError``.
    No case folding, trimming or aliasing is applied.
    """
    if value is None:
        return None
    vtype = type(value)
    if vtype is str:
        if value in RELOCATE_METRIC_NAMES:
            return value
        if value == MINKOWSKI_TAG:
            raise ValueError(
                f"{context}: 'minkowski' needs its exponent: pass ('minkowski', p) "
                f"with {MINKOWSKI_P_MIN} <= p <= {MINKOWSKI_P_MAX}."
            )
        raise ValueError(f"{context}: unknown metric {value!r}; valid values: {_valid_values_text()}.")
    if vtype is tuple:
        if len(value) != 2:
            raise ValueError(
                f"{context}: a tuple selector must be ('minkowski', p) (got {len(value)} items); "
                f"valid values: {_valid_values_text()}."
            )
        tag, p = value
        # Type first: never compare an arbitrary object (e.g. an array) with a string.
        if type(tag) is not str or tag != MINKOWSKI_TAG:
            raise ValueError(
                f"{context}: a tuple selector must start with the string 'minkowski'; "
                f"valid values: {_valid_values_text()}."
            )
        pf = _minkowski_p(p, context)
        if pf == 1.0:
            return "manhattan"
        if pf == 2.0:
            return "euclidean"
        return (MINKOWSKI_TAG, pf)
    raise TypeError(
        f"{context} must be None, a metric name or ('minkowski', p) "
        f"(got {vtype.__name__}); valid values: {_valid_values_text()}."
    )


def require_active_relocate_for_metric(mode: Optional[str], metric: RelocateMetric, *, context: str) -> None:
    """Reject a non-None metric when ``relocate`` (already canonical) is inactive.

    With ``relocate=None`` the relocation cost is never evaluated, so accepting
    a metric would silently ignore it.
    """
    if metric is not None and mode is None:
        raise ValueError(
            f"{context}: relocate_metric={metric!r} requires an active relocation "
            "(relocate='lsa' or 'greedy'); with relocate=None the relocation cost is not used."
        )


def _as_points(value: Any, name: str) -> np.ndarray:
    arr = np.asarray(value)
    if arr.dtype.kind not in "iuf":
        raise TypeError(f"relocation_cost_matrix: {name} must have a real numeric dtype (got {arr.dtype!r}).")
    if arr.ndim != 2 or arr.shape[1] != 2 or arr.shape[0] < 1:
        raise ValueError(f"relocation_cost_matrix: {name} must have shape (n, 2) with n >= 1 (got {arr.shape}).")
    out = np.ascontiguousarray(arr, dtype=np.float64)
    if not np.isfinite(out).all():
        raise ValueError(f"relocation_cost_matrix: {name} must be finite.")
    return out


def _as_weights(value: Any, n_rows: int) -> np.ndarray:
    arr = np.asarray(value)
    if arr.dtype.kind not in "iuf":
        raise TypeError(f"relocation_cost_matrix: weights must have a real numeric dtype (got {arr.dtype!r}).")
    if arr.ndim != 1 or arr.shape[0] != n_rows:
        raise ValueError(
            f"relocation_cost_matrix: weights must have shape ({n_rows},) (got {arr.shape})."
        )
    out = np.ascontiguousarray(arr, dtype=np.float64)
    if not np.isfinite(out).all() or not (out > 0.0).all():
        raise ValueError("relocation_cost_matrix: weights must be finite and strictly positive.")
    return out


def _minkowski_cost(sources: np.ndarray, targets: np.ndarray, p: float) -> np.ndarray:
    """dp = m * ((a/m)**p + (b/m)**p)**(1/p) with m = max(|dr|, |dc|); exactly 0 when m == 0.

    The ratios lie in [0, 1] and at least one equals 1, so the sum lies in [1, 2]:
    the powers cannot overflow, a ratio that underflows is benign (the dominant
    term is exactly 1) and no division by zero occurs. Evaluated in row blocks.
    """
    n, m_targets = sources.shape[0], targets.shape[0]
    out = np.empty((n, m_targets), dtype=np.float64)
    rows = max(1, _MINKOWSKI_BLOCK_ELEMENTS // m_targets)
    inv_p = 1.0 / p
    tr = targets[:, 0][None, :]
    tc = targets[:, 1][None, :]
    for start in range(0, n, rows):
        stop = min(n, start + rows)
        with np.errstate(all="ignore"):
            dr = np.abs(sources[start:stop, 0:1] - tr)
            dc = np.abs(sources[start:stop, 1:2] - tc)
        if not (np.isfinite(dr).all() and np.isfinite(dc).all()):
            raise ValueError("relocation_cost_matrix: a coordinate difference is not representable in float64.")
        mx = np.maximum(dr, dc)
        positive = mx > 0.0
        safe = np.where(positive, mx, 1.0)
        with np.errstate(all="ignore"):
            ratio_sum = np.power(dr / safe, p) + np.power(dc / safe, p)
            block = np.where(positive, mx * np.power(ratio_sum, inv_p), 0.0)
        out[start:stop] = block
    return out


def relocation_cost_matrix(
    sources: Any,
    targets: Any,
    metric: RelocateMetric,
    *,
    weights: Any = None,
) -> np.ndarray:
    """Cost matrix ``C[i, j] = w_i * phi(sources[i] - targets[j])`` as fresh float64 (C-contiguous).

    ``metric`` must be a computable selector (a name or a Minkowski tuple);
    ``None`` is not computable here: the native branch of each encoder decides
    before calling this function. Named costs use ``scipy.spatial.distance.cdist``
    on the float64 inputs in the given row/column order (so ``"sqeuclidean"`` is
    the very call of the native TINTO operator); Minkowski uses the stable
    blocked kernel above.

    ``weights`` (optional, one per source row, finite and strictly positive) are
    applied here exactly once as a row multiplier AFTER the distance; callers
    must not weight the result again. No cost normalization, no epsilon
    tie-breaking: row and column order is preserved. A non-finite final cost
    (overflowing difference, norm or weighting) raises ``ValueError``; nothing
    is saturated or imputed.
    """
    canonical = normalize_relocate_metric(metric, context="relocation_cost_matrix.metric")
    if canonical is None:
        raise ValueError(
            "relocation_cost_matrix: None is not a computable metric; the native cost of "
            "each encoder is selected by the caller before using this helper."
        )
    src = _as_points(sources, "sources")
    dst = _as_points(targets, "targets")
    w = None if weights is None else _as_weights(weights, src.shape[0])

    if type(canonical) is str:
        cost = cdist(src, dst, metric=_CDIST_NAME[canonical])
    else:
        cost = _minkowski_cost(src, dst, canonical[1])
    cost = np.ascontiguousarray(cost, dtype=np.float64)
    if w is not None:
        with np.errstate(all="ignore"):
            np.multiply(cost, w[:, None], out=cost)
    if not np.isfinite(cost).all():
        raise ValueError("relocation_cost_matrix: the relocation cost is not finite (overflow); nothing was saturated.")
    return cost
