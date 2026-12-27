"""``order_audit`` and ``seed_audit``: how much the native synthetic images change between fits.

They fit new encoders, made by a function of the caller. ``analyze_morphology`` never calls
them and no encoder of the caller is touched.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from TINTOlib.abstractImageMethod import AbstractImageMethod, _silent_fits
from TINTOlib.utils import constants
from TINTOlib.utils.image_io import _int

from . import _probe
from ._batch import equal_up_to_rounding
from ._contract import _METHODS, Contract
from ._spatial import float_chunks

COLUMNS = (
    "run", "index", "result", "n_rows", "n_invalid_rows", "n_identical", "mean_abs_difference",
    "max_abs_difference", "features_moved", "reason",
)


def order_audit(make_encoder, X_train, *, n_permutations=3, random_state=0, max_rows=50):
    """Compare the synthetic images of new encoders fitted with the columns in other orders.

    It fits ``2 + n_permutations`` encoders, which can be slow: one with the columns in their
    order (the reference), the same again (``repeat``) and one per random permutation. If the
    repeated fit already differs, the method is not deterministic with that configuration and
    the other differences cannot be attributed to the order. A few permutations may not detect
    a dependence that exists. A difference is not an error and does not say which fit is better.

    Parameters:
    - make_encoder: ``make_encoder()`` returns a new, unfitted encoder each time it is called.
      It must use ``problem="unsupervised"``: ``X_train`` has no target. In the methods that
      do not use the target to place the features, the layout is the same.
    - X_train: DataFrame with the TRAIN feature columns only.
    - n_permutations: number of permutations of the columns.
    - random_state: seed of the permutations and of the sample of rows.
    - max_rows: rows drawn and compared (``None``, all); the fits always use all of them.

    Returns:
    - DataFrame, one row per comparison: ``run`` (``repeat`` or ``permutation``), ``index``
      (number of the permutation), ``result`` (``identical``, ``rounding_differences``,
      ``different`` or ``shape_changed``), ``n_rows``, ``n_invalid_rows`` (rows that one of the
      two cannot draw), ``n_identical``, ``mean_abs_difference``, ``max_abs_difference``,
      ``features_moved`` (features whose pixel changed; NA without one pixel per feature) and
      ``reason``. When it cannot be evaluated there is a single row, with ``result`` None.
      ``rounding_differences`` means that in every synthetic image no pixel changes by more
      than about a millionth of its value; values that are tiny next to the rest of their image
      are not counted as a change.
    """
    n_permutations = _int(n_permutations, "n_permutations", 1)
    random_state, max_rows = _checked(make_encoder, random_state, max_rows)
    _check_table(X_train)
    n_features = X_train.shape[1]
    generator = np.random.default_rng(random_state)
    identity = np.arange(n_features)
    runs = [("repeat", 0, identity)]
    for i in range(n_permutations):
        order = generator.permutation(n_features)
        while n_features >= 2 and np.array_equal(order, identity):  # it would test nothing
            order = generator.permutation(n_features)
        runs.append(("permutation", i, order))

    encoders, seen = [], []
    for _ in range(len(runs) + 1):
        encoders.append(_new(make_encoder(), seen))
    reason = _not_auditable(encoders)
    if reason is not None:
        return _unevaluated(reason)

    positions = _positions(len(X_train), max_rows, random_state)
    reference = _fitted(encoders[0], X_train, identity)
    rows = [
        _compare(reference, _fitted(encoder, X_train, order), positions, run, index)
        for encoder, (run, index, order) in zip(encoders[1:], runs)
    ]
    return _table(rows)


def seed_audit(make_encoder, X_train, *, seeds=(1, 2, 3), random_state=0, max_rows=50):
    """Compare the synthetic images of new encoders fitted with other random seeds.

    It fits ``1 + len(seeds)`` encoders, which can be slow: one with the first seed (the
    reference), the same again (``repeat``) and one per other seed. If the repeated fit already
    differs, the method is not deterministic with that configuration and the other differences
    cannot be attributed to the seed. A few seeds may not detect a dependence that exists. A
    difference is not an error and does not say which fit is better.

    Parameters:
    - make_encoder: ``make_encoder(seed)`` returns a new, unfitted encoder that uses ``seed``,
      with ``problem="unsupervised"``: ``X_train`` has no target.
    - X_train: DataFrame with the TRAIN feature columns only.
    - seeds: at least two different non-negative integers; the first one is the reference.
    - random_state: seed of the sample of rows.
    - max_rows: rows drawn and compared (``None``, all); the fits always use all of them.

    Returns:
    - DataFrame as in :func:`order_audit`, with ``run`` ``repeat`` or ``seed`` and, in the
      ``seed`` rows, the seed in ``index``.
    """
    if isinstance(seeds, (str, bytes)):
        raise TypeError("seeds must be a sequence of integers")
    seeds = [_int(seed, "seeds", 0) for seed in seeds]
    if len(seeds) < 2 or len(set(seeds)) != len(seeds):
        raise ValueError(f"seeds must be at least two different integers (got {seeds})")
    random_state, max_rows = _checked(make_encoder, random_state, max_rows)
    _check_table(X_train)
    identity = np.arange(X_train.shape[1])

    seen = []
    asked = [seeds[0], *seeds]  # the first encoder and its repetition use the first seed
    encoders = [_new(make_encoder(seed), seen) for seed in asked]
    used = [_seed_of(encoder) for encoder in encoders]
    reason = _not_auditable(encoders)
    if reason is None and all(seed is None for seed in used):
        reason = "encoder_has_no_random_seed"
    if reason is not None:
        return _unevaluated(reason)
    if used != asked:
        raise ValueError(
            f"make_encoder does not use its argument: the seeds {seeds} give encoders with the "
            f"seeds {used}"
        )

    positions = _positions(len(X_train), max_rows, random_state)
    reference = _fitted(encoders[0], X_train, identity)
    runs = [("repeat", 0)] + [("seed", seed) for seed in seeds[1:]]
    rows = [  # encoders[1] repeats the reference; the others have the other seeds
        _compare(reference, _fitted(encoder, X_train, identity), positions, run, index)
        for encoder, (run, index) in zip(encoders[1:], runs)
    ]
    return _table(rows)


# ------------------------------------------------------------------ checks


def _checked(make_encoder, random_state, max_rows):
    if not callable(make_encoder):
        raise TypeError("make_encoder must be a function that returns a new encoder")
    random_state = _int(random_state, "random_state", 0)
    if max_rows is not None:
        max_rows = _int(max_rows, "max_rows", 2)
    return random_state, max_rows


def _check_table(X_train):
    if not isinstance(X_train, pd.DataFrame):
        raise TypeError(
            "X_train must be a pandas DataFrame with the feature columns "
            f"(got {type(X_train).__name__})"
        )
    if len(X_train) < 2:
        raise ValueError(f"X_train must have at least two rows (got {len(X_train)})")
    if X_train.select_dtypes(exclude=["number"]).shape[1] != 0:
        raise TypeError("There are non-numeric features in data")
    if X_train.isna().any().any():
        raise TypeError("There are missing values in data")
    AbstractImageMethod._check_no_infinite_values(X_train)


def _new(encoder, seen):
    """``encoder``, checked to be a new and unfitted TINTOlib encoder; kept in ``seen``."""
    if not isinstance(encoder, AbstractImageMethod):
        raise TypeError(
            f"make_encoder must return a TINTOlib encoder (got {type(encoder).__name__})"
        )
    if any(encoder is other for other in seen):
        raise ValueError("make_encoder must return a different object in each call")
    if encoder._fitted:
        raise ValueError("make_encoder must return an unfitted encoder")
    if not encoder._supports_dual_export():
        raise NotImplementedError(
            f"{type(encoder).__name__} does not support the audits: the class must declare "
            "_supports_dual_export() and implement _img_to_files()."
        )
    seen.append(encoder)
    return encoder


def _method(encoder):
    kind = type(encoder)
    return _METHODS.get((kind.__module__, kind.__qualname__))


def _not_auditable(encoders):
    """``"fit_needs_target"`` if the layout is learned from the target; else check ``problem``."""
    for encoder in encoders:
        method = _method(encoder)
        if (method == "BIE" and encoder.correlated) or (
            method == "SuperTML" and encoder.feature_importance
        ):
            return "fit_needs_target"
    for encoder in encoders:
        if encoder.problem != constants.unsupervised:
            raise ValueError(
                f"make_encoder must use problem='unsupervised' (got {encoder.problem!r}): "
                "X_train has no target. In the methods that do not use the target to place the "
                "features, the layout is the same."
            )
    return None


def _seed_of(encoder):
    return encoder.__dict__.get("random_seed", encoder.__dict__.get("_random_seed"))


# ------------------------------------------------------------------ comparison


class _Fit:
    def __init__(self, encoder, frame, order):
        self.encoder, self.frame, self.order = encoder, frame, order
        self.contract = Contract(encoder, frame)


def _fitted(encoder, X_train, order):
    frame = X_train.iloc[:, order].copy()
    with _silent_fits():  # the audits fit several encoders: none of them prints a summary
        encoder.fit(frame.copy())
    return _Fit(encoder, frame, order)


def _positions(n, max_rows, random_state):
    if max_rows is None or max_rows >= n:
        return np.arange(n)
    generator = np.random.default_rng(random_state)
    return np.sort(generator.choice(n, size=max_rows, replace=False))


def _depends_on_batch(fit, positions):
    if fit.contract.batch_dependent:
        return True
    transformer = fit.encoder.transformer
    if transformer is None:
        return False
    return not _probe.transform_check(transformer, fit.frame.iloc[positions])[1]


def _drawn(fit, positions):
    """``{position: image}`` of the rows that can be drawn."""

    def draw(indices):
        return _probe._render(fit.encoder, fit.frame.iloc[indices])

    found = {}
    for indices, images in _probe._isolating(draw, list(positions)):
        if images is not None:
            found.update(zip(indices, images))
    return found


def _too_large(fit, rows):
    """Whether the images of all the rows, twice, are above the memory limit of one batch."""
    for position in rows:
        one = _drawn(fit, [position])
        if one:
            return 2 * len(rows) * one[position].nbytes > _probe._BATCH_BYTES
    return False


def _moved(reference, other):
    """Features whose pixel changed, or NA without one pixel per feature."""
    before, after = reference.contract.coordinates, other.contract.coordinates
    if before is None or after is None:
        return pd.NA
    where = np.argsort(other.order)  # column k of the other fit is feature order[k]
    return int(np.count_nonzero(
        (before[0] != after[0][where]) | (before[1] != after[1][where])
    ))


def _compare(reference, other, positions, run, index):
    row = dict.fromkeys(COLUMNS, pd.NA)
    row.update(run=run, index=index, result=None, reason=None,
               mean_abs_difference=np.nan, max_abs_difference=np.nan,
               features_moved=_moved(reference, other))
    rows = [int(p) for p in positions]
    together = _depends_on_batch(reference, rows) or _depends_on_batch(other, rows)

    if together and _too_large(reference, rows):
        row.update(reason="batch_too_large")
        return row

    size = len(rows) if together else _probe._PILOT
    start, compared, identical, invalid = 0, 0, 0, 0
    total, cells, largest, rounding = 0.0, 0, 0.0, True
    while start < len(rows):
        block = rows[start:start + size]
        start += len(block)
        first, second = _drawn(reference, block), _drawn(other, block)
        both = [p for p in block if p in first and p in second]
        invalid += len(block) - len(both)
        if not both:
            continue
        image = first[both[0]]
        if image.shape != second[both[0]].shape:
            row.update(result="shape_changed")
            return row
        if not together:
            size = max(1, _probe._BLOCK_BYTES // (2 * image.nbytes))
        rounding = rounding and all(equal_up_to_rounding(first[p], second[p]) for p in both)
        a = np.stack([first[p] for p in both])
        b = np.stack([second[p] for p in both])
        if a.ndim == 3:
            a, b = a[..., None], b[..., None]
        for x, y in zip(float_chunks(a), float_chunks(b)):
            difference = np.abs(x - y)
            identical += int(np.count_nonzero(~difference.any(axis=(1, 2, 3))))
            total += float(difference.sum())
            cells += difference.size
            largest = max(largest, float(difference.max()))
        compared += len(both)

    row.update(n_rows=compared, n_invalid_rows=invalid)
    if not compared:
        row.update(reason="no_valid_rows")
        return row
    if identical == compared:
        result = "identical"
    elif rounding:
        result = "rounding_differences"
    else:
        result = "different"
    row.update(
        result=result, n_identical=identical, mean_abs_difference=total / cells,
        max_abs_difference=largest,
    )
    return row


def _table(rows):
    table = pd.DataFrame(rows, columns=list(COLUMNS))
    for column in ("index", "n_rows", "n_invalid_rows", "n_identical", "features_moved"):
        table[column] = table[column].astype("Int64")
    for column in ("mean_abs_difference", "max_abs_difference"):
        table[column] = table[column].astype(np.float64)
    return table


def _unevaluated(reason):
    row = dict.fromkeys(COLUMNS, pd.NA)
    row.update(run="repeat", result=None, reason=reason, mean_abs_difference=np.nan,
               max_abs_difference=np.nan)
    return _table([row])
