"""Measures of the layout: similar features close together, and canvas sizes to compare."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
from scipy.spatial.distance import pdist
from scipy.stats import rankdata

from TINTOlib.utils.image_size import AUTO, SQUARED, resolve_shape

from ._contract import MAPPING_METHODS

SIMILARITY_COLUMNS = ("image_distance", "pairs", "median", "q25", "q75")
PAIR_COLUMNS = ("feature_a", "feature_b", "image_distance", "data_distance")
SIZE_COLUMNS = ("canvas", "image_size", "pixels", "items", "spare_pixels", "is_square")
_MAX_FEATURES = 3000  # above it, the pairs are not compared
_MAX_PAIR_FEATURES = 64  # above it, the report does not keep every pair
_ROOM = ("TINTO", "DeepInsight", "Fotomics")  # their canvas does not follow the features


# ------------------------------------------------------------------ similarity


def _not_evaluated(reason):
    return {
        "table": pd.DataFrame(columns=list(SIMILARITY_COLUMNS)), "pairs": None,
        "spearman": float("nan"), "distance": None, "own_distance": None, "rows": 0,
        "reason": reason,
    }


def _data_distance(method, parameters, values):
    """``(condensed distances between columns, name, whether the method uses it)``."""
    if method == "IGTD":
        chosen = parameters.get("fea_dist_method")
        if chosen in ("Pearson", "Spearman"):
            ranked = rankdata(values, axis=0) if chosen == "Spearman" else values
            with np.errstate(invalid="ignore", divide="ignore"):
                found = pdist(ranked.T, "correlation")
            return found, f"1 - {chosen} correlation", True
        return pdist(values.T, "euclidean"), "euclidean", chosen == "Euclidean"
    return pdist(values.T, "euclidean"), "euclidean", method != "Fotomics"


def _spearman(first, second):
    if len(first) < 3 or np.ptp(first) == 0 or np.ptp(second) == 0:
        return float("nan")
    return float(np.corrcoef(rankdata(first), rankdata(second))[0, 1])


def similarity(encoder, contract, rows):
    """Distance in the synthetic image against difference in the data, for every pair.

    ``rows``: the TRAIN rows chosen for the report, with the columns of ``fit``.
    """
    if contract.method is None:
        return _not_evaluated("unknown_encoder_class")
    if contract.method not in MAPPING_METHODS:
        return _not_evaluated("not_placed_by_similarity")
    if contract.coordinates is None:
        return _not_evaluated("layout_unavailable")
    d = rows.shape[1]
    if d > _MAX_FEATURES:
        return _not_evaluated("too_many_features")
    try:
        values = rows
        if encoder.transformer != None:  # noqa: E711 - the same test as transform
            values = encoder.transformer.transform(rows.copy())
        values = np.asarray(values, dtype=np.float64)
        if values.shape != rows.shape:
            raise ValueError(values.shape)
    except Exception:  # a custom transformer
        return _not_evaluated("transformer_failed")

    places = np.stack(contract.coordinates, axis=1).astype(np.float64)
    manhattan = (
        contract.method == "IGTD"
        and contract.parameters.get("image_dist_method") == "Manhattan"
    )
    image = pdist(places, "cityblock" if manhattan else "euclidean")
    data, name, own = _data_distance(contract.method, contract.parameters, values)

    finite = np.isfinite(image) & np.isfinite(data)
    near, far = image[finite], data[finite]
    keys = np.rint(near)
    records = []
    for key in np.unique(keys):
        inside = keys == key
        q25, median, q75 = np.quantile(far[inside], (0.25, 0.5, 0.75))
        records.append((
            float(near[inside].mean()), int(inside.sum()), float(median), float(q25), float(q75)
        ))

    pairs = None
    if d <= _MAX_PAIR_FEATURES:
        first, second = np.triu_indices(d, 1)  # the order of pdist
        labels = list(rows.columns)
        pairs = pd.DataFrame({
            "feature_a": pd.Series([labels[i] for i in first], dtype=object),
            "feature_b": pd.Series([labels[j] for j in second], dtype=object),
            "image_distance": image, "data_distance": data,
        }, columns=list(PAIR_COLUMNS))
    return {
        "table": pd.DataFrame(records, columns=list(SIMILARITY_COLUMNS)), "pairs": pairs,
        "spearman": _spearman(near, far), "distance": name, "own_distance": own,
        "rows": len(rows), "reason": None,
    }


# ------------------------------------------------------------------ canvas sizes


def items_of(report):
    """``(number of things to place, what they are)``, or ``(None, None)`` without own sizes."""
    method = report._method
    if method in MAPPING_METHODS:
        return len(report.features), "features"
    if method != "Clusters":
        return None, None
    variant = report.contract["variant"]
    if variant == "kde":
        return len(report.features), "features"
    layout = report._layout
    number = max(
        sum(place["channel"] == channel for place in layout["places"])
        for channel in layout["channels"]
    )
    number = number or report.contract["parameters"].get("n_clusters")
    if not number:
        return None, None
    return int(number), "factors" if variant == "factor" else "clusters"


def canvas_sizes(report):
    """See :meth:`MorphologyReport.canvas_sizes`."""
    number, _ = items_of(report)
    canvas = report.contract["canvas"]
    if number is None or canvas is None:
        return pd.DataFrame(columns=list(SIZE_COLUMNS))
    method = report._method
    current = (int(canvas[0]), int(canvas[1]))
    sizes = [("square", resolve_shape(SQUARED, number)), ("compact", resolve_shape(AUTO, number))]
    if method in _ROOM:
        sizes.append(("room", resolve_shape(SQUARED, 2 * number)))
        sizes = [(name, size) for name, size in sizes if min(size) >= 2]
    if method == "DeepInsight" and report.contract["parameters"].get("algorithm_rd") == "t-SNE":
        sizes = [(name, size) for name, size in sizes if min(size) < number]
    records, seen = [], set()
    for name, size in [("current", current), *sizes]:
        size = (int(size[0]), int(size[1]))
        if size in seen:
            continue
        seen.add(size)
        pixels = math.prod(size)
        records.append((name, size, pixels, number, pixels - number, size[0] == size[1]))
    return pd.DataFrame(records, columns=list(SIZE_COLUMNS))
