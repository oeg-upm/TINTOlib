"""Supports of the grid and their connectivity.

Masks are ``(height, width, channels)`` inside the module; the report gives them without the
channel axis when only one channel is measured.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import ndimage

DOMAINS = ("G", "J", "V", "S", "B", "undetermined")
_CROSS = np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], dtype=bool)
_COLUMNS = (
    "domain", "channel", "cells", "share", "quality", "reason", "edges", "components",
    "largest_component",
)


def connectivity(mask):
    """Rook-4 edges, connected components and size of the largest one of a 2-D mask."""
    edges = np.count_nonzero(mask[:, :-1] & mask[:, 1:]) + np.count_nonzero(mask[:-1] & mask[1:])
    labels, components = ndimage.label(mask, structure=_CROSS)
    largest = int(np.bincount(labels.ravel())[1:].max()) if components else 0
    return int(edges), int(components), largest


def build_masks(shape, multiplicity, variable, background):
    """The six domains, and the number of background cells that the probe saw changing.

    ``shape`` is ``(height, width, channels)`` or None when no image could be drawn. Each of
    the other arguments is None when it cannot be evaluated.
    """
    masks = dict.fromkeys(DOMAINS)
    if shape is None:
        return masks, None
    masks["G"] = np.ones(shape, dtype=bool)
    if multiplicity is not None:
        masks["J"] = multiplicity > 0
    if variable is not None:
        masks["V"] = variable.copy()
    contradicted = np.zeros((0, 3), dtype=np.int64)
    if background is not None:
        masks["B"] = background.copy()
        if masks["J"] is not None:
            contradicted = np.argwhere(masks["B"] & masks["J"])
            masks["B"] &= ~masks["J"]
    if masks["J"] is not None:
        if masks["V"] is not None:
            masks["S"] = masks["J"] & masks["V"]
        undetermined = ~masks["J"]
        if masks["B"] is not None:
            undetermined &= ~masks["B"]
        masks["undetermined"] = undetermined
    return masks, contradicted


def domain_table(masks, channel_names, qualities, reasons):
    """One row per domain and channel; a domain that cannot be evaluated has no numbers."""
    rows = []
    for domain in DOMAINS:
        mask = masks[domain]
        names = channel_names or (None,)
        for channel, name in enumerate(names):
            if mask is None:
                rows.append((domain, name, pd.NA, np.nan, "not_evaluable", reasons[domain],
                             pd.NA, pd.NA, pd.NA))
                continue
            plane = mask[:, :, channel]
            cells = int(np.count_nonzero(plane))
            rows.append((domain, name, cells, cells / plane.size, qualities[domain], None,
                         *connectivity(plane)))
    table = pd.DataFrame(rows, columns=list(_COLUMNS))
    for column in ("cells", "edges", "components", "largest_component"):
        table[column] = table[column].astype("Int64")
    return table


def published(array):
    """A read-only copy, without the channel axis when there is a single channel."""
    if array is None:
        return None
    if array.shape[2] == 1:
        array = array[:, :, 0]
    array = array.copy()
    array.flags.writeable = False
    return array
