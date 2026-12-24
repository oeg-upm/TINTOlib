"""The single place where ``image_size`` is validated and turned into a canvas shape.

A canvas shape is ``(height, width) == (rows, columns)`` of the image before ``zoom``.
Encoders store one of three canonical requests: ``"auto"``, ``"squared"`` or a
``(height, width)`` tuple of Python integers.

``"auto"`` is the shape of smallest area that holds every item with
``height <= width <= 2 * height``; ties go to the smallest ``width / height``.
``"squared"`` is the smallest square that holds every item. Both are pure geometry:
neither optimises a layout metric.
"""

from __future__ import annotations

import math
import warnings

import numpy as np

from TINTOlib.utils.image_io import _int

DEFAULT = "default"
AUTO = "auto"
SQUARED = "squared"

# Canvas of IGTD, REFINED and Clusters when no size is given. Change this line to
# make "auto" the default.
ADAPTIVE_DEFAULT = SQUARED

# What "default" (or omitting image_size) means for each method.
DEFAULT_IMAGE_SIZE = {
    "IGTD": ADAPTIVE_DEFAULT,
    "REFINED": ADAPTIVE_DEFAULT,
    "Clusters": ADAPTIVE_DEFAULT,
    "TINTO": (20, 20),
    "DeepInsight": (20, 20),
    "Fotomics": (20, 20),
    "SuperTML": (224, 224),
    "FeatureWrap": (8, 8),
}

# Only these methods size the canvas from the number of items seen in fit.
_ADAPTIVE_METHODS = ("IGTD", "REFINED", "Clusters")
_POLICIES = (AUTO, SQUARED)


class _Unset:
    """Private marker of an omitted legacy argument. It is never stored in an encoder."""

    __slots__ = ()

    def __repr__(self) -> str:
        return "<unset>"


UNSET = _Unset()


def _allowed_values(method: str) -> str:
    if method in _ADAPTIVE_METHODS:
        return "'default', 'auto', 'squared' or a (height, width) tuple"
    return "'default' or a (height, width) tuple"


def check_image_size(value, method: str):
    """Validate the user argument of ``method`` and return its canonical request.

    The result is ``"default"``, ``"auto"``, ``"squared"`` or ``(height, width)``.
    Wrong types raise ``TypeError`` and wrong values raise ``ValueError``.
    """
    allowed = _allowed_values(method)
    if isinstance(value, str):
        if value == DEFAULT:
            return DEFAULT
        if value in _POLICIES and method in _ADAPTIVE_METHODS:
            return str(value)
        raise ValueError(f"image_size={value!r} is not valid for {method}; use {allowed}.")
    if isinstance(value, (int, np.integer)) and not isinstance(value, (bool, np.bool_)):
        raise TypeError(
            f"image_size must be {allowed}, not a single integer; "
            f"for a square canvas use image_size=({int(value)}, {int(value)})."
        )
    if not isinstance(value, tuple):
        raise TypeError(f"image_size must be {allowed} (got {type(value).__name__}).")
    if len(value) != 2:
        raise ValueError(f"image_size must be {allowed} (got a tuple of length {len(value)}).")
    return (_int(value[0], "image_size height", 1), _int(value[1], "image_size width", 1))


def request_for(method: str, checked):
    """Replace ``"default"`` with the default of ``method``."""
    return DEFAULT_IMAGE_SIZE[method] if checked == DEFAULT else checked


def _ceil_sqrt(n: int) -> int:
    return math.isqrt(n - 1) + 1


def _compact_shape(n: int):
    """Smallest area with ``height <= width <= 2 * height``; then the squarest one."""
    best = None
    # A square of side ceil(sqrt(n)) is admissible, so no better shape is taller.
    for height in range(1, _ceil_sqrt(n) + 1):
        width = max(height, -(-n // height))
        if width > 2 * height:
            continue
        if best is None:
            best = (height, width)
            continue
        area, best_area = height * width, best[0] * best[1]
        # width / height < best_width / best_height, compared with integers only.
        if area < best_area or (area == best_area and width * best[0] < best[1] * height):
            best = (height, width)
    return best


def resolve_shape(request, n_items: int):
    """Turn a canonical request into ``(height, width)`` for ``n_items`` items."""
    if request == AUTO:
        return _compact_shape(max(int(n_items), 1))
    if request == SQUARED:
        side = _ceil_sqrt(max(int(n_items), 1))
        return (side, side)
    height, width = request
    return (height, width)


def check_capacity(shape, n_items: int, items: str = "features",
                   argument: str = "image_size") -> None:
    """Raise when the canvas cannot give one pixel to each item."""
    height, width = shape
    if n_items > height * width:
        raise ValueError(
            f"image_size ({height}, {width}) holds {height * width} pixels but there are "
            f"{n_items} {items}; use a larger {argument}."
        )


def split_shape(shape):
    """Return ``(side, None)`` for a square canvas and ``(None, shape)`` otherwise."""
    height, width = shape
    if height == width:
        return height, None
    return None, (height, width)


def joined_shape(side, shape):
    """Inverse of :func:`split_shape`; the legacy ``side`` wins when it is set."""
    if side is None and shape is not None:
        return (shape[0], shape[1])
    return (side, side)


def check_loaded_shape(value, owner: str):
    """Validate a persisted ``(height, width)`` before the receiver is modified."""
    if value is None:
        return None
    if type(value) is not tuple or len(value) != 2 or not all(
        isinstance(v, (int, np.integer)) and not isinstance(v, (bool, np.bool_)) and v >= 1
        for v in value
    ):
        raise ValueError(f"Invalid saved {owner} state: image shape {value!r}.")
    return (int(value[0]), int(value[1]))


def reject_legacy_conflict(legacy_name: str, checked) -> None:
    """A deprecated size argument cannot be combined with ``image_size``."""
    if checked != DEFAULT:
        raise ValueError(
            f"`{legacy_name}` and `image_size` cannot be used together; "
            f"remove the deprecated `{legacy_name}`."
        )


def _shown(value) -> str:
    if isinstance(value, (int, np.integer)) and not isinstance(value, (bool, np.bool_)):
        return str(int(value))
    return repr(value)


def warn_legacy(legacy_name: str, pair) -> None:
    """Emit the deprecation notice. Call it directly from the encoder ``__init__``."""
    try:
        height, width = pair
        replacement = f"({_shown(height)}, {_shown(width)})"
    except (TypeError, ValueError):
        replacement = "(height, width)"
    warnings.warn(
        f"`{legacy_name}` is deprecated and will be removed in a future version; "
        f"use `image_size={replacement}` instead.",
        FutureWarning,
        stacklevel=3,
    )
