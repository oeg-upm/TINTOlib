"""``MorphologyReport.plot``: the report drawn with Matplotlib, only from what it keeps."""

from __future__ import annotations

import math
from collections import Counter

import numpy as np

from . import _reasons
from ._document_text import DOMAIN_LABELS
from ._practices import shares

# Okabe and Ito colors, which stay apart with the common forms of color blindness.
_S, _J_ONLY, _BACKGROUND, _UNDETERMINED = "#D55E00", "#56B4E9", "#3C3C3C", "#F0E442"
_BARS = "#0072B2"
_NONE = "#F1F1EE"  # "no feature", as in the figure of the pixels
_MAX_IMAGES = 8
_COMPACT_SIZE = (7.2, 4.4)  # inches: the overview of the saved report
_HINT = (
    "choose the rows to see, for example "
    "images=encoder.transform_to_arrays(X_train.iloc[100:104])"
)
_METHOD_NAMES = {"Clusters": "CLUSTERS"}
_VARIANT_NAMES = {"no_blur_relocated": "no blur, relocated"}


def method_title(contract):
    """``"CLUSTERS (kmeans)"``, ``"TINTO (no blur, relocated)"``."""
    title = _METHOD_NAMES.get(contract["method"], str(contract["method"]))
    variant = contract["variant"]
    if variant is not None:
        title += f" ({_VARIANT_NAMES.get(variant, str(variant).replace('_', ' '))})"
    return title


def integer_ticks(first, last):
    """Integer rows or columns, at most about ten."""
    step = max(1, math.ceil((last - first + 1) / 10))
    return list(range(first, last + 1, step))


def plot(report, states, *, channel=None, images=None, new_figure, compact=False):
    """See :meth:`MorphologyReport.plot`; ``states`` is the order of the five states.

    ``compact``: the overview of the saved report, with the two maps only and no ``images``.
    """
    names = _channel_names(report)
    index = channel_index(channel, names)
    shown = None if images is None else _check_images(report, images, index)

    size = _COMPACT_SIZE if compact else (15, 5.2 if shown is None else 9)
    figure = new_figure(figsize=size, constrained_layout=True)
    # Inches. The layout does two passes and, with panels of fixed aspect, does not always
    # settle: without more room the legend under them ends at the edge of the figure.
    figure.get_layout_engine().set(h_pad=0.12)
    top = figure
    if shown is not None:  # subfigures: the images do not share columns with the panels
        top, low = figure.subfigures(2, 1, height_ratios=[1.35, 1])
    widths = [1, 1] if compact else [1, 1.1, 1.1]
    panels = top.subplots(1, len(widths), width_ratios=widths)
    axes = dict(zip(("domains", "multiplicity", "states"), panels))
    _domains(axes["domains"], report, index, fontsize=8 if compact else 9)
    _multiplicity(top, axes["multiplicity"], report, index)
    if not compact:
        _states(axes["states"], report, states)
    if shown is not None:
        rows = np.atleast_1d(low.subplots(1, max(4, len(shown))))
        for panel in rows[len(shown):]:
            panel.axis("off")
        panels = list(rows[:len(shown)])
        minimum, maximum = float(shown.min()), float(shown.max())
        for position, (panel, image) in enumerate(zip(panels, shown)):
            drawn = panel.imshow(
                image, cmap="gray", vmin=minimum, vmax=maximum, interpolation="nearest"
            )
            panel.set_title(f"synthetic image {position}", fontsize=10)
            panel.set_xticks([])
            panel.set_yticks([])
        low.colorbar(drawn, ax=list(rows), label="native value", shrink=0.8)
        axes["images"] = panels

    title = method_title(report.contract)
    if len(names) > 1:
        title += f" - channel {names[index]}"
    figure.suptitle(title, fontsize=14)
    return axes


def _channel_names(report):
    table = report.supports["summary"]
    return list(table[table["domain"] == "G"]["channel"])


def channel_index(channel, names):
    if channel is None:
        return 0
    if isinstance(channel, str) and channel in names:
        return names.index(channel)
    if (
        isinstance(channel, (int, np.integer)) and not isinstance(channel, (bool, np.bool_))
        and 0 <= channel < len(names)
    ):
        return int(channel)
    existing = ", ".join(repr(name) for name in names)
    raise ValueError(
        f"channel={channel!r} does not exist: the measured channels are {existing} "
        f"(positions 0 to {len(names) - 1})"
    )


def _check_images(report, images, index):
    """``(n, height, width)`` of the channel shown, or an error that says what is wrong."""
    # ``images`` is the name of the argument.
    if not isinstance(images, np.ndarray) or images.ndim not in (3, 4):
        raise ValueError(
            "images must be the array returned by encoder.transform_to_arrays(), of shape "
            "(n, height, width) or (n, height, width, channels)"
        )
    if not len(images):
        raise ValueError("images is empty; " + _HINT)
    if len(images) > _MAX_IMAGES:
        raise ValueError(
            f"at most {_MAX_IMAGES} synthetic images can be shown (got {len(images)}); " + _HINT
        )
    contract = report.contract
    if contract["zoom"] is not None:
        zoom = contract["zoom"]
        expected = tuple(side * zoom for side in contract["canvas"])
        channels = contract["native_channels"]
        found = 1 if images.ndim == 3 else images.shape[3]
        if images.shape[1:3] != expected or found != channels:
            raise ValueError(
                f"synthetic images of this encoder have height and width {expected} "
                "(image size times zoom) "
                f"and {channels} channel(s); got an array of shape {images.shape}"
            )
    if images.ndim == 3:
        return images
    # A single measured channel can be stored repeated, as SuperTML does.
    return images[..., index if index < images.shape[3] else 0]


def not_evaluable(panel, why):
    """An empty panel that says why. ``why`` is a sentence."""
    import textwrap

    panel.text(
        0.5, 0.5, "not evaluable\n" + textwrap.fill(why, 34), ha="center", va="center",
        transform=panel.transAxes,
    )
    panel.set_xticks([])
    panel.set_yticks([])


def _ticks(panel, shape):
    panel.set_xticks(integer_ticks(0, shape[1] - 1))
    panel.set_yticks(integer_ticks(0, shape[0] - 1))


def _plane(array, index):
    return array if array.ndim == 2 else array[:, :, index]


def _reason(report, domain, index):
    table = report.supports["summary"]
    code = table[table["domain"] == domain]["reason"].iloc[index]
    return _reasons.sentence(code, report.probe["estimated_seconds"])


def class_map(masks, index):
    """``(codes, [(label, color, cells)])``: one exclusive class per pixel of one channel."""
    joined = _plane(masks["J"], index)
    classes = []
    if masks["V"] is None:
        classes.append(("J: changed by a feature (variation not evaluated)", _J_ONLY, joined))
    else:
        effective = joined & _plane(masks["V"], index)
        classes.append((DOMAIN_LABELS["S"], _S, effective))
        classes.append((DOMAIN_LABELS["J"], _J_ONLY, joined & ~effective))
    if masks["B"] is not None:
        classes.append((DOMAIN_LABELS["B"], _BACKGROUND, _plane(masks["B"], index)))
    classes.append((
        DOMAIN_LABELS["undetermined"], _UNDETERMINED, _plane(masks["undetermined"], index)
    ))
    codes = np.zeros(joined.shape, dtype=np.int64)
    for code, (_, _, mask) in enumerate(classes):
        codes[mask] = code
    return codes, [(label, color, int(np.count_nonzero(mask))) for label, color, mask in classes]


def under_the_numbers(panel):
    """A transform whose y = 0 is under the ticks of the horizontal axis and their numbers, for
    ``bbox_transform`` of a legend; its x goes from 0 to 1 across the panel."""
    from matplotlib import rcParams
    from matplotlib.font_manager import FontProperties
    from matplotlib.transforms import offset_copy

    # A distance in points: a share of the height of the panel is almost nothing when the
    # synthetic image is wide.
    below = (
        rcParams["xtick.major.size"] + rcParams["xtick.major.pad"]
        + 1.4 * FontProperties(size=rcParams["xtick.labelsize"]).get_size_in_points()
    )
    return offset_copy(panel.transAxes, fig=panel.figure, y=-below, units="points")


def _domains(panel, report, index, fontsize=9):
    from matplotlib.colors import ListedColormap
    from matplotlib.patches import Patch

    panel.set_title("What each pixel is")
    masks = report.supports["masks"]
    if masks["J"] is None:
        not_evaluable(panel, _reason(report, "J", index))
        return
    codes, classes = class_map(masks, index)
    colors = [color for _, color, _ in classes]
    panel.imshow(
        codes, cmap=ListedColormap(colors), vmin=-0.5, vmax=len(colors) - 0.5,
        interpolation="nearest",
    )
    _ticks(panel, codes.shape)
    present = [entry for entry in classes if entry[2]]
    written = shares([cells / codes.size for _, _, cells in present])
    panel.legend(
        handles=[
            Patch(color=color, label=f"{label} ({share})")
            for (label, color, _), share in zip(present, written)
        ],
        loc="upper center", bbox_to_anchor=(0.5, 0), bbox_transform=under_the_numbers(panel),
        frameon=False, fontsize=fontsize,
    )


def _multiplicity(figure, panel, report, index):
    from matplotlib import colormaps
    from matplotlib.colors import ListedColormap
    from matplotlib.ticker import MaxNLocator

    panel.set_title("How many features change it")
    multiplicity = report.supports["multiplicity"]
    if multiplicity is None:
        not_evaluable(panel, _reason(report, "J", index))
        return
    values = _plane(multiplicity, index)
    top = int(values.max())
    blues = colormaps["Blues"](np.linspace(0.35, 1.0, top))
    drawn = panel.imshow(
        values, cmap=ListedColormap([_NONE, *blues]), vmin=-0.5, vmax=top + 0.5,
        interpolation="nearest",
    )
    figure.colorbar(drawn, ax=panel, ticks=MaxNLocator(integer=True))
    _ticks(panel, values.shape)


def _states(panel, report, states):
    counts = Counter(report.features["state"])
    values = [counts.get(state, 0) for state in states]
    positions = list(range(len(states)))
    panel.barh(positions, values, color=_BARS)
    panel.set_yticks(positions)
    panel.set_yticklabels([state.replace("_", " ") for state in states])
    panel.invert_yaxis()
    for position, value in zip(positions, values):
        panel.text(value, position, f" {value}", va="center")
    panel.set_xlim(0, max(values) * 1.15 + 0.5)
    panel.set_title("State of the features")
