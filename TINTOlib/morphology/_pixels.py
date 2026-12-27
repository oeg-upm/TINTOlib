"""What each pixel of the unzoomed grid holds: ``pixel_map`` and ``plot_pixels``.

:func:`build` reads the fitted encoder once, when the report is made, and keeps only positions,
indices of features and counts of samples: no rows and no images.
"""

from __future__ import annotations

import math
import textwrap
import time
import warnings

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from sklearn.preprocessing import MinMaxScaler, normalize

from TINTOlib.utils.LogScaler import LogScaler

from . import _plot, _reasons
from ._contract import MAPPING_METHODS

COLUMNS = (
    "channel", "row", "column", "height", "width", "holds", "features", "feature_index",
    "n_features", "entity_id", "n_samples", "label", "visible",
)
_PAIR = "pair of features"
_REGIONS = ("BarGraph", "BIE", "Combination", "DistanceMatrix", "SuperTML")
_THREE = ("R", "G", "B")
_WITH_SAMPLES = ("kmeans", "kmedoids", "gaussianMix", "aggloKNN")
_HOLDS = dict.fromkeys(_WITH_SAMPLES, "cluster")
_HOLDS.update(factor="latent factor", kde="feature")

# Colors of the figure.
_EMPTY, _ONE, _SHARED, _PAIRS = "#F1F1EE", "#BFE0F5", "#F5B895", "#CFE8C4"
_MIN_FONT, _MAX_FONT = 7.5, 11.0
_MAX_PLACES = 400  # above it, colors only
_MAX_KEY = 60  # features listed at the side
_MAX_NAMED_PAIRS = 40
_MAX_NAME = 40  # characters of a name in the figure
_MAX_WIDTH, _MAX_HEIGHT = 11.0, 9.0  # inches of the figure
_MAX_KEY_WIDTH = 5.5
_WRAP = 60  # characters of a line of a title in the figure of the saved report
_SAMPLE_PILOT = 1000  # rows that time the count of the samples of each cluster
_TIME = "estimated_time_above_max_seconds"
_TOO_MANY = "too many to label: use report.pixel_map()"
_BLUR_TITLE = "Where each feature has its center"
# the legend of the pixels of the features, without and with blur
_LEGEND = ("one feature", "several features", "no feature")
_LEGEND_BLUR = ("center of one feature", "center of several features", "center of no feature")
_BLUR_NOTE = "each feature is centered here; blur also changes the pixels around it"
_SOME_TOO_MANY = "some pixels hold too many features to write: use report.pixel_map()"
_NOT_NUMBERED = "not every region is numbered: use report.pixel_map()"
_NUMBER_GAP = 0.5  # font sizes left free beside a horizontal number, so as not to meet the next


def _place(channel, row, column, holds, features=(), *, height=1, width=1, entity=None,
           visible=None):
    return {
        "channel": channel, "row": int(row), "column": int(column), "height": int(height),
        "width": int(width), "holds": holds, "feature_index": tuple(int(j) for j in features),
        "entity_id": None if entity is None else int(entity), "n_samples": None,
        "visible": None if visible is None else int(visible),
    }


def build(encoder, contract, frame, max_seconds=None, out_of_time=False):
    """The layout of the report. ``frame``: all the TRAIN rows, with the columns of ``fit``.

    Keys: ``channels``, ``places``, ``pairs`` (channels whose cells are pairs of features,
    built on demand), ``reason`` (why there is no layout, or None), ``shape``,
    ``auto_bounds`` (whether ``png_clip="auto"`` works with the transformer) and
    ``samples_reason`` and ``samples_seconds`` (why the samples of the clusters were not
    counted for lack of time, and the estimate).
    """
    method = contract.method
    layout = {
        "channels": ["L"], "places": [], "pairs": [], "reason": None,
        "shape": contract.logical_shape,
        "auto_bounds": type(encoder.transformer) in (MinMaxScaler, LogScaler),
        "samples_reason": None, "samples_seconds": None,
    }
    if method is None:
        layout["reason"] = "layout_unknown"
    elif method == "Combination":
        layout["channels"] = list(_THREE)
    elif method == "Clusters" and contract.variant == "mixMethod":
        layout["channels"] = list(_THREE)
    if method in MAPPING_METHODS or (method == "Clusters" and contract.variant == "kde"):
        _from_coordinates(contract, layout)
    elif method == "Clusters":
        _from_entities(encoder, contract, frame, layout, max_seconds, out_of_time)
    elif method == "FeatureWrap":
        _from_bits(encoder, contract, layout)
    elif method == "SuperTML" and contract.variant == "VF":
        layout["reason"] = "layout_changes_with_row"
    elif method in _REGIONS:
        _from_regions(encoder, method, contract.n_features, layout)
    return layout


def _from_coordinates(contract, layout):
    """One place per occupied pixel; the features that share it, in the order of ``fit``."""
    if contract.coordinates is None:
        layout["reason"] = "layout_unavailable"
        return
    rows, columns = contract.coordinates
    cells = {}
    for index, cell in enumerate(zip(rows.tolist(), columns.tolist())):
        cells.setdefault(cell, []).append(index)
    for (row, column), features in sorted(cells.items()):
        visible = None
        for index in features:  # TINTO without blur: the last feature written stays
            visible = contract.overwritten_by.get(index, visible)
        layout["places"].append(
            _place("L", row, column, "feature", features, visible=visible)
        )


def _from_entities(encoder, contract, frame, layout, max_seconds, out_of_time):
    try:
        table = encoder.get_entity_coordinates()
    except (RuntimeError, ValueError, TypeError):
        layout["reason"] = "layout_unavailable"
        return
    table = table[table["cell_status"] == "entity"]
    mix = contract.variant == "mixMethod"
    algorithms = {
        int(channel): str(entries["channel_algorithm"].iloc[0])
        for channel, entries in table.groupby("channel", sort=True)
    }
    counted = _samples(encoder, contract, algorithms, frame, layout, max_seconds, out_of_time)
    for entry in table.itertuples(index=False):
        channel = int(entry.channel)
        place = _place(
            _THREE[channel] if mix else "L", entry.row, entry.column,
            _HOLDS[algorithms[channel]], entity=entry.entity_id,
        )
        if channel in counted:
            place["n_samples"] = counted[channel].get(place["entity_id"], 0)
        layout["places"].append(place)
    layout["places"].sort(
        key=lambda p: (layout["channels"].index(p["channel"]), p["row"], p["column"])
    )


def _samples(encoder, contract, algorithms, frame, layout, max_seconds, out_of_time):
    """``{channel: {entity: rows}}`` for the channels whose model assigns rows to clusters.

    All the rows count. With more than 1000, the time is measured on 1000 and scaled, and
    nothing is counted if the estimate is above ``max_seconds``.
    """
    chosen = {c: a for c, a in algorithms.items() if a in _WITH_SAMPLES}
    if not chosen:
        return {}
    if out_of_time:
        layout["samples_reason"] = _TIME
        return {}
    mix = contract.variant == "mixMethod"

    def count(rows):
        found, scaled = {}, None
        for channel, algorithm in chosen.items():
            try:
                if scaled is None:
                    scaled = _scaled(encoder, rows)
                model = encoder.modelList[channel] if mix else encoder.model
                found[channel] = _sizes(encoder, algorithm, model, scaled)
            except Exception:  # an incomplete model: the counts stay unknown
                if "n_samples" not in contract.unavailable:
                    contract.unavailable.append("n_samples")
        return found

    if max_seconds is not None and len(frame) > _SAMPLE_PILOT:
        start = time.perf_counter()
        count(frame.iloc[:_SAMPLE_PILOT])
        estimate = (time.perf_counter() - start) * len(frame) / _SAMPLE_PILOT
        if estimate > max_seconds:
            layout["samples_reason"], layout["samples_seconds"] = _TIME, estimate
            return {}
    return count(frame)


def _scaled(encoder, frame):
    """The rows as ``_transformAlg`` gives them to the models."""
    if encoder.transformer != None:  # noqa: E711 - the same test as transform
        frame = pd.DataFrame(encoder.transformer.transform(frame.copy()), columns=frame.columns)
    return encoder.scale.transform(frame.to_numpy())


def _sizes(encoder, algorithm, model, values):
    """``{entity: number of rows that the fitted model assigns to it}``."""
    if algorithm == "kmedoids":
        labels = np.argmin(cdist(values, model, metric=encoder.metric), axis=1)
    elif algorithm == "aggloKNN":
        labels = model.predict(normalize(values, norm="l2"))
    else:
        labels = model.predict(values)
    found, counts = np.unique(np.asarray(labels), return_counts=True)
    return {int(label): int(count) for label, count in zip(found, counts)}


def _from_regions(encoder, method, n_features, layout):
    try:
        regions = encoder.get_feature_regions()
    except (RuntimeError, ValueError, TypeError, NotImplementedError):
        layout["reason"] = "layout_unavailable"
        return
    pair_channel = {"DistanceMatrix": "L", "Combination": "R"}.get(method)
    if pair_channel is not None:
        layout["pairs"].append(pair_channel)
    cells = {}
    for entry in regions.itertuples(index=False):
        channel = "L" if method == "SuperTML" else str(entry.channel_name)
        if channel == pair_channel:
            continue
        height = entry.logical_row_end - entry.logical_row_start
        width = entry.logical_col_end - entry.logical_col_start
        if height <= 0 or width <= 0:  # a bar without height occupies no pixel
            continue
        key = (
            layout["channels"].index(channel), int(entry.logical_row_start),
            int(entry.logical_col_start), int(height), int(width),
        )
        cells.setdefault(key, []).append(int(entry.feature_index))
    for (channel, row, column, height, width), features in sorted(cells.items()):
        layout["places"].append(_place(
            layout["channels"][channel], row, column, "feature", sorted(features),
            height=height, width=width,
        ))
    if method == "DistanceMatrix":
        layout["shape"] = (n_features, n_features)


def _from_bits(encoder, contract, layout):
    """Each cell of FeatureWrap is a byte: the features whose bits fall in it."""
    state = encoder.__dict__.get("_fw_fit_state")
    size = contract.parameters.get("size")
    if state is None or size is None:
        layout["reason"] = "layout_unavailable"
        return
    height, width = int(size[0]), int(size[1])
    cells, offset = {}, 0
    for index, spec in enumerate(state["columns"]):
        bits = int(spec["width"])
        if bits:
            for cell in range(offset // 8, (offset + bits - 1) // 8 + 1):
                cells.setdefault(cell, []).append(index)
        offset += bits
    for cell, features in sorted(cells.items()):
        row, column = divmod(cell, width)
        layout["places"].append(_place("L", row, column, "feature", features))
    layout["shape"] = (height, width)


# ------------------------------------------------------------------ the table


def channel_position(layout, channel):
    names = layout["channels"]
    return _plot.channel_index(channel, names)


def short(name):
    name = str(name)
    return name if len(name) <= _MAX_NAME else name[:_MAX_NAME - 3] + "..."


def _label(holds, features, entity):
    if holds == "cluster":
        return f"cluster {entity}"
    if holds == "latent factor":
        return f"factor {entity}"
    if holds == _PAIR:
        return f"{features[0]} - {features[1]}"
    return ", ".join(str(name) for name in features)


def _record(place, names):
    features = tuple(names[j] for j in place["feature_index"])
    return (
        place["channel"], place["row"], place["column"], place["height"], place["width"],
        place["holds"], features, place["feature_index"], len(features), place["entity_id"],
        place["n_samples"], _label(place["holds"], features, place["entity_id"]),
        place["visible"],
    )


def _pairs(channel, names):
    """The d x d cells of a channel of pairs: ``row feature - column feature``."""
    rows = []
    for i, first in enumerate(names):
        for j, second in enumerate(names):
            holds = "feature" if i == j else _PAIR
            features = (first,) if i == j else (first, second)
            index = (i,) if i == j else (i, j)
            rows.append((
                channel, i, j, 1, 1, holds, features, index, len(features), None, None,
                _label(holds, features, None), None,
            ))
    return rows


def pixel_map(layout, names, *, channel=None):
    """See :meth:`MorphologyReport.pixel_map`; ``names``: the features in the order of fit."""
    chosen = layout["channels"]
    if channel is not None:
        chosen = [chosen[channel_position(layout, channel)]]
    rows = []
    for name in chosen:
        if name in layout["pairs"]:
            rows.extend(_pairs(name, names))
        else:
            rows.extend(
                _record(place, names) for place in layout["places"] if place["channel"] == name
            )
    table = pd.DataFrame(rows, columns=list(COLUMNS))
    for column in ("row", "column", "height", "width", "n_features"):
        table[column] = table[column].astype(np.int64)
    for column in ("entity_id", "n_samples", "visible"):
        table[column] = table[column].astype("Int64")
    return table


# ------------------------------------------------------------------ the figure


def _escape(text):
    return str(text).replace("$", r"\$")  # a "$" in a name would start a formula


def plot_pixels(report, layout, *, channel=None, new_figure, max_size=None):
    """See :meth:`MorphologyReport.plot_pixels`.

    ``max_size``: smaller ``(width, height)`` in inches, for the figure of the saved report.
    """
    max_width, max_height = max_size or (_MAX_WIDTH, _MAX_HEIGHT)
    index = channel_position(layout, channel)
    name = layout["channels"][index]
    names = [_escape(short(label)) for label in report.features["feature"]]
    contract = report.contract
    blur = contract["blur"]
    heading = "What each pixel holds"
    if blur is not None and blur["active"]:
        heading = _BLUR_TITLE
    title = f"{heading} - {_plot.method_title(contract)}"
    if len(layout["channels"]) > 1:
        title += f" - channel {name}"
    if max_size:
        title = textwrap.fill(title, _WRAP)

    places = [place for place in layout["places"] if place["channel"] == name]
    if layout["reason"] is not None or (not places and name not in layout["pairs"]):
        if layout["reason"] is not None:
            why = _reasons.sentence(layout["reason"])
        else:
            why = "nothing is drawn in this channel"
        figure = new_figure(figsize=(min(8, max_width), 3.6), constrained_layout=True)
        panel = figure.add_subplot()
        _plot.not_evaluable(panel, why)
        figure.suptitle(title, fontsize=13)
        return panel
    if name in layout["pairs"]:
        title += ": row feature - column feature"
        if max_size:
            title = textwrap.fill(" ".join(title.split()), _WRAP)
        return _pair_figure(new_figure, names, title, max_width, max_height)
    return _place_figure(
        new_figure, report, layout, places, names, title, max_width, max_height
    )


def _pair_cells(panel, d):
    """The colored cells of a figure of pairs, and the handles of its legend."""
    from matplotlib.colors import ListedColormap
    from matplotlib.patches import Patch

    codes = np.ones((d, d), dtype=np.int64)
    np.fill_diagonal(codes, 0)
    panel.imshow(
        codes, cmap=ListedColormap([_ONE, _PAIRS]), vmin=-0.5, vmax=1.5, interpolation="nearest"
    )
    return [Patch(color=_ONE, label="a feature with itself"),
            Patch(color=_PAIRS, label="pair of features")]


def _pair_ticks(panel, positions, labels):
    panel.set_xticks(positions)
    panel.set_xticklabels(labels, rotation=90, fontsize=8)
    panel.set_yticks(positions)
    panel.set_yticklabels(labels, fontsize=8)


def _ticks_fit(figure, panel):
    """Whether the labels of each axis are apart from each other and inside the figure."""
    _draw(figure)
    return (_apart(figure, panel.get_xticklabels())
            and _apart(figure, panel.get_yticklabels()))


def _pair_figure(new_figure, names, title, max_width, max_height):
    """Pairs of features: their names on the axes, or numbers and a key when they do not fit."""
    d = len(names)
    side = max(min(5.0, max_width - 3), min(max_width - 3, 0.3 * d + 2))
    figure = new_figure(figsize=(side + 3, side), constrained_layout=True)
    if d <= _MAX_NAMED_PAIRS:
        panel = figure.add_subplot()
        handles = _pair_cells(panel, d)
        _pair_ticks(panel, range(d), names)
        panel.legend(
            handles=handles, loc="upper left", bbox_to_anchor=(1.02, 1), frameon=False,
            fontsize=9,
        )
        figure.suptitle(title, fontsize=13)
        if _ticks_fit(figure, panel):
            return panel
        figure.clear()

    listed = names[:_MAX_KEY]
    columns = 2 if len(listed) > 30 else 1
    longest = max(len(name) for name in listed)
    key_width = max(2.2, columns * (0.065 * (longest + 5)) + 0.4)
    key_width = min(_MAX_KEY_WIDTH, max_width - 3, key_width)
    height = max(side, 0.15 * math.ceil((len(listed) + 1) / columns) + 1.8)
    figure.set_size_inches(side + key_width, min(max_height, height))
    grid = figure.add_gridspec(1, 2, width_ratios=[side, key_width])
    panel, key = figure.add_subplot(grid[0, 0]), figure.add_subplot(grid[0, 1])
    key.axis("off")
    handles = _pair_cells(panel, d)
    panel.set_xlabel("column feature")
    panel.set_ylabel("row feature")
    figure.suptitle(title, fontsize=13)
    legend = key.legend(
        handles=handles, loc="upper left", frameon=False, fontsize=9, bbox_to_anchor=(0, 1)
    )
    _pair_ticks(panel, range(d), [str(j) for j in range(d)])
    _write_key(figure, key, legend, names)
    if not _ticks_fit(figure, panel):  # too many for one number each
        step = 1
        while step < d:
            step += 1
            positions = list(range(0, d, step))
            _pair_ticks(panel, positions, [str(j) for j in positions])
            if _ticks_fit(figure, panel):
                break
    return panel


def _renderer(figure):
    get = getattr(figure.canvas, "get_renderer", None)
    return None if get is None else get()


def _draw(figure):
    """Apply the layout. A layout that cannot be applied shows as texts that do not fit."""
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=".*constrained_layout", category=UserWarning)
        figure.canvas.draw()


def _apart(figure, items):
    """Whether no two of these texts overlap and all of them are inside the figure."""
    renderer = _renderer(figure)
    boxes = [item.get_window_extent(renderer) for item in items if item.get_text()]
    inside = figure.bbox
    for k, box in enumerate(boxes):
        if (box.x0 < inside.x0 or box.y0 < inside.y0 or box.x1 > inside.x1
                or box.y1 > inside.y1):
            return False
        if any(box.overlaps(other) for other in boxes[k + 1:]):
            return False
    return True


def _fits(figure, panel, box, text, size, rotation, measured):
    """Whether a text fits in its rectangle. Only a rectangle taller than wide takes a
    vertical text."""
    _, _, height, width = box
    if rotation and height <= width:
        return False
    found = measured.get((text, size, rotation))
    if found is None:
        probe = panel.text(0, 0, text, fontsize=size, linespacing=1.05, rotation=rotation)
        extent = probe.get_window_extent(_renderer(figure))
        probe.remove()
        found = measured[(text, size, rotation)] = (extent.width, extent.height)
    origin, corner = panel.transData.transform([(0, 0), (1, 1)])
    unit_width, unit_height = np.abs(corner - origin)
    room = unit_width * width
    spare = 0.0
    if not rotation and text.replace(", ", "").replace("\n", "").isdigit():
        spare = _NUMBER_GAP * size * figure.dpi / 72
    return (found[0] <= min(0.92 * room, room - spare)
            and found[1] <= 0.92 * unit_height * height)


def _all_fit(figure, panel, boxes, texts, rotation, measured):
    """The largest font size at which every text fits in its rectangle, or None."""
    for size in np.arange(_MAX_FONT, _MIN_FONT - 0.1, -0.5):
        if all(_fits(figure, panel, box, text, float(size), rotation, measured)
               for box, text in zip(boxes, texts)):
            return float(size)
    return None


def _choose(figure, panel, places, boxes, options, measured):
    """``(text, size, rotation, whole)`` for each place, or None where nothing fits.

    ``options``: ``(texts, rotation)`` in order of preference. The first one in which all fit
    is used. Else, at the smallest size, each place takes the first that fits in it; a pixel
    with several features can then say only how many it holds (``whole`` False).
    """
    for texts, rotation in options:
        size = _all_fit(figure, panel, boxes, texts, rotation, measured)
        if size is not None:
            return [(text, size, rotation, True) for text in texts]
    chosen = []
    for k, (place, box) in enumerate(zip(places, boxes)):
        tries = [(texts[k], rotation, True) for texts, rotation in options]
        held = len(place["feature_index"])
        if held > 1:
            tries += [(f"{held} features", 0, False), (f"{held} features", 90, False)]
        chosen.append(next((
            (text, _MIN_FONT, rotation, whole) for text, rotation, whole in tries
            if _fits(figure, panel, box, text, _MIN_FONT, rotation, measured)
        ), None))
    return chosen


def _left_out_note(places, chosen):
    """What to say when not every place could be written, or None."""
    missing = [
        place for place, found in zip(places, chosen) if found is None or not found[3]
    ]
    if not missing:
        return None
    several = any(len(place["feature_index"]) > 1 for place in missing)
    return _SOME_TOO_MANY if several else _NOT_NUMBERED


def _place_figure(new_figure, report, layout, places, names, title, max_width, max_height):
    capped = max_width < _MAX_WIDTH
    from matplotlib import colormaps
    from matplotlib.colors import Normalize
    from matplotlib.patches import Patch, Rectangle

    boxes = [(p["row"], p["column"], p["height"], p["width"]) for p in places]
    shape = report.contract["canvas"] or layout["shape"] or (
        max(row + height for row, _, height, _ in boxes),
        max(column + width for _, column, _, width in boxes),
    )
    shape = (int(shape[0]), int(shape[1]))
    top = max(0, min(row for row, _, _, _ in boxes) - 1)
    bottom = min(shape[0] - 1, max(row + height for row, _, height, _ in boxes))
    left = max(0, min(column for _, column, _, _ in boxes) - 1)
    right = min(shape[1] - 1, max(column + width for _, column, _, width in boxes))
    high, wide = bottom - top + 1, right - left + 1
    longest = max(high, wide)
    side = min(max(0.34, min(1.05, 10.5 / longest)), 14.0 / longest)

    holds = places[0]["holds"]
    of_features = holds == "feature"
    too_many = len(places) > _MAX_PLACES
    counted = [p["n_samples"] for p in places if p["n_samples"] is not None]
    norm = colors = None
    if counted and len(counted) == len(places):
        colors, norm = colormaps["Blues"], Normalize(0, max(1, max(counted)))

    # The column at the side fits the key of numbers, the color bar or the legend.
    key_width, numbered_height = 1.9, 0.0
    if of_features:
        listed = names[:_MAX_KEY]
        columns = 2 if len(listed) > 30 else 1
        key_width = max(2.2 if capped else 3.4, columns * (0.065 * (max(len(n) for n in listed) + 5)) + 0.4)
        key_width = min(_MAX_KEY_WIDTH, max_width - 3, key_width)
        numbered_height = 0.15 * math.ceil((len(listed) + 1) / columns) + 1.8
    elif colors is not None:
        key_width = 1.4
    side = min(side, (max_width - key_width - 1.2) / wide, (max_height - 1.6) / high)
    panel_width = min(max(5.5, wide * side + 1.2), max_width - key_width)
    figure = new_figure(
        figsize=(panel_width + key_width, min(max_height, max(3.6, high * side + 1.6))),
        constrained_layout=True,
    )
    grid = figure.add_gridspec(1, 2, width_ratios=[panel_width, key_width])
    panel, key = figure.add_subplot(grid[0, 0]), figure.add_subplot(grid[0, 1])
    key.axis("off")

    panel.add_patch(Rectangle((left - 0.5, top - 0.5), wide, high, facecolor=_EMPTY,
                              edgecolor="none"))
    if longest <= 60:  # white lines between the empty pixels
        for row in range(top, bottom + 2):
            panel.plot([left - 0.5, right + 0.5], [row - 0.5] * 2, color="white", linewidth=1.0,
                       zorder=1.5)
        for column in range(left, right + 2):
            panel.plot([column - 0.5] * 2, [top - 0.5, bottom + 0.5], color="white",
                       linewidth=1.0, zorder=1.5)
    for place, (row, column, height, width) in zip(places, boxes):
        if colors is not None:
            face = colors(norm(place["n_samples"]))
        else:
            face = _SHARED if len(place["feature_index"]) > 1 else _ONE
        panel.add_patch(Rectangle(
            (column - 0.5, row - 0.5), width, height, facecolor=face, edgecolor="white",
            linewidth=1.2 if longest <= 60 else 0.3, zorder=2,
        ))
    panel.set_xlim(left - 0.5, right + 0.5)
    panel.set_ylim(bottom + 0.5, top - 0.5)
    panel.set_aspect("equal")
    panel.set_xticks(_plot.integer_ticks(left, right))
    panel.set_yticks(_plot.integer_ticks(top, bottom))
    panel.set_xlabel("column")
    panel.set_ylabel("row")
    panel.tick_params(length=0)
    for spine in panel.spines.values():
        spine.set_visible(False)
    figure.suptitle(title, fontsize=13)
    notes = []
    if high < shape[0] or wide < shape[1]:
        notes.append(
            f"rows {top}-{bottom}, columns {left}-{right} of a {shape[0]}x{shape[1]} synthetic image"
        )
    if counted:
        notes.append(f"TRAIN samples assigned to the cluster of each pixel "
                     f"({report.rows['n_available']} rows)")
    blur = report.contract["blur"]
    if blur is not None and blur["active"]:
        notes.append(_BLUR_NOTE)
    if too_many:
        notes.append(_TOO_MANY)

    def set_notes(extra=None):
        found = notes if extra is None else [*notes, extra]
        if capped:
            found = [textwrap.fill(note, _WRAP) for note in found]
        panel.set_title("\n".join(found), fontsize=9, color="#444444")

    set_notes()
    if colors is not None:
        from matplotlib.cm import ScalarMappable

        figure.colorbar(
            ScalarMappable(norm=norm, cmap=colors), ax=key, label="n samples", fraction=0.4,
        )
    handles = []
    if of_features:
        blur = report.contract["blur"]
        one, several, none = (
            _LEGEND_BLUR if blur is not None and blur["active"] else _LEGEND
        )
        shared = [len(p["feature_index"]) > 1 for p in places]
        if not all(shared):
            handles.append(Patch(color=_ONE, label=one))
        if any(shared):
            handles.append(Patch(color=_SHARED, label=several))
        kind = none
    else:
        kind = "no " + holds
        if colors is None:
            handles.append(Patch(color=_ONE, label="one " + holds))
    covered = sum(height * width for _, _, height, width in boxes)
    if covered < high * wide:
        handles.append(Patch(color=_EMPTY, label=kind))
    legend = None
    if handles:
        legend = key.legend(handles=handles, loc="upper left", frameon=False, fontsize=9,
                            bbox_to_anchor=(0, 1))
    # Everything that takes room is in place; the texts are measured after each change of it.
    width, height = figure.get_size_inches()

    def without_key():  # no key of numbers: only the legend
        if of_features and key_width > 1.9:
            grid.set_width_ratios([panel_width, 1.9])
            figure.set_size_inches(panel_width + 1.9, height)

    if too_many:
        without_key()
        return panel

    measured = {}
    if of_features:
        without_key()
        _draw(figure)
        named = ["\n".join(names[j] for j in p["feature_index"]) for p in places]
        size = _all_fit(figure, panel, boxes, named, 0, measured)
        if size is not None:
            _write_cells(panel, boxes, [(text, size, 0, True) for text in named], places)
            return panel
        grid.set_width_ratios([panel_width, key_width])
        figure.set_size_inches(
            panel_width + key_width, min(max_height, max(height, numbered_height))
        )
        _write_key(figure, key, legend, names)
        numbered = ["\n".join(
            ", ".join(str(j) for j in p["feature_index"][k:k + 2])
            for k in range(0, len(p["feature_index"]), 2)
        ) for p in places]
        options = [(numbered, 0), (numbered, 90)]
    else:
        word = "factor" if places[0]["holds"] == "latent factor" else "cluster"
        options = [([
            f"{word} {p['entity_id']}" if p["n_samples"] is None
            else f"{word} {p['entity_id']}\n{p['n_samples']} "
                 f"sample{'' if p['n_samples'] == 1 else 's'}"
            for p in places
        ], 0)]

    note = None
    for _ in range(3):  # a note takes room, so the texts are chosen again with it
        _draw(figure)
        chosen = _choose(figure, panel, places, boxes, options, measured)
        wanted = _left_out_note(places, chosen)
        if wanted == note:
            break
        note = wanted
        set_notes(note)
    _write_cells(panel, boxes, chosen, places, colors, norm)
    return panel


def _write_cells(panel, boxes, chosen, places, colors=None, norm=None):
    for place, (row, column, height, width), found in zip(places, boxes, chosen):
        if found is None:
            continue
        text, size, rotation, _ = found
        dark = colors is not None and norm(place["n_samples"]) > 0.6
        panel.text(
            column + (width - 1) / 2, row + (height - 1) / 2, text, ha="center", va="center",
            fontsize=size, linespacing=1.05, rotation=rotation,
            color="white" if dark else "#111111", zorder=3,
        )


def _write_key(figure, key, legend, names):
    """The numbers and their names, just below the legend.

    Names are cut shorter, or fewer are listed, until the columns fit in the figure.
    """
    def below_legend():
        if legend is None:
            return 0.98
        _draw(figure)
        box = legend.get_window_extent(_renderer(figure))
        return key.transAxes.inverted().transform((box.x0, box.y0))[1] - 0.02

    listed, letters = min(len(names), _MAX_KEY), _MAX_NAME
    while True:
        lines = [
            f"{j}  {name if len(name) <= letters else name[:letters - 3] + '...'}"
            for j, name in enumerate(names[:listed])
        ]
        if len(names) > listed:
            lines.append(f"... {len(names) - listed} more")
        half = math.ceil(len(lines) / 2) if len(lines) > 30 else len(lines)
        top = below_legend()
        written = [
            key.text(0.02 + 0.5 * k, top, "\n".join(lines[start:start + half]), va="top",
                     fontsize=8, linespacing=1.25, transform=key.transAxes)
            for k, start in enumerate(range(0, len(lines), half))
        ]
        top = below_legend()  # the layout can move with the texts
        for item in written:
            item.set_y(top)
        _draw(figure)
        if _apart(figure, written):
            return
        low = any(
            item.get_window_extent(_renderer(figure)).y0 < figure.bbox.y0 for item in written
        )
        if low and listed > 10:
            fewer, shorter = listed - 4, letters
        elif letters > 8:
            fewer, shorter = listed, letters - 4
        elif listed > 10:
            fewer, shorter = listed - 4, letters
        else:
            return  # a figure too small for any key
        for item in written:
            item.remove()
        listed, letters = fewer, shorter
