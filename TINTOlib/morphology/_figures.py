"""Figures of the average, the similarity, the semivariogram, the clusters and the examples.

Every function takes ``new_figure``, which says where the figure comes from: pyplot in the
public ``plot_*`` methods, a figure without a window in ``save``.
"""

from __future__ import annotations

import numpy as np

from . import _plot, _reasons
from ._practices import decimals

_INK, _MUTED, _GRID = "#1b1b1a", "#5f5e5a", "#e3e2dc"
_BLUE, _ORANGE, _EMPTY = "#0072B2", "#D55E00", "#F1F1EE"
_MAX_CLUSTER_LABELS = 60


def pyplot_figure(**kwargs):
    import matplotlib.pyplot as plt

    return plt.figure(**kwargs)


def agg_figure(**kwargs):
    """A figure that pyplot does not know: no window, nothing shown in a notebook."""
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    figure = Figure(**kwargs)
    FigureCanvasAgg(figure)
    return figure


def _recessive(panel):
    for side in ("top", "right"):
        panel.spines[side].set_visible(False)
    panel.grid(color=_GRID, linewidth=0.8)
    panel.set_axisbelow(True)


def _cannot(what, reason):
    raise ValueError(f"{what} cannot be drawn: {_reasons.sentence(reason)}.")


# ------------------------------------------------------------------ average


def average_reason(report):
    return report.average["reason"]


def average(report, new_figure, *, channel=None):
    """Mean and standard deviation of each pixel: list of two Axes.

    It shows the pixels of J or of V; a value of them that could not be computed has its own
    color.
    """
    from matplotlib import colormaps
    from matplotlib.colors import ListedColormap
    from matplotlib.patches import Patch

    names = _plot._channel_names(report)
    index = _plot.channel_index(channel, names)
    reason = average_reason(report)
    if reason is not None:
        _cannot("The average synthetic image", reason)
    mean = _plot._plane(report.average["mean"], index)
    deviation = _plot._plane(report.average["std"], index)
    joined = report.supports["masks"]["J"]
    holds = np.ones(mean.shape, dtype=bool) if joined is None else _plot._plane(joined, index)
    variable = report.supports["masks"]["V"]
    if joined is not None and variable is not None:
        holds = holds | _plot._plane(variable, index)

    figure = new_figure(figsize=(9, 3.9), layout="constrained")
    panels = list(figure.subplots(1, 2))
    colors = colormaps["Blues"].with_extremes(bad=_EMPTY)
    titles = ("Average synthetic image of TRAIN", "Standard deviation between rows")
    for panel, data, title in zip(panels, (mean, deviation), titles):
        finite = data[np.isfinite(data)]
        panel.set_title(title, fontsize=11)
        if not finite.size:
            panel.set_axis_off()
            panel.text(
                0.5, 0.5, "no value could be computed", ha="center", va="center",
                transform=panel.transAxes, color=_MUTED, fontsize=10,
            )
            continue
        low = min(0.0, float(finite.min()))
        high = float(finite.max())
        computed = np.isfinite(data)
        shown = panel.imshow(
            np.ma.array(data, mask=~(holds & computed)), cmap=colors, vmin=low,
            vmax=high if high > low else low + 1.0, interpolation="nearest",
        )
        missing = holds & ~computed
        if missing.any():
            panel.imshow(
                np.ma.array(np.ones(data.shape), mask=~missing),
                cmap=ListedColormap([_ORANGE]), interpolation="nearest",
            )
            panel.legend(
                handles=[Patch(color=_ORANGE, label="not computed")], frameon=False,
                fontsize=8, loc="upper center", bbox_to_anchor=(0.5, 0),
                bbox_transform=_plot.under_the_numbers(panel),
            )
            # As in the overview: the layout does not always settle, and the legend would end
            # at the edge of the figure.
            figure.get_layout_engine().set(h_pad=0.12)
        panel.set_xticks(_plot.integer_ticks(0, data.shape[1] - 1))
        panel.set_yticks(_plot.integer_ticks(0, data.shape[0] - 1))
        panel.tick_params(length=0)
        for spine in panel.spines.values():
            spine.set_visible(False)
        figure.colorbar(shown, ax=panel, label="native value").outline.set_visible(False)
    if len(names) > 1:
        figure.suptitle(f"channel {names[index]}", fontsize=11)
    return panels


# ------------------------------------------------------------------ similarity


def similarity_reason(report):
    found = report.similarity
    if found["reason"] is not None:
        return found["reason"]
    return None if len(found["table"]) else "too_few_pixels"


def similarity(report, new_figure):
    reason = similarity_reason(report)
    if reason is not None:
        _cannot("The similarity figure", reason)
    found = report.similarity
    figure = new_figure(figsize=(6.4, 4.1), layout="constrained")
    panel = figure.subplots()
    pairs = found["pairs"]
    if pairs is not None:
        panel.scatter(
            pairs["image_distance"], pairs["data_distance"], s=30, color=_BLUE, alpha=0.45,
            linewidth=0, label="pair of features",
        )
    table = found["table"]
    enough = table[table["pairs"] >= 3]
    table = enough if len(enough) else table
    panel.fill_between(
        table["image_distance"], table["q25"], table["q75"], color=_ORANGE, alpha=0.15,
        linewidth=0, label="middle half",
    )
    panel.plot(
        table["image_distance"], table["median"], color=_ORANGE, linewidth=2, marker="o",
        markersize=6, label="median",
    )
    panel.set_xlabel("distance in the synthetic image (pixels)")
    panel.set_ylabel("difference in the data")
    title = "Do similar features sit together?"
    if np.isfinite(found["spearman"]):
        title += f" (Spearman = {decimals(found['spearman'])})"
    panel.set_title(title, fontsize=11)
    panel.legend(frameon=False, fontsize=8)
    _recessive(panel)
    return panel


# ------------------------------------------------------------------ semivariogram


def _lags(report, index):
    table = report.variogram["table"]
    names = _plot._channel_names(report)
    if len(names) > 1:
        table = table[table["channel"] == names[index]]
    return table[(table["pairs"] > 0) & np.isfinite(table["gamma_normalized"])]


def semivariogram_reason(report, index=0):
    found = report.variogram
    if found["reason"] is not None:
        return found["reason"]
    if len(_lags(report, index)):
        return None
    table = found["table"]
    return "all_images_constant" if (table["pairs"] > 0).any() else "too_few_pixels"


def semivariogram(report, new_figure, *, channel=None):
    names = _plot._channel_names(report)
    index = _plot.channel_index(channel, names)
    reason = semivariogram_reason(report, index)
    if reason is not None:
        _cannot("The semivariogram", reason)
    table = _lags(report, index)
    lags = table["lag"].tolist()
    values = table["gamma_normalized"].tolist()

    figure = new_figure(figsize=(6.4, 4.1), layout="constrained")
    panel = figure.subplots()
    panel.axhline(1, color=_MUTED, linestyle="--", linewidth=1.5)
    # over the end of the dashed line whose point is farther from it
    left = abs(values[0] - 1) > abs(values[-1] - 1)
    panel.text(
        lags[0] - 0.4 if left else lags[-1] + 0.4, 1.01, "placed at random",
        ha="left" if left else "right", va="bottom", color=_MUTED, fontsize=9,
    )
    panel.plot(lags, values, color=_BLUE, linewidth=2, marker="o", markersize=7)
    for x, y, n in zip(lags, values, table["pairs"].tolist()):
        panel.annotate(
            f"{n} pair{'' if n == 1 else 's'}", (x, y), xytext=(0, -15), textcoords="offset points", ha="center",
            fontsize=8, color=_MUTED,
        )
    panel.set_xlim(lags[0] - 0.4, lags[-1] + 0.4)
    panel.set_ylim(min(0.0, *values), max(1.0, *values) * 1.12)
    panel.set_xticks(lags)
    panel.set_xlabel("distance between pixels (rows + columns)")
    panel.set_ylabel("difference (1 = random)")
    title = "Are nearby pixels alike?"
    if len(names) > 1:
        title += f" (channel {names[index]})"
    panel.set_title(title, fontsize=11)
    _recessive(panel)
    return panel


# ------------------------------------------------------------------ clusters


def clusters_reason(report):
    layout = report._layout
    if report._method != "Clusters" or report.contract["variant"] == "kde":
        return "no_clusters"
    if layout["reason"] is not None:
        return layout["reason"]
    if any(place["n_samples"] is not None for place in layout["places"]):
        return None
    if layout["samples_reason"] is not None:
        return layout["samples_reason"]
    if "n_samples" in report.contract["unavailable"]:
        return "incomplete_model"
    return "factor_has_no_samples"


def clusters(report, new_figure, *, channel=None):
    """Samples of each cluster, from the largest to the smallest."""
    layout = report._layout
    index = _plot.channel_index(channel, layout["channels"])
    reason = clusters_reason(report)
    if reason is not None:
        _cannot("The samples of the clusters", reason)
    name = layout["channels"][index]
    places = [
        p for p in layout["places"] if p["channel"] == name and p["n_samples"] is not None
    ]
    if not places:  # a channel of latent factors
        _cannot("The samples of the clusters", "factor_has_no_samples")
    places.sort(key=lambda p: (-p["n_samples"], p["entity_id"]))
    sizes = [p["n_samples"] for p in places]
    k = len(sizes)

    figure = new_figure(figsize=(max(6.4, min(11.0, 0.22 * k + 2)), 4.1), layout="constrained")
    panel = figure.subplots()
    panel.bar(range(k), sizes, color=_BLUE, width=0.8)
    equal = sum(sizes) / k
    panel.axhline(equal, color=_MUTED, linestyle="--", linewidth=1.5)
    panel.text(k - 0.5, equal, "equal sizes", ha="right", va="bottom", color=_MUTED, fontsize=9)
    if k <= _MAX_CLUSTER_LABELS:
        panel.set_xticks(range(k))
        panel.set_xticklabels(
            [f"cluster {p['entity_id']}" for p in places], rotation=90, fontsize=8
        )
    else:
        panel.set_xticks([])
        panel.set_xlabel("clusters, from the largest to the smallest")
    panel.set_ylabel("TRAIN samples")
    title = "Samples of each cluster"
    if len(layout["channels"]) > 1:
        title += f" (channel {name})"
    panel.set_title(title, fontsize=11)
    _recessive(panel)
    panel.grid(axis="x", visible=False)
    return panel


# ------------------------------------------------------------------ examples


def examples(shown, new_figure):
    """``shown``: synthetic images ``(n, height, width)`` of one channel, on one gray scale."""
    n = len(shown)
    figure = new_figure(figsize=(min(2.1 * n + 1.2, 13.0), 2.7), layout="constrained")
    panels = list(np.atleast_1d(figure.subplots(1, n)))
    low, high = float(shown.min()), float(shown.max())
    for position, (panel, image) in enumerate(zip(panels, shown)):
        drawn = panel.imshow(image, cmap="gray", vmin=low, vmax=high, interpolation="nearest")
        panel.set_title(f"synthetic image {position}", fontsize=9)
        panel.set_xticks([])
        panel.set_yticks([])
    figure.colorbar(drawn, ax=panels, label="native value", shrink=0.8)
    return panels
