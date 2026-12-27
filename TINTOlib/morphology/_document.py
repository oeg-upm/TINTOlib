"""The report as a list of blocks (see ``_blocks``), and ``MorphologyReport.save``.

The HTML, Markdown and PDF files and ``to_text()`` are all written from this one list. The
notes are those of ``good_practices``: their texts are not written again here. With
``detail="basic"`` the list holds only the essentials, made from the same blocks.
"""

from __future__ import annotations

import io
import math
from pathlib import Path

import numpy as np

from TINTOlib.utils.image_size import AUTO, SQUARED, resolve_shape

from . import _figures, _plot, _reasons
from . import _document_text as fixed
from . import _practices_text as text
from ._contract import MAPPING_METHODS
from ._measures import canvas_sizes, items_of
from ._practices import (
    _clusters, at_random, count, counted_places, decimals, joined, listed, notes, only_knn, percent,
)

_FORMATS = (".html", ".htm", ".md", ".pdf")
_DETAILS = ("full", "basic")
_DPI = 150
_PIXELS_SIZE = (7.2, 6.2)  # inches: printed on A4 at almost its size
_SAVE_HINT = (
    'The figures are not part of this text: report.save("report.html"{detail}) writes this '
    "report with its figures."
)
_REGION = ("BarGraph", "SuperTML", "BIE", "DistanceMatrix", "Combination", "FeatureWrap")
_CHANNEL_NOTE = " The figure shows channel {name}; the others with the `plot_*` methods."


# ------------------------------------------------------------------ what was not checked


def not_checked(report):
    """``[{"what", "why", "how"}]``: what was left out. ``how`` is code, or None."""
    left = []

    def add(what, code, seconds=None):
        left.append({
            "what": what, "why": _reasons.sentence(code, seconds),
            "how": _reasons.solution(code),
        })

    probe, rows, batch = report.probe, report.rows, report.batch
    probed, drawn = probe["status"] == "complete", rows["status"] == "complete"
    if not probed:
        add("the probe of the features", probe["reason"], probe["estimated_seconds"])
    coupling = report.numeric["coupling"]
    # Without a PNG there is nothing to probe; without the probe, it is already said.
    if coupling["status"] != "complete" and coupling["reason"] not in (
        "probe_skipped", "format_npy_writes_no_png",
    ):
        add("the probe of the exported PNG files", coupling["reason"],
            coupling["estimated_seconds"])
    if not drawn:
        add("the TRAIN rows", rows["reason"], rows["estimated_seconds"])
    elif rows["n_drawn"] == rows["n_invalid"]:
        add("the TRAIN rows", "no_valid_rows")
    if batch["status"] != "complete":
        add("the batch check", batch["reason"], batch["estimated_seconds"])
    if drawn:  # without rows, Moran and Geary are not said again
        spatial = report.spatial
        of_s = (spatial["domain"] == "S") & (
            spatial["reason"] == "estimated_time_above_max_seconds"
        )
        if of_s.any():
            add("Moran's I and Geary's C on the pixels that vary",
                "estimated_time_above_max_seconds", rows["estimated_seconds"])
        if probed and not _has_statistics(report):
            reasons = spatial[spatial["domain"] == "J"]["reason"].dropna()
            add("Moran's I and Geary's C",
                reasons.iloc[0] if len(reasons) else "too_few_pixels")
    layout = report._layout
    if layout["reason"] is not None:
        add("what each pixel holds", layout["reason"])
    if layout["samples_reason"] is not None:
        add("the samples of each cluster", layout["samples_reason"], layout["samples_seconds"])
    elif "n_samples" in report.contract["unavailable"]:
        add("the samples of each cluster", "incomplete_model")

    # Figures that cannot be drawn, unless the stage they need is already listed above.
    if drawn and probed:
        if _figures.average_reason(report) is not None:
            add("the figure of the average synthetic image", _figures.average_reason(report))
        if _figures.similarity_reason(report) is not None:
            add("the figure of whether similar features sit together",
                _figures.similarity_reason(report))
        if _figures.semivariogram_reason(report) is not None:
            add("the semivariogram", _figures.semivariogram_reason(report))
    return left


def _has_statistics(report):
    spatial = report.spatial
    evaluated = spatial[spatial["quality"] != "not_evaluable"]
    return bool(evaluated[["moran_mean", "geary_mean"]].notna().any().any())


# ------------------------------------------------------------------ first block


def image_pixels(contract):
    """``", synthetic images of 20x20 pixels"``, or nothing without an image size."""
    if contract["canvas"] is None:
        return ""
    height, width = contract["canvas"]  # the image size, before zoom
    before = " before zoom" if contract["zoom"] not in (None, 1) else ""
    return f", synthetic images of {height}x{width} pixels{before}"


def _subtitle(report):
    contract = report.contract
    parts = [_plot.method_title(contract), f"{contract['n_features']} features"]
    parts[1] += image_pixels(contract)
    available = report.rows["n_available"]
    if report.rows["status"] != "complete":  # there is no count of the invalid ones
        parts.append(f"{available} TRAIN rows, none of them drawn")
    else:
        drawn = report.rows["n_drawn"] - report.rows["n_invalid"]
        parts.append(f"{available} TRAIN rows" + (f", {drawn} of them drawn" if drawn < available else ""))
    return " - ".join(parts)


def several_channels(report):
    support = report.supports["masks"]["J"]
    return support is not None and support.ndim == 3 and support.shape[2] > 1


def _sample_counts(report):
    return [p for p in report._layout["places"] if p["n_samples"] is not None]


def _tiles(report, problems):
    """``[(big, small, look at it)]``. What was not evaluated has no tile."""
    ids = {note["id"] for note in problems}
    method, table = report._method, report.features
    n_features, found = len(table), []
    if report.probe["status"] == "complete":
        represented = int((table["state"] == "represented").sum())
        lost = int((table["state"] == "confirmed_lost").sum())
        found.append((
            f"{represented} of {n_features}", "features change the synthetic image",
            bool(lost) and "BP1" in ids,
        ))
        shared = report.assignment["n_features_in_collisions"]
        clusters = method == "Clusters" and report.contract["variant"] != "kde"
        if lost:
            found.append((
                f"{lost} of {n_features}", "features do not reach the synthetic image",
                "BP1" in ids,
            ))
        elif clusters:
            counts = _sample_counts(report)
            if counts and report.contract["variant"] != "factor":
                counted, apart = counted_places(report)
                sizes = [p["n_samples"] for p in counted]
                each = "between {min} and {max} samples each"
                if only_knn(report):
                    each = fixed.TILE_SAMPLES_KNN
                each = each.format(min=min(sizes), max=max(sizes))
                if apart:
                    each += fixed.TILE_APART[len(apart) > 1].format(channel=joined(apart))
                found.append((count(len(counts), "cluster"), each, "BP8" in ids))
        elif shared is not None and (shared or method not in _REGION):
            found.append((
                f"{shared} of {n_features}", "features share their pixel",
                bool(shared) and "BP1" in ids,
            ))
    changed = report.supports["masks"]["J"]
    if changed is not None:
        held = changed.any(axis=2) if changed.ndim == 3 else changed
        of_image = "of the synthetic image is changed by the features"
        if several_channels(report):
            of_image += fixed.ANY_CHANNEL
        summary = report.supports["summary"]
        if (summary[summary["domain"] == "J"]["quality"] == "lower_bound").any():
            of_image += fixed.AT_LEAST
        found.append((percent(float(held.mean())), of_image, False))
    export = report.numeric["export"]
    if export["status"] == "available":
        fixed_scale = {"fixed_limits": "fixed", "per_image_min_max": "not fixed"}
        if method in fixed.ROW_TILE_LABEL:  # what matters is the scale before the PNG
            found.append((fixed.ROW_TILE, fixed.ROW_TILE_LABEL[method], "BP2" in ids))
        elif export["scaling"] in fixed_scale:
            found.append((fixed_scale[export["scaling"]], "scale of the PNG", "BP2" in ids))
    batch = report.batch
    if batch["status"] == "complete":
        big = fixed.BATCH_ANSWERS[batch["result"]]
        if batch["contract_dependent"]:
            big = "yes"
        found.append((big, fixed.BATCH_TILE.format(k=batch["n_rows"]), "BP7" in ids))
    return found


def _short(problems):
    if not problems:
        return fixed.SHORT_NONE
    titles = "; ".join(note["title"][0].lower() + note["title"][1:] for note in problems)
    if len(problems) == 1:
        return fixed.SHORT_ONE.format(titles=titles)
    return fixed.SHORT_MANY.format(n=len(problems), titles=titles)


# ------------------------------------------------------------------ section 1: figures


def _png(figure, pad=0.1):
    out = io.BytesIO()
    figure.savefig(out, format="png", dpi=_DPI, bbox_inches="tight", pad_inches=pad)
    return out.getvalue()


def _figure_plan(report, images):
    """``[(caption key, [(file name, draw)], extra sentence)]`` of the figures that can be
    drawn. Nothing is drawn here; ``draw()`` returns a Matplotlib figure."""
    new = _figures.agg_figure
    layout, method = report._layout, report._method
    plan = []

    def pixels():
        from . import _pixels

        return _pixels.plot_pixels(
            report, layout, new_figure=new, max_size=_PIXELS_SIZE
        ).figure

    if layout["reason"] is None and (layout["places"] or layout["pairs"]):
        drawn = [("pixels", pixels)]
        key = "pixels"
        if _figures.clusters_reason(report) is None and any(
            p["channel"] == layout["channels"][0] for p in _sample_counts(report)
        ):
            drawn.append(("clusters", lambda: _figures.clusters(report, new).figure))
            key = "clusters"
        plan.append((key, drawn, ""))
    if images is not None:
        def examples():
            shown = _plot._check_images(report, images, 0)
            return _figures.examples(shown, new)[0].figure

        plan.append(("images", [("images", examples)], ""))
    if _figures.average_reason(report) is None:
        plan.append((
            "average", [("average", lambda: _figures.average(report, new)[0].figure)], ""
        ))
    if _figures.similarity_reason(report) is None:
        own = bool(report.similarity["own_distance"])
        extra = ""
        if own or method == "Fotomics":  # the other sentence is about the Fourier transform
            name = text.DISPLAY_NAMES.get(method, method)
            extra = " " + fixed.FIGURES["similarity_goal"][own].format(method=name)
        plan.append((
            "similarity",
            [("similarity", lambda: _figures.similarity(report, new).figure)], extra,
        ))
    if _figures.semivariogram_reason(report) is None:
        blur = report.contract["blur"]
        extra = ""
        if method == "TINTO" and blur is not None and blur["active"]:
            extra = " " + fixed.BLUR_SEMIVARIOGRAM
        plan.append((
            "semivariogram",
            [("semivariogram", lambda: _figures.semivariogram(report, new).figure)], extra,
        ))
    if report.supports["masks"]["J"] is not None:
        def overview():
            from ._report import _STATES

            axes = _plot.plot(report, _STATES, new_figure=new, compact=True)
            return axes["domains"].figure.figure  # the whole figure, not a subfigure

        plan.append(("overview", [("overview", overview)], ""))
    return plan


def _one_color(report):
    """What the caption of the figure "overview" adds when its map on the left, or both, have
    a single color in the channel that it draws, the first one; else nothing."""
    masks, multiplicity = report.supports["masks"], report.supports["multiplicity"]
    if masks["V"] is None or multiplicity is None:
        return ""
    codes, _ = _plot.class_map(masks, 0)
    if codes.any():  # 0: changed by a feature and varying (S)
        return ""
    names = _plot._channel_names(report)
    where = f"In channel {names[0]}," if len(names) > 1 else "Here"
    found = np.unique(_plot._plane(multiplicity, 0))
    if len(found) > 1:
        return " " + fixed.OVERVIEW_ONE_CLASS.format(where=where)
    changed_by = int(found[0])
    sentence = fixed.OVERVIEW_ONE_COLOR.format(where=where, count=count(changed_by, "feature"))
    if _clusters(report) and changed_by == report.contract["n_features"]:
        sentence += " " + fixed.OVERVIEW_ONE_COLOR_CLUSTERS
    return " " + sentence


def _basic_plan(plan):
    """Only what each pixel holds and, if given, the synthetic images of the user."""
    return [
        (key, drawn if key == "images" else drawn[:1], extra)
        for key, drawn, extra in plan if key in ("pixels", "clusters", "images")
    ]


def _figure_blocks(report, images, figures, basic):
    plan = _figure_plan(report, images)
    if basic:
        plan = _basic_plan(plan)
    if not figures:
        hint = _SAVE_HINT.format(detail=', detail="basic"' if basic else "")
        return [("no_figures", hint)] if plan else []
    names = _plot._channel_names(report)
    blocks = []
    for key, drawn, extra in plan:
        blur = report.contract["blur"]
        blurred = key == "pixels" and blur is not None and blur["active"]
        title, shows, why = fixed.FIGURES["pixels_blur" if blurred else key]
        if key == "clusters" and only_knn(report):
            why = fixed.CLUSTERS_WHY_KNN
        if not title.endswith("?"):
            title += "."
        channels = names if key not in ("pixels", "clusters") else report._layout["channels"]
        if len(channels) > 1 and key != "overview":
            extra += _CHANNEL_NOTE.format(name=channels[0])
        if key == "overview":
            extra += _one_color(report)
        rendered = [  # without margin, these two stay within their size
            (name, _png(draw(), 0 if name in ("pixels", "overview") else 0.1))
            for name, draw in drawn
        ]
        blocks.append(("figure", rendered, title, shows + extra, why))
        if key == "semivariogram":
            # the space of a caption before the next figure
            blocks.append(("text", *fixed.SEMIVARIOGRAM_PUB, 14))
    return blocks


# ------------------------------------------------------------------ section 1: tables


def _spatial(report, basic=False):
    """The block of Moran's I and Geary's C by domain, or None if nothing was computed."""
    if not _has_statistics(report):
        return None
    spatial, summary = report.spatial, report.supports["summary"]
    channels = list(summary[summary["domain"] == "G"]["channel"])
    several = len(channels) > 1
    masks = report.supports["masks"]
    same = (
        not several and masks["J"] is not None and masks["S"] is not None
        and np.array_equal(masks["J"], masks["S"])
    )
    rows, missing = [], []  # missing: the reason of each row with a dash
    left_out = {}  # number of images without a value -> the domains where it happens

    def number(value):
        return "-" if value is None or not math.isfinite(value) else decimals(value)

    for channel in channels:
        for domain in ("G", "J", "S"):
            if same and domain == "S":
                continue
            found = spatial[spatial["domain"] == domain]
            of_domain = summary[summary["domain"] == domain]
            if several:
                found = found[found["channel"] == channel]
                of_domain = of_domain[of_domain["channel"] == channel]
            if found.empty:
                continue
            entry = found.iloc[0]
            usable = entry["quality"] != "not_evaluable"
            moran = number(float(entry["moran_mean"])) if usable else "-"
            geary = number(float(entry["geary_mean"])) if usable else "-"
            if "-" in (moran, geary):
                missing.append(entry["reason"])
            pixels = "-" if entry["nodes"] is None or _is_missing(entry["nodes"]) else str(
                int(entry["nodes"])
            )
            share = "-"
            if len(of_domain) and not _is_missing(of_domain["share"].iloc[0]):
                share = percent(float(of_domain["share"].iloc[0]))
            edges = "-" if _is_missing(entry["edges"]) else str(int(entry["edges"]))
            label = "J = S" if same and domain == "J" else domain
            what = fixed.SPATIAL_DOMAINS[label]
            if domain == "J" and len(of_domain):
                clause = fixed.SPATIAL_DOMAINS["J"]
                bound = fixed.SPATIAL_J_QUALITY.get(of_domain["quality"].iloc[0], "")
                what = what.replace(clause, clause + bound, 1)
            random = "-" if moran == "-" else at_random(entry["nodes"])
            if moran != "-" and not _is_missing(entry["undefined_images"]):
                without = int(entry["undefined_images"])
                if without:
                    of_channel = f" of channel {channel}" if several else ""
                    names = ("J", "S") if label == "J = S" else (label,)
                    left_out.setdefault(without, []).extend(name + of_channel for name in names)
            row = [label, what, pixels, share, edges, moran, random, geary]
            rows.append(([str(channel)] if several else []) + row)
    head = (["Channel"] if several else []) + list(fixed.SPATIAL_HEAD)
    after = [_averaged(report, left_out)]
    after += [fixed.BASIC_SPATIAL] if basic else [
        f"{fixed.SPATIAL_INTRO} {fixed.SPATIAL_READ}",
        f"{fixed.SPATIAL_WHY} {fixed.SPATIAL_LIMITS}",
    ]
    no_value = ("no_edges", "all_images_constant")  # the reasons that the dash sentence names
    if any(reason in no_value for reason in missing):
        after.append(fixed.SPATIAL_NO_EDGES)
    if any(reason not in no_value for reason in missing):
        after.append(fixed.SPATIAL_NOT_COMPUTED)
    blur = report.contract["blur"]
    if blur is not None and blur["active"]:
        after.append(fixed.SPATIAL_BLUR)
    return ("grid", fixed.SPATIAL_TITLE, head, rows, after)


def _averaged(report, left_out):
    """How many rows are behind the averages of the spatial table."""
    used = report.rows["n_drawn"] - report.rows["n_invalid"]
    available = report.rows["n_available"]
    sentence = fixed.SPATIAL_ROWS if used == available else fixed.SPATIAL_SAMPLE
    found = [sentence.format(n=used, N=available)]
    for without, domains in sorted(left_out.items()):
        found.append(fixed.SPATIAL_LEFT_OUT[without > 1].format(k=without, domains=joined(domains)))
    return " ".join(found)


def _is_missing(value):
    import pandas as pd

    return bool(pd.isna(value))


def _sizes(report, basic=False):
    """The block about the image sizes: a grid, a paragraph, or None."""
    method = report._method
    sizes = canvas_sizes(report)
    if sizes.empty:
        if method in fixed.SIZES_FIXED_REASONS:
            return ("text", fixed.SIZES_FIXED.format(
                method=text.DISPLAY_NAMES.get(method, method),
                reason=fixed.SIZES_FIXED_REASONS[method],
            ), ())
        if method in fixed.SIZES_OTHER:
            return ("text", fixed.SIZES_OTHER[method], ())
        return None
    if len(sizes) == 1:
        number, items = items_of(report)
        current = tuple(sizes["image_size"].iloc[0])
        if current == resolve_shape(SQUARED, number) == resolve_shape(AUTO, number):
            return ("text", fixed.SIZES_ONLY.format(
                height=current[0], width=current[1], n=number, items=items
            ), ())
    rows, small = [], False
    for entry in sizes.itertuples(index=False):
        spare = str(int(entry.spare_pixels))
        if entry.spare_pixels < 0:
            spare = fixed.SIZES_TOO_SMALL
            small = small or entry.canvas == "current"
        rows.append([
            fixed.SIZES_NAMES[entry.canvas], f"{entry.image_size[0]}x{entry.image_size[1]}",
            str(int(entry.pixels)), spare,
        ])
    after = []
    if small or len(sizes) > 1:
        number, items = items_of(report)
        read = fixed.BASIC_SIZES if basic else fixed.SIZES_READ
        sentence = fixed.SIZES_READ_SMALL if small else read
        after.append(sentence.format(n=number, items=items, id="BP5"))
    head = list(fixed.SIZES_HEAD)
    blur = report.contract["blur"]
    if blur is not None and blur["active"]:
        head[-1] = fixed.SIZES_SPARE_BLUR
    return ("grid", fixed.SIZES_TITLE, head, rows, after)


# ------------------------------------------------------------------ section 1: paragraphs


def _features(report):
    probed = report.probe["status"] == "complete"
    found = [] if probed else ["The features were not probed."]
    return " ".join(found + feature_sentences(report))


def feature_sentences(report, *, lost=True):
    """One sentence for each state of features that do not (or may not) reach the image.

    ``lost=False``: without the one of the features that never reach it.
    """
    table = report.features

    def of(state):
        return table[table["state"] == state]["feature"].tolist()

    probed = report.probe["status"] == "complete"
    found = []
    missing = of("confirmed_lost") if lost else []
    if missing:
        found.append(
            f"{len(missing)} never {'reaches' if len(missing) == 1 else 'reach'} the synthetic "
            f"image: {listed(missing)}."
        )
    constant = of("constant_in_train")
    if constant:
        found.append(
            f"{len(constant)} {'is' if len(constant) == 1 else 'are'} constant in the rows: "
            f"{listed(constant)}."
        )
    if probed:
        hidden, unknown = of("no_observed_influence"), of("not_evaluable")
        if hidden:
            found.append(f"{len(hidden)} had no observed influence: {listed(hidden)}.")
        if unknown:
            found.append(f"{len(unknown)} could not be evaluated: {listed(unknown)}.")
    return found


def _most_loaded(report):
    places = report._layout["places"]
    if not places:
        return ""
    most = max(places, key=lambda place: len(place["feature_index"]))
    held = most["feature_index"]
    if len(held) < 2:
        return ""
    names = report.features["feature"].tolist()
    return (
        f"The most loaded pixel is row {most['row']}, column {most['column']}, with "
        f"{len(held)} features: {listed([names[j] for j in held])}."
    )


def _fewest_samples(report):
    if not _sample_counts(report):
        return ""
    places, apart = counted_places(report)
    sizes = [p["n_samples"] for p in places]
    mixed = len(report._layout["channels"]) > 1
    fewest = sorted(places, key=lambda p: (p["n_samples"], p["channel"], p["entity_id"]))[:5]
    named = ", ".join(
        f"cluster {p['entity_id']}" + (f" of channel {p['channel']}" if mixed else "")
        + f" ({p['n_samples']})"
        for p in fewest
    )
    if only_knn(report):
        start = fixed.FEWEST_KNN
    elif apart:
        start = fixed.FEWEST_APART[len(apart) > 1]
    else:
        start = fixed.FEWEST
    start = start.format(N=report.rows["n_available"], channel=joined(apart) if apart else "")
    return f"{start} {named}. The median cluster has {float(np.median(sizes)):g}."


def _png_direction(report):
    export = report.numeric["export"]
    native, shown = report.numeric["native"]["polarity"], export["polarity"]
    if report._method not in MAPPING_METHODS or native is None or shown is None:
        return ""
    lighter = (native == "direct") == (shown == "higher_is_lighter")
    return f" In the PNG, a larger value of the feature is {'lighter' if lighter else 'darker'}."


def _export(report):
    export = report.numeric["export"]
    if export["status"] == "not_applicable":
        return "The encoder writes no PNG files (format='npy')."
    if export["status"] != "available":
        return (
            "What the PNG does with the values is not known: "
            f"{_reasons.sentence(export['reason'])}."
        )
    if export["scaling"] == "per_image_min_max":
        found = "Each PNG file is scaled to its own minimum and maximum."
    else:
        low, high = export["limits"]
        found = f"Every PNG file uses the same fixed scale, from {low:g} to {high:g}."
        found += fixed.ROW_EXPORT.get(report._method, "")
        values = report.numeric["values"]
        grid = values[values["domain"] == "G"]
        below, above = grid["below_low"].mean(), grid["above_high"].mean()
        if below > 0 or above > 0:
            found += (
                f" {percent(below)} of the native values are below it and {percent(above)} "
                "above, so the PNG clips them."
            )
    return found + _png_direction(report)


def _batch(report):
    batch = report.batch
    if batch["status"] != "complete":
        return ""
    found = fixed.BATCH_SENTENCES[batch["result"]].format(
        k=batch["n_rows"], m=batch["batch_size"]
    )
    if batch["contract_dependent"] and batch["result"] != "different":
        found += " The configuration makes it depend on them all the same."
    return found


# ------------------------------------------------------------------ the document


def check_detail(detail):
    if not isinstance(detail, str) or detail not in _DETAILS:
        raise ValueError(f'detail must be "full" or "basic"; got {detail!r}')


def _basic_note(note):
    """A problem with only what happens, what to do and its code."""
    left_out = dict.fromkeys((
        "how_it_happens", "why_it_matters", "why_it_helps", "how_to_check", "check_code",
        "published", "limits",
    ))
    return dict(note, **left_out, keys=(), references=())


def _basic(report, found, blocks, figures, images):
    """The rest of the basic report, after the title and the tiles in ``blocks``."""
    problems = [note for note in found if note["section"] == "problem"]
    blocks.append(("text", *fixed.GENERATED))
    blocks.append(("text", fixed.INTRO_LIMITS, ()))
    blocks.append(("text", _short(problems), ()))

    number = 0

    def heading(title):
        nonlocal number
        number += 1
        blocks.append(("heading", f"{number}. {title}"))

    heading("What your synthetic images look like")
    blocks.extend(_figure_blocks(report, images, figures, True))
    blocks.extend(
        block for block in (_spatial(report, True), _sizes(report, True)) if block is not None
    )
    features = _features(report)
    if features:
        blocks.append(("text", features, ()))

    heading("Problems and how to fix them")
    blocks.extend(("note", _basic_note(note)) for note in problems)
    if not problems:
        blocks.append(("text", fixed.SHORT_NONE, ()))
    rows = [
        (
            f"{note['title']} ({note['id']})",
            note["what_to_do" if note["id"] == "BP10" else "problem"], (),
        )
        for note in found if note["section"] != "problem"
    ]
    if rows:
        heading("Also worth knowing")
        blocks.append(("table", rows))

    left = not_checked(report)
    if left:
        heading("Not checked")
        blocks.extend(("text", _left_out(item), ()) for item in left)

    heading("Learn more")
    blocks.append(("text", fixed.BASIC_MORE, ()))
    _closing(blocks, title=False)  # one reference: right after how to cite
    return blocks


def _left_out(item):
    what = item["what"][0].upper() + item["what"][1:]
    return f"{what}: {item['why']}."


def _closing(blocks, title=True):
    """The end of the report: links, how to cite and references."""
    blocks.append(("links", fixed.LINKS))
    blocks.append(("text", *fixed.CITE))
    if title:
        blocks.append(("heading", "References"))
    blocks.append(("references",))


def build(report, *, figures=False, images=None, detail="full"):
    """The blocks of the report; with ``figures=False``, nothing is drawn."""
    check_detail(detail)
    method = report._method
    found = notes(report, method)
    problems = [note for note in found if note["section"] == "problem"]
    worth = [note for note in found if note["section"] == "worth_knowing"]
    always = [note for note in found if note["section"] == "always"]

    blocks = [("title", "Morphology report", _subtitle(report))]
    tiles = _tiles(report, problems)
    if tiles:
        blocks.append(("tiles", tiles))
    if detail == "basic":
        return _basic(report, found, blocks, figures, images)
    blocks.append(("text", *fixed.GENERATED))  # first: TINTOlib is always reference 1
    blocks.append(("text", fixed.INTRO, ()))
    blocks.append(("text", fixed.INTRO_LIMITS, ()))
    blocks.append(("text", _short(problems), ()))

    number = 0

    def heading(title):
        nonlocal number
        number += 1
        blocks.append(("heading", f"{number}. {title}"))

    heading("What your synthetic images look like")
    blocks.extend(_figure_blocks(report, images, figures, False))
    blocks.extend(block for block in (_spatial(report), _sizes(report)) if block is not None)
    blocks.append((
        "text", f"{fixed.NOT_A_SCORE} {fixed.NOT_A_SCORE_PUB[0]}", fixed.NOT_A_SCORE_PUB[1]
    ))
    for paragraph in (
        _features(report), _most_loaded(report), _fewest_samples(report), _export(report),
        _batch(report),
    ):
        if paragraph:
            blocks.append(("text", paragraph, ()))

    heading("Problems and how to fix them")
    blocks.extend(("note", note) for note in problems)
    if not problems:
        blocks.append(("text", fixed.SHORT_NONE, ()))
    heading("Worth knowing")
    blocks.extend(("note", note) for note in worth)
    if not worth:
        blocks.append(("text", "Nothing else.", ()))
    if method in fixed.METHODS:
        heading(f"About {text.DISPLAY_NAMES.get(method, method)}")
        blocks.append(("table", fixed.METHODS[method]))
    heading("Before you train")
    blocks.extend(("note", note) for note in always)

    heading("Not checked")
    left = not_checked(report)
    for item in left:
        blocks.append(("text", _left_out(item), ()))
        if item["how"]:
            blocks.append(("code", item["how"]))
    if not left:
        blocks.append(("text", "Nothing: every stage was completed.", ()))

    heading("Learn more")
    _closing(blocks)
    return blocks


def save(report, path, *, images=None, detail="full"):
    """See :meth:`MorphologyReport.save`."""
    check_detail(detail)
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix not in _FORMATS:
        raise ValueError(
            f"the extension of path must be .html (or .htm), .md or .pdf; got {path.name!r}"
        )
    if not path.parent.is_dir():
        raise FileNotFoundError(f"the folder of path does not exist: {path.parent}")
    if images is not None:
        _plot._check_images(report, images, 0)
    # Everything is made in memory first: a failure leaves no half-written report.
    blocks = build(report, figures=True, images=images, detail=detail)
    if suffix == ".pdf":
        from ._render_pdf import render

        path.write_bytes(render(blocks))
    elif suffix == ".md":
        from ._render_markdown import render

        folder = path.with_name(f"{path.stem}_files")
        written, files = render(blocks, folder.name)
        if files:
            folder.mkdir(exist_ok=True)
            for name, data in files.items():
                (folder / name).write_bytes(data)
        path.write_text(written, encoding="utf-8")
    else:
        from ._render_html import render

        path.write_text(render(blocks), encoding="utf-8", errors="backslashreplace")
    return path
