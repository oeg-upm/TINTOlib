"""``MorphologyReport.good_practices``: when each note applies and the code that it proposes.

Everything comes from the report alone. The code uses only the names ``encoder``, ``train``,
``validation``, ``X_train``, ``report`` and ``analyze_morphology``, and imports the rest. It
prints no values of the data, except the limits of ``png_clip``.
"""

from __future__ import annotations

import json
import math

import numpy as np
import pandas as pd

from . import _practices_text as text
from ._contract import _METHODS, MAPPING_METHODS
from ._measures import canvas_sizes, items_of

COLUMNS = (
    "id", "section", "title", "problem", "how_it_happens", "why_it_matters", "what_to_do",
    "why_it_helps", "code", "how_to_check", "check_code", "published", "references",
    "evidence", "limits",
)
_MODULES = {name: module for module, name in _METHODS}
_COLUMNS = 88  # of the proposed code
_RELOCATING = ("TINTO", "DeepInsight", "Fotomics")
_CLUSTERS_WITH_SIZES = ("kmeans", "kmedoids", "gaussianMix", "aggloKNN", "mixMethod")
_REGION_METHODS = ("BarGraph", "SuperTML", "BIE", "Combination")
_PAIR_METHODS = ("DistanceMatrix", "Combination")
_ONE_EACH = ("IGTD", "REFINED", "Clusters")  # no relocation: no features to collide after it
_SIZE_WORDS = {
    "current": "the one you have", "square": "the smallest square",
    "compact": "the most compact rectangle", "room": "a square with some room",
}
_ANALYZE = "report = analyze_morphology(encoder, X_train)"


def _note(identifier, section, title, problem, why, what, evidence, limits, *, how_it=None,
          helps=None, code=None, how=None, check=None, pub=None):
    """One note; ``pub`` is ``(sentence, reference keys)`` or None.

    ``keys`` are the reference keys, which the report uses to number them.
    """
    published, keys = (None, ()) if pub is None else pub
    code = None if code is None else _short_lines(code)
    return dict(zip(COLUMNS, (
        identifier, section, title, problem, how_it, why, what, helps, code, how, check,
        published, tuple(text.REFERENCES[key][1] for key in keys), evidence, limits,
    )), keys=tuple(keys))


def _short_lines(code):
    """A comment at the end of a line longer than ``_COLUMNS`` goes on the line before."""
    lines = []
    for line in code.split("\n"):
        statement, mark, comment = line.partition("  # ")
        if mark and len(line) > _COLUMNS and statement.strip():
            indent = " " * (len(statement) - len(statement.lstrip()))
            lines += [f"{indent}# {comment}", statement.rstrip()]
        else:
            lines.append(line)
    return "\n".join(lines)


def percent(share):
    """A proportion as a percentage with two significant figures, never in exponent form."""
    rounded = float(f"{100 * share:.2g}")
    if rounded >= 100 and share < 1:
        return ">99%"
    return np.format_float_positional(rounded, trim="-") + "%"


def decimals(value):
    """``value`` with two decimals; never ``-0.00``."""
    found = f"{value:.2f}"
    return "0.00" if found == "-0.00" else found


def at_random(nodes):
    """Moran's I of values placed at random, ``-1/(nodes - 1)``, never written as zero."""
    found = decimals(-1 / (int(nodes) - 1))
    return "about 0" if found == "0.00" else found


def shares(fractions):
    """Percentages of the parts of one whole, all with the decimals that the smallest needs."""
    smallest = min((share for share in fractions if share > 0), default=0)
    decimals = len(percent(smallest)[:-1].partition(".")[2]) if smallest else 0
    return [f"{100 * share:.{decimals}f}%" for share in fractions]


def joined(words):
    """``"a"``, ``"a and b"``, ``"a, b and c"``."""
    words = list(words)
    return words[0] if len(words) == 1 else ", ".join(words[:-1]) + " and " + words[-1]


def count(number, noun, plural=None):
    return f"{number} {noun if number == 1 else plural or noun + 's'}"


def listed(names, most=5):
    """``"a, b, c"``, with ``"and k more"`` after the first ``most``."""
    names = [str(name) for name in names]
    found = ", ".join(names[:most])
    return found + (f" and {len(names) - most} more" if len(names) > most else "")


# ------------------------------------------------------------------ code


def _literal(value):
    """``value`` as Python source."""
    if isinstance(value, str):
        return json.dumps(value)
    if isinstance(value, (bool, int, np.integer)) or value is None:
        return repr(value if value is None or isinstance(value, bool) else int(value))
    if isinstance(value, (float, np.floating)):
        return repr(float(value))
    if isinstance(value, (tuple, list)):
        items = ", ".join(_literal(item) for item in value)
        if isinstance(value, list):
            return f"[{items}]"
        return f"({items},)" if len(value) == 1 else f"({items})"
    return repr(value)


def _import(report):
    method = report._method
    return [] if method is None else [f"from {_MODULES[method]} import {method}", ""]


def _algorithm(report):
    """What makes CLUSTERS another method if left out: the algorithm, and those of mixMethod."""
    if report._method != "Clusters":
        return []
    parameters = report.contract["parameters"]
    found = []
    if parameters.get("algorithm") is not None:
        found.append(("algorithm", _literal(parameters["algorithm"])))
    if parameters.get("algorithm") == "mixMethod" and parameters.get("ensamMethod"):
        found.append(("ensamMethod", _literal(list(parameters["ensamMethod"]))))
    return found


def _constructor(report, changes):
    """The lines of ``encoder = Class(...)``.

    ``changes``: ``(name, source of the value, comment or None)``; with name None, a line that
    is only the comment.
    """
    parameters = report.contract["parameters"]
    lines = [f"encoder = {report.contract['method']}("]
    if parameters.get("problem") is not None:
        lines.append(f"    problem={_literal(parameters['problem'])},")
    target = parameters.get("target", -1)
    if target is not None and target != -1:
        lines.append(f"    target={_literal(target)},")
    lines += [f"    {name}={value}," for name, value in _algorithm(report)]
    for name, value, comment in changes:
        if name is None:
            lines.append(f"    # {comment}")
            continue
        line = f"    {name}={value},"
        if comment:
            line = f"{line.ljust(28)}  # {comment}"
        lines.append(line)
    lines.append(f"    {text.KEEP}")
    lines.append(")")
    return lines


def _refit(report, changes):
    return "\n".join(_import(report) + _constructor(report, changes) + ["encoder.fit(train)"])


def _target_position(report):
    """The position of the target, if it is one that dropping columns can move; else None."""
    parameters = report.contract["parameters"]
    target = parameters.get("target")
    if parameters.get("problem") == "unsupervised" or isinstance(target, (bool, str)):
        return None
    if not isinstance(target, (int, np.integer)) or target == -1:
        return None
    return int(target)


def _drop_and_refit(report, columns):
    """Drop the features that do not reach the synthetic image and fit again, on the same
    target. The encoder is kept, so that it keeps all its settings."""
    listed_columns = ", ".join(_plain_literal(name) for name in columns)
    drop = [
        f"columns = [{listed_columns}]",
        "X_train = X_train.drop(columns=columns)",
        "train = train.drop(columns=columns)  # and the same columns of any other set",
    ]
    position = _target_position(report)
    if position is None:
        return "\n".join(drop + ["encoder.fit(train)"])
    keep = [f"target = train.columns[{position}]  # its name: the positions change below"]
    again = ["encoder.target = train.columns.get_loc(target)", "encoder.fit(train)"]
    return "\n".join(keep + drop + again)


# ------------------------------------------------------------------ BP1


def _relocation_settings(report, method):
    """What the configuration needs so that relocation is admitted."""
    parameters = report.contract["parameters"]
    if method == "TINTO":
        algorithm, submatrix = parameters.get("algorithm"), parameters.get("submatrix")
        option = parameters.get("option")
        changes = []
        if algorithm != "PCA" or submatrix is not True:
            changes += [("algorithm", '"PCA"', None), ("submatrix", "True", None)]
        if option not in ("mean", "maximum"):
            changes.append(("option", '"mean"', None))
        return changes
    if method == "DeepInsight" and parameters.get("algorithm_rd") != "PCA":
        return [("algorithm_rd", '"PCA"', "relocation needs PCA")]
    return []


def _bar_gap(pixel_width, n_features):
    """The smallest ``gap`` that leaves height for the bars."""
    return max(0, math.floor(pixel_width * (2 - n_features) / (n_features + 1)) + 1)


def _collision_fix(report, method, n_features, size):
    """``(sentence, changes of the constructor, why it helps)`` for features that share a
    pixel."""
    contract = report.contract
    side = math.isqrt(n_features - 1) + 1  # ceil(sqrt(n_features))
    too_small = size is not None and n_features > size[0] * size[1]
    larger = None
    if too_small:
        larger = (
            "image_size", f"({side}, {side})",
            f"{side * side} pixels for {n_features} features; before, ({size[0]}, {size[1]})",
        )
    relocation = contract["relocation"]
    if method not in _RELOCATING or relocation is None or relocation["reason"] == "applied":
        if too_small:
            return text.BP1_LARGER_SIZE, [larger], text.BP1_HELPS_CANVAS
        return None, [], None

    reason = relocation["reason"]
    settings = _relocation_settings(report, method)
    greedy = contract["parameters"].get("algorithm_opt") == "greedy"
    solver = '"greedy"' if greedy else '"lsa"'
    helps = text.BP1_HELPS_RELOCATION
    if too_small:
        changes = [larger, *settings]
        if reason == "not_requested":
            changes.append(
                ("relocate", solver, None) if greedy
                else (None, None, "do not pass relocate=None")
            )
        return text.BP1_LARGER_CANVAS.format(F=n_features), changes, helps
    if reason == "not_requested":
        return text.BP1_RELOCATE, [("relocate", solver, None), *settings], helps
    if settings:
        return text.BP1_NOT_ADMITTED, settings, helps
    return text.BP1_NOT_ADMITTED_DATA, [], helps


def _mechanisms(report, method, collides, reasons):
    """How features come to share a pixel or to be lost: one sentence or several."""
    blur = report.contract["blur"]
    found = []
    if collides and method in ("DeepInsight", "Fotomics"):
        combination = text.BP1_COMBINATION.get(report.contract["variant"], "their average")
        found.append(text.BP1_HOW_AVERAGE.format(method=method, combination=combination))
    elif collides and method == "TINTO":
        if blur is not None and blur["active"]:
            found.append(text.BP1_HOW_BLUR.format(option=blur["option"]))
        else:
            found.append(text.BP1_HOW_OVERWRITE)
    if "zero_bar_height" in reasons:
        found.append(text.BP1_HOW_BARS)
    if "single_interval_at_fit" in reasons:
        found.append(text.BP1_HOW_INTERVAL)
    return " ".join(found) or text.BP1_HOW_OTHER


def _relocation_limits(method):
    own = text.BP1_LIMITS_FOTOMICS if method == "Fotomics" else ""
    return text.BP1_LIMITS_RELOCATION + own


def _lost_or_shared(report, method):
    features, assignment, contract = report.features, report.assignment, report.contract
    lost = features[features["state"] == "confirmed_lost"]
    collides = bool(assignment["collision_rate"])
    if lost.empty and not collides:
        return None
    n_features = len(features)
    size = None
    if contract["position_kind"] == "pixel" and contract["canvas"] is not None:
        size = tuple(int(side) for side in contract["canvas"])

    problem = []
    if len(lost):
        problem.append(text.BP1_LOST.format(
            n_lost=len(lost), F=n_features, reach="reaches" if len(lost) == 1 else "reach",
            names=listed(lost["feature"]),
        ))
    if collides:
        problem.append(text.BP1_SHARED.format(
            n_col=assignment["n_features_in_collisions"], F=n_features
        ))
    if size is not None and n_features > size[0] * size[1]:
        problem.append(text.BP1_CANVAS.format(
            cells=count(size[0] * size[1], "pixel"), F=n_features
        ))

    blur = contract["blur"]
    why = [text.BP1_WHY_LOST] if len(lost) else []
    if collides:
        why.append(text.BP1_WHY_SHARED)

    attempts, code, helps = [], None, None
    if collides:
        sentence, changes, helps = _collision_fix(report, method, n_features, size)
        if sentence:
            attempts.append(sentence)
        if changes:
            code = _refit(report, changes)
    if (method == "TINTO" and blur is not None and not blur["requested"]
            and features["overwritten_by"].notna().any()):
        attempts.append(text.BP1_BLUR)
    reasons = set(lost["reason"])
    if "zero_bar_height" in reasons:
        attempts.append(text.BP1_ZERO_HEIGHT)
        gap = _bar_gap(int(contract["parameters"]["pixel_width"]), n_features)
        code = _refit(report, [("gap", str(gap), None)])
    if "single_interval_at_fit" in reasons:
        constant = lost[lost["reason"] == "single_interval_at_fit"]["feature"].tolist()
        attempts.append(
            text.BP1_SINGLE_INTERVAL if len(constant) == 1 else text.BP1_SINGLE_INTERVALS
        )
        # With no feature left there is nothing to fit.
        code = _drop_and_refit(report, constant) if len(constant) < n_features else None
    if attempts and helps is None:
        helps = text.BP1_HELPS_OTHER

    pub = None
    if collides and method in text.BP1_PUB:
        published, keys = text.BP1_PUB[method]
        if method == "DeepInsight":
            published = f"{published} {text.BP1_PUB_RELOCATION[0]}"
            keys = keys + text.BP1_PUB_RELOCATION[1]
        pub = (published, keys)

    rate = assignment["collision_rate"] is not None
    check = [_ANALYZE]
    if rate:
        check.append('report.assignment["collision_rate"]')
    check.append('report.features["state"].value_counts()')
    relocating = method in _RELOCATING
    return _note(
        "BP1", "problem", text.BP1_TITLE_LOST if len(lost) else text.BP1_TITLE_SHARED,
        " ".join(problem), " ".join(why), " ".join(attempts) or None,
        text.EVIDENCE_EXPERIMENTS if relocating else text.EVIDENCE_CODE,
        _relocation_limits(method) if relocating else text.BP1_LIMITS_OTHER,
        how_it=_mechanisms(report, method, collides, reasons), helps=helps, pub=pub,
        code=code, how=text.BP1_CHECK if rate else text.BP1_CHECK_NO_RATE,
        check="\n".join(check),
    )


def _plain_literal(name):
    """A column label as source: NumPy scalars as Python ones."""
    if isinstance(name, (str, np.str_)):
        return json.dumps(str(name))
    if isinstance(name, np.generic):
        name = name.item()
    return repr(name)


# ------------------------------------------------------------------ BP2


def _observed_limits(report):
    """Smallest and largest native values of the rows on the whole grid, or None."""
    values = report.numeric["values"]
    grid = values[(values["domain"] == "G") & (values["quality"] != "not_evaluable")]
    if grid.empty:
        return None
    low, high = float(grid["min"].min()), float(grid["max"].max())
    return (low, high) if math.isfinite(low) and math.isfinite(high) and high > low else None


def png_limits(report):
    """The source of the fixed limits to propose for the PNG: ``"auto"``, those observed in
    the rows, or None."""
    if report._layout["auto_bounds"]:
        return '"auto"'
    observed = _observed_limits(report)
    return None if observed is None else _literal(observed)


def level_word(export):
    """What a value becomes in the PNG: a gray level or, with a color map, a color."""
    return "color" if export["polarity"] is None else "gray level"


def _intensity(report, method):
    export = report.numeric["export"]
    check = "\n".join([_ANALYZE, 'report.numeric["values"][["domain", "below_low", "above_high"]]'])
    if export["scaling"] == "per_image_min_max":
        level = level_word(export)
        problem = text.BP2_PER_IMAGE
        outside = report.numeric["coupling"]["n_features_outside_footprint"]
        if outside:
            problem += text.BP2_PER_IMAGE_COUPLED.format(n_out=outside, F=len(report.features))
        limits = png_limits(report)
        helps = text.BP2_PER_IMAGE_HELPS.format(level=level)
        if limits is None:
            what = text.BP2_PER_IMAGE_TRY_B
            code = _refit(report, [("format", '"npy"', None)])
            how, check = None, None
        else:
            what = text.BP2_PER_IMAGE_TRY
            problem_line = report.contract["parameters"].get("problem")
            other = [f"problem={_literal(problem_line)}"] if problem_line is not None else []
            target = report.contract["parameters"].get("target", -1)
            if target is not None and target != -1:
                other.append(f"target={_literal(target)}")
            other += [f"{name}={value}" for name, value in _algorithm(report)]
            other.append('format="npy"')
            code = "\n".join(
                _import(report)
                + ["# Option A: one fixed scale for every synthetic image"]
                + _constructor(report, [("png_clip", limits, None)])
                + ["encoder.fit(train)", "",
                   "# Option B, instead of option A: the exact values, without PNG",
                   "# (keep your other settings, without png_clip)",
                   f"# encoder = {report.contract['method']}({', '.join(other)})"]
            )
            how = text.BP2_PER_IMAGE_CHECK
        return _note(
            "BP2", "problem", text.BP2_PER_IMAGE_TITLE.format(level=level), problem,
            text.BP2_PER_IMAGE_WHY.format(level=level), what, text.EVIDENCE_CODE,
            text.BP2_PER_IMAGE_LIMITS, how_it=text.BP2_PER_IMAGE_HOW_IT.format(level=level),
            helps=helps, code=code, how=how, check=check,
        )
    if export["scaling"] != "fixed_limits":
        return None
    values = report.numeric["values"]
    grid = values[values["domain"] == "G"]
    below, above = grid["below_low"].mean(), grid["above_high"].mean()
    if not (below > 0 or above > 0):  # also False for NaN
        return None
    observed = _observed_limits(report)
    if method == "Clusters":
        changes = [("format", '"npy"', None), ("npy_dtype", '"float64"', None)]
    elif method in _RELOCATING + ("IGTD", "REFINED") and observed is not None:
        changes = [(
            "png_clip", _literal(observed),
            'observed values; or format="npy" for the exact ones',
        )]
    else:
        changes = [("format", '"npy"', None)]
    level = level_word(export)
    return _note(
        "BP2", "problem", text.BP2_CLIPPED_TITLE,
        text.BP2_CLIPPED.format(p_low=percent(below), p_high=percent(above)),
        text.BP2_CLIPPED_WHY.format(level=level), text.BP2_CLIPPED_TRY, text.EVIDENCE_CODE,
        text.BP2_LIMITS, how_it=text.BP2_CLIPPED_HOW_IT.format(level=level),
        helps=text.BP2_CLIPPED_HELPS, code=_refit(report, changes),
        how=text.BP2_CLIPPED_CHECK, check=check,
    )


def _color_map(report, method):
    export = report.numeric["export"]
    if (method not in MAPPING_METHODS or export["status"] != "available"
            or export["polarity"] is not None or export["lut"] is None):
        return None
    pub = text.BP12_PUB if method == "REFINED" else None
    return _note(
        "BP12", "worth_knowing", text.BP12_TITLE, text.BP12_PROBLEM.format(lut=export["lut"]),
        text.BP12_WHY, text.BP12_TRY, text.EVIDENCE_CODE, text.BP12_LIMITS,
        how_it=text.BP12_HOW, helps=text.BP12_HELPS.format(level_gray="gray level"),
        code=_refit(report, [("cmap", '"gray"', None)]), pub=pub,
    )


# ------------------------------------------------------------------ the pixels of CLUSTERS
# Also used by the summary of fit.


def _clusters(report):
    """Whether each pixel is a cluster or a factor of CLUSTERS, not a feature."""
    return report._method == "Clusters" and report.contract["variant"] != "kde"


def _mixed(report):
    """``[(channel, algorithm)]`` of mixMethod, in the order of ensamMethod; else nothing.

    The other channels of its synthetic images stay empty.
    """
    if report.contract["variant"] != "mixMethod":
        return []
    algorithms = report.contract["parameters"].get("ensamMethod") or ()
    return list(zip(report._layout["channels"], algorithms))


def _factor_channels(report):
    return [channel for channel, algorithm in _mixed(report) if algorithm == "factor"]


def _cluster_words(report):
    """What the pixels of CLUSTERS stand for: ``(one, several)``."""
    factors = _factor_channels(report)
    if report.contract["variant"] == "factor" or (factors and len(factors) == len(_mixed(report))):
        return "latent factor", "latent factors"
    if factors:
        return "cluster or factor", "clusters or factors"
    return "cluster", "clusters"


# ------------------------------------------------------------------ BP3 to BP5


def _blur(report):
    blur = report.contract["blur"]
    if blur is None or not blur["active"]:
        return None
    constructor = _constructor(report, [("blur", "blur", None)])
    code = "\n".join(
        _import(report)
        + [f"for blur in (False, True):  {text.BP3_CODE_COMMENT}"]
        + ["    " + line for line in constructor]
        + ["    encoder.fit(train)",
           '    encoder.transform(train, f"images/blur_{blur}/train")',
           '    encoder.transform(validation, f"images/blur_{blur}/validation")']
    )
    return _note(
        "BP3", "worth_knowing", text.BP3_TITLE,
        text.BP3_PROBLEM.format(mode=blur["mode"], option=blur["option"]),
        text.BP3_WHY, text.BP3_TRY, text.EVIDENCE_METHOD, text.BP3_LIMITS, code=code,
        how_it=text.BP3_HOW.format(option=blur["option"]), helps=text.BP3_HELPS,
        pub=text.BP3_PUB,
    )


def _separate_groups(report):
    if _clusters(report):  # the pixels are not features that a method spreads out
        return None
    summary = report.supports["summary"]
    of_j = summary[(summary["domain"] == "J") & summary["cells"].notna()]
    found = [
        entry for entry in of_j.itertuples(index=False)
        if entry.cells > 0 and (entry.edges == 0 or (entry.components > 1 and entry.share < 0.5))
    ]
    if not found:
        return None
    worst = max(found, key=lambda entry: entry.components)
    problem = text.BP4_PROBLEM.format(
        share=percent(worst.share), groups=count(int(worst.components), "group")
    )
    if len(summary[summary["domain"] == "J"]) > 1:
        problem = text.BP4_CHANNEL.format(channel=worst.channel) + problem[1:]
    if worst.edges == 0:
        problem += text.BP4_NO_EDGES
    return _note(
        "BP4", "worth_knowing", text.BP4_TITLE, problem, text.BP4_WHY, text.BP4_TRY,
        text.EVIDENCE_METHOD, text.BP4_LIMITS, how_it=text.BP4_HOW, helps=text.BP4_HELPS,
        code='report.spatial[report.spatial["domain"].isin(["J", "S"])]',
    )


def _canvas(report, method):
    sizes = canvas_sizes(report)
    if len(sizes) < 2 or sizes["spare_pixels"].iloc[0] < 0:  # more features than pixels: BP1
        return None
    number, items = items_of(report)
    height, width = sizes["image_size"].iloc[0]
    cells, empty = height * width, int(sizes["spare_pixels"].iloc[0])
    values = {
        "height": height, "width": width, "cells": cells, "n": number, "items": items,
        "empty": empty,
    }
    blur = report.contract["blur"]
    blurred = blur is not None and blur["active"]  # the empty pixels are then only no center
    problem = (text.BP5_PROBLEM if empty else text.BP5_PROBLEM_FULL).format(**values)
    if blurred:
        problem = text.BP5_PROBLEM_BLUR.format(**values)
    fixed = method in _RELOCATING
    default = text.BP5_DEFAULTS["fixed" if fixed else "square"].format(items=items)
    why = f"{text.BP5_WHY} {text.BP5_WHY_FREE}" if fixed else text.BP5_WHY
    helps = text.BP5_HELPS_ONE_EACH if method in _ONE_EACH else text.BP5_HELPS
    if blurred:  # nothing is said about empty space
        why, helps = text.BP5_WHY_BLUR, text.BP5_HELPS_BLUR
    options = joined(
        f"{size[0]}x{size[1]} ({_SIZE_WORDS[name]})"
        for name, size in zip(sizes["canvas"], sizes["image_size"])
    )
    clusters = method == "Clusters"
    what = (text.BP5_TRY_NO_ZOOM if clusters else text.BP5_TRY).format(options=options)

    changes = [("image_size", "size", None)]
    kde = report.contract["variant"] == "kde"
    if clusters and not kde:  # the default number of clusters may not fit in a small canvas
        chosen = report.contract["parameters"].get("n_clusters")
        if chosen is not None:
            changes.append(("n_clusters", _literal(chosen), None))
    if not clusters:
        shown = 'report.assignment["occupancy"], report.assignment["collision_rate"]'
    elif kde:
        shown = 'report.assignment["occupancy"]'
    else:  # the cells of CLUSTERS are not placed features: count them
        shown = "len(report.pixel_map(channel=0)) / (size[0] * size[1])"
    code = "\n".join(
        _import(report)
        + [f"for size in {[tuple(size) for size in sizes['image_size']]}:  "
           f"{text.BP5_CODE_COMMENT}"]
        + ["    " + line for line in _constructor(report, changes)]
        + ["    encoder.fit(train)",
           "    " + _ANALYZE,
           f"    print(size, {shown})"]
    )

    pub = text.BP5_PUB.get(method)
    if method == "TINTO" and blurred:
        pub = None
    return _note(
        "BP5", "worth_knowing",
        text.BP5_TITLE_EMPTY if cells >= 2 * number and not blurred else text.BP5_TITLE_FITS,
        problem, why, what, text.EVIDENCE_GENERAL, text.BP5_LIMITS_SHAPE,
        how_it=text.BP5_HOW.format(default=default),
        helps=helps,
        code=code, pub=pub,
    )


# ------------------------------------------------------------------ BP6 and BP7


def _arguments(report, head):
    """The arguments of the encoder of an audit, one by one."""
    found = ['problem="unsupervised"']
    found += [f"{key}={value}" for key, value in _algorithm(report)]
    return found + (["random_seed=seed"] if head == "lambda seed" else [])


def _audit_code(report, seeded, from_target):
    save = 'encoder.saveHyperparameters("encoder.pkl")'
    if from_target:
        return save
    name = report.contract["method"]
    settings = "".join(f", {key}={value}" for key, value in _algorithm(report))
    names = "order_audit, seed_audit" if seeded else "order_audit"
    # one comment on its own line: at the end of a line it would be cut in the PDF
    keep = "# in both, keep your other settings" if seeded else text.KEEP

    def call(head, arguments):
        line = f"    {head}: {name}({arguments}),"
        if len(line) <= _COLUMNS:
            return [line]
        return [f"    {head}: {name}("] + [
            f"        {argument}," for argument in _arguments(report, head)
        ] + ["    ),"]

    lines = _import(report)[:1] + [
        f"from TINTOlib.morphology import {names}", "", save, keep, "order_audit(",
        *call("lambda", f'problem="unsupervised"{settings}'), "    X_train,", ")",
    ]
    if seeded:
        lines += [
            "seed_audit(",
            *call("lambda seed", f'problem="unsupervised"{settings}, random_seed=seed'),
            "    X_train,", ")",
        ]
    return "\n".join(lines)


def _order_and_seed(report, method):
    # nothing supports saying that aggloKNN depends on the order of the columns
    if method is None or (method == "Clusters" and report.contract["variant"] == "aggloKNN"):
        return None
    contract = report.contract
    parameters, variant = contract["parameters"], contract["variant"]
    seeded = parameters.get("random_seed") is not None
    from_target = False
    cause = text.BP6_CAUSES.get(method, text.BP6_CAUSE_ORDER)
    mechanism = method if method in text.BP6_HOW else "order"
    if "t-SNE" in (
        parameters.get("algorithm") if method == "TINTO" else None,
        parameters.get("algorithm_rd"),
    ):
        cause, mechanism = text.BP6_CAUSE_TSNE, "t-SNE"
    elif method == "Clusters":
        if seeded:
            cause = text.BP6_CAUSE_SEED
        else:  # kde places the features in order
            mechanism = "order" if variant == "kde" else None
    elif method == "BIE" and variant == "correlated":
        cause, from_target, mechanism = text.BP6_CAUSE_CORRELATED, True, "correlated"
    elif method == "SuperTML":
        if variant == "VF":
            cause, from_target, mechanism = text.BP6_CAUSE_FOREST, True, "forest"
        else:
            seeded = False  # the seed only reaches the random forest of VF
    if from_target:
        what = text.BP6_TRY_CORRELATED if method == "BIE" else text.BP6_TRY_TARGET
    else:
        what = text.BP6_TRY if seeded else text.BP6_TRY_NO_SEED
    how_it = None if mechanism is None else text.BP6_HOW[mechanism]
    helps = text.BP6_HELPS_SAVE if from_target else text.BP6_HELPS
    if _clusters(report):
        thing = _cluster_words(report)[0]
        helps = text.BP6_HELPS_CLUSTERS.format(thing=thing)
        if thing == "latent factor":  # every pixel is one
            how_it = text.BP6_HOW_FACTORS
    return _note(
        "BP6", "worth_knowing", text.BP6_TITLE,
        text.BP6_PROBLEM.format(method=text.DISPLAY_NAMES.get(method, method), cause=cause),
        text.BP6_WHY, what, text.EVIDENCE_CODE, text.BP6_LIMITS,
        how_it=how_it, helps=helps,
        code=_audit_code(report, seeded, from_target), pub=text.BP6_PUB.get(mechanism),
    )


def _batch(report):
    dependent = bool(report.contract["batch_dependent"])
    result = report.batch["result"]
    if not dependent and result != "different":
        return None
    problem = text.BP7_PROBLEM
    if result != "different":
        problem += text.BP7_CONFIGURATION_ONLY
    code, what = None, text.BP7_TRY_OTHER
    if report._method == "TINTO" and report.contract["parameters"].get("train_m") and dependent:
        # train_m is deprecated: the code does not pass it at all
        what = text.BP7_TRY_TINTO
        code = _refit(report, [(None, None, "do not pass train_m")])
    return _note(
        "BP7", "problem", text.BP7_TITLE, problem, text.BP7_WHY, what,
        text.EVIDENCE_CODE if dependent else text.EVIDENCE_METHOD, text.BP7_LIMITS,
        how_it=text.BP7_HOW, helps=text.BP7_HELPS, code=code, how=text.BP7_CHECK,
        check="\n".join([_ANALYZE, 'report.batch["result"]']),
    )


# ------------------------------------------------------------------ BP8 to BP10


def knn_channels(report):
    """The channels of mixMethod whose algorithm is aggloKNN, in the order of ensamMethod."""
    if report.contract["variant"] != "mixMethod":
        return []
    algorithms = report.contract["parameters"].get("ensamMethod") or ()
    return [
        channel for channel, algorithm in zip(report._layout["channels"], algorithms)
        if algorithm == "aggloKNN"
    ]


def only_knn(report):
    """Whether every count is what the k-NN of aggloKNN predicts."""
    if report.contract["variant"] == "aggloKNN":
        return True
    voted = knn_channels(report)
    if not voted:
        return False
    counted = {p["channel"] for p in report._layout["places"] if p["n_samples"] is not None}
    # Also when the other channels have no count: nothing would be left to describe.
    return len(voted) == len(report._layout["channels"]) or bool(counted) and counted <= set(voted)


def counted_places(report):
    """The clusters with a count that describes their size, and the channels left out.

    In mixMethod with some other algorithm, the channels of aggloKNN are left out.
    """
    found = [p for p in report._layout["places"] if p["n_samples"] is not None]
    if only_knn(report):
        return found, []
    voted = knn_channels(report)
    return [p for p in found if p["channel"] not in voted], voted


def _cluster_cells(report, method):
    variant = report.contract["variant"]
    entity = text.BP8_ENTITIES.get(variant)
    if method != "Clusters" or entity is None:  # with kde each cell is a feature
        return None
    places = report._layout["places"]
    sizes = [p["n_samples"] for p in places if p["n_samples"] is not None]
    kinds = {p["holds"] for p in places}
    factor = variant == "factor" or kinds == {"latent factor"}
    if factor:
        title = text.BP8_TITLE_FACTOR
    elif "latent factor" in kinds:
        title = text.BP8_TITLE_MIXED
    else:
        title = text.BP8_TITLE_CLUSTER
    problem = text.BP8_PROBLEM.format(entity=entity)
    why = text.BP8_WHY_FACTOR if factor else text.BP8_WHY
    relation = variant
    if variant == "kmeans" and report.contract["parameters"].get("RBFMethod") is True:
        relation = "kmeans_rbf"
    how_it = (text.BP8_HOW_FACTOR if factor else text.BP8_HOW).format(
        relation=text.BP8_RELATIONS[relation]
    )
    what = text.BP8_TRY_FACTOR if factor else text.BP8_TRY_CLUSTER
    columns = '["row", "column", "label"]' if not sizes else '["row", "column", "label", "n_samples"]'
    lines = ["report.plot_pixels()", f"report.pixel_map()[{columns}]"]
    section, how, check, small = "worth_knowing", None, None, 0
    knn = only_knn(report)  # its counts are what the k-NN predicts: no warning
    counted, voted = counted_places(report)  # voted: channels of mixMethod left out
    if sizes and variant in _CLUSTERS_WITH_SIZES:
        described = [p["n_samples"] for p in counted]
        median = float(np.median(described))
        problem += (text.BP8_SIZES_KNN if knn else text.BP8_SIZES).format(
            low=min(described), high=max(described), N=report.rows["n_available"],
            median=f"{median:g}",
        )
        if knn:
            none = sum(size == 0 for size in described)
            if none:
                problem += text.BP8_KNN_NONE.format(k=none, get="gets" if none == 1 else "get")
        else:
            small = sum(size <= 1 for size in described)
    if small:
        section, how = "problem", text.BP8_CHECK
        source = 'report.pixel_map()'
        if voted:  # only the channels that the warning counts
            kept = [name for name in report._layout["channels"] if name not in voted]
            source = f'report.pixel_map().query("channel in {kept}")'
        check = "\n".join([_ANALYZE, f'{source}["n_samples"].min()'])
        problem += text.BP8_SMALL.format(k=small, has="has" if small == 1 else "have")
        why += text.BP8_WHY_SMALL
        what += text.BP8_TRY_SMALL
        clusters = max(
            sum(p["channel"] == channel for p in places)
            for channel in report._layout["channels"]
        )
        fewer = math.isqrt(max(clusters - 1, 0)) ** 2  # the largest square below
        if fewer >= 4:
            change = [("n_clusters", str(fewer), f"before, {clusters}")]
            lines += [""] + _import(report) + _constructor(report, change) + ["encoder.fit(train)"]
    for channel in voted:  # empty when every channel is aggloKNN: the texts above say it
        problem += text.BP8_MIX_KNN.format(channel=channel)
    helps = None
    if sizes and variant in _CLUSTERS_WITH_SIZES:
        helps = text.BP8_HELPS_KNN if knn else text.BP8_HELPS
    elif factor:
        helps = text.BP8_HELPS_FACTOR
    return _note(
        "BP8", section, title, problem, why, what, text.EVIDENCE_METHOD, text.BP8_LIMITS,
        how_it=how_it, helps=helps, code="\n".join(lines), how=how, check=check,
        pub=text.BP8_PUB,
    )


def _causes(report, method):
    """Why pixels and features do not match one to one in this report."""
    blur, variant = report.contract["blur"], report.contract["variant"]
    present = (
        ("blur", blur is not None and blur["active"]),
        ("shared", bool(report.assignment["collision_rate"])),
        ("region", method in _REGION_METHODS),
        ("row_scale", method in _PAIR_METHODS),  # DistanceMatrix and Combination
        ("pair", method in _PAIR_METHODS),
        ("bits", method == "FeatureWrap"),
        ("cluster", method == "Clusters" and variant != "kde"),
        ("scale", report.numeric["export"]["scaling"] == "per_image_min_max"),
    )
    return [text.BP9_CAUSES[name] for name, here in present if here]


def _attributions(report, method):
    if report.probe["status"] != "complete":
        return None
    most = report.assignment["max_footprint_multiplicity"]
    sizes = report.features["footprint_size"].dropna()
    if most is None or sizes.empty or not (most > 1 or sizes.max() > 1):
        return None
    most, largest = int(most), int(sizes.max())
    problem = []
    if most > 1:
        problem.append(text.BP9_MOST.format(m=most))
    if largest > 1:
        problem.append(text.BP9_LARGEST.format(s=largest))
    causes = _causes(report, method)
    return _note(
        "BP9", "worth_knowing", text.BP9_TITLE, " ".join(problem), text.BP9_WHY, text.BP9_TRY,
        text.EVIDENCE_METHOD, text.BP9_LIMITS,
        how_it=text.BP9_HOW.format(cause=joined(causes)) if causes else None,
        helps=text.BP9_HELPS, code="report.pixel_map()\nreport.plot_pixels()",
        pub=text.BP9_PUB if method == "TINTO" else None,
    )


def _augmentation(report, method):
    if method is None:
        return None
    title, problem, why, how = (
        text.BP11_TITLE, text.BP11_PROBLEM, text.BP11_WHY, text.BP11_HOW
    )
    if _clusters(report):
        thing, things = _cluster_words(report)
        title, problem, why, how = (
            template.format(thing=thing, things=things) for template in (
                text.BP11_TITLE_CLUSTERS, text.BP11_PROBLEM_CLUSTERS,
                text.BP11_WHY_CLUSTERS, text.BP11_HOW_CLUSTERS,
            )
        )
    return _note(
        "BP11", "worth_knowing", title, problem, why,
        text.BP11_TRY, text.EVIDENCE_PUBLISHED, text.BP11_LIMITS, how_it=how,
        helps=text.BP11_HELPS, code=text.BP11_CODE, pub=text.BP11_PUB,
    )


def _always(method):
    return _note(
        "BP10", "always", text.BP10_TITLE, text.BP10_PROBLEM, text.BP10_WHY, text.BP10_TRY,
        text.EVIDENCE_GENERAL,
        text.BP10_LIMITS if method in text.BP10_WITH_EXPERIMENTS
        else text.BP10_LIMITS_CODE_ONLY,
        helps=text.BP10_HELPS, code=text.BP10_CODE, pub=text.BP10_PUB,
    )


def notes(report, method):
    """The notes that apply, as dicts with the columns and the reference ``keys``.

    ``method``: the name of one of the twelve methods, or None for another encoder.
    """
    found = [
        _lost_or_shared(report, method),
        _intensity(report, method),
        _color_map(report, method),
        _blur(report),
        _separate_groups(report),
        _canvas(report, method),
        _order_and_seed(report, method),
        _batch(report),
        _cluster_cells(report, method),
        _attributions(report, method),
        _augmentation(report, method),
        _always(method),
    ]
    return [note for note in found if note is not None]


def good_practices(report, method):
    """See :meth:`MorphologyReport.good_practices`."""
    found = notes(report, method)
    # object columns: a missing code stays None
    return pd.DataFrame(
        {column: pd.Series([note[column] for note in found], dtype=object) for column in COLUMNS}
    )
