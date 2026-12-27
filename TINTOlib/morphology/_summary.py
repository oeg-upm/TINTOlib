"""The summary of the morphology report that ``fit`` and ``fit_transform`` print.

It describes the TRAIN features of the fit that has just ended, with the brief analysis of
:mod:`._report`. It works on a copy of the encoder, leaves the random generators as they were,
shows no warning and never interrupts the fit.
"""

from __future__ import annotations

import copy
import math
import random
import textwrap
import warnings

import numpy as np
import pandas as pd

from TINTOlib.utils.image_size import SQUARED, resolve_shape

from . import _document_text as fixed
from . import _practices_text as text
from . import _report
from ._document import _REGION, feature_sentences, image_pixels, several_channels
from ._measures import items_of
from ._plot import method_title
from ._practices import (
    _cluster_words, _clusters, _factor_channels, _mixed,
    at_random, count, decimals, joined, level_word, notes, percent, png_limits,
)
from ._probe import _TIME
from ._reasons import sentence
from ._text import _ascii, _wrap

WIDTH = 88
_MOTIVE_CHARS = 120
# The methods where a pixel is not simply one feature: the summary says what it is. CLUSTERS,
# whose pixels are clusters of rows, has its own sentences.
_MEANINGS = ("BarGraph", "DistanceMatrix", "Combination", "SuperTML", "FeatureWrap", "BIE")
# The order of "also worth knowing". BP8, the cells of CLUSTERS, is said with its features.
_OTHERS = ("BP11", "BP6", "BP9", "BP3", "BP12")
_TOO_LARGE = object()


class TrainingRows:
    """The TRAIN features of one fit, as they were before the transformer, in one private copy.

    ``copy_now``: copy them now, because a transformer can change ``x``; else when the summary
    reads them.
    """

    def __init__(self, x, *, copy_now):
        self._source = x
        self._features = self._why = None
        if copy_now:
            self.take()

    def take(self):
        """``(features, None)``, or ``(None, why there are none)``."""
        source, self._source = self._source, None
        if source is not None:
            try:
                if int(source.memory_usage(index=False).sum()) > _report._BRIEF_BYTES:
                    self._why = _TOO_LARGE
                else:
                    self._features = source.copy()
            except Exception as error:
                self._why = error
        return self._features, self._why


def print_summary(encoder, rows):
    """Print the summary of the fit of ``encoder``, or why there is none.

    Nothing is kept in the encoder, and the random generators of NumPy and Python are left as
    they were. An error is not raised: only ``KeyboardInterrupt`` and the like go through.
    """
    numpy_state, python_state = np.random.get_state(), random.getstate()
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            as_written, in_ascii = _summary_text(encoder, rows)
        try:
            print(as_written, flush=True)
        except UnicodeEncodeError:  # this output cannot write some names of the data
            print(in_ascii, flush=True)
    except Exception:
        pass  # if the text cannot be printed, nothing else is done
    finally:
        np.random.set_state(numpy_state)
        random.setstate(python_state)


def _summary_text(encoder, rows):
    """The summary or the short text, twice: ``(as written, in ASCII)``."""
    try:
        features, why = rows.take()
        if why is _TOO_LARGE:
            return _both(unavailable, fixed.SUMMARY_TOO_LARGE, large=True)
        if why is not None:
            raise why
        if len(features) < 2:
            return _both(unavailable, fixed.SUMMARY_TOO_FEW)
        return _both(compose, _analyzed(encoder, features))
    except Exception as error:
        return _both(unavailable, _motive(error))


def _both(write, *args, **kwargs):
    return write(*args, **kwargs), write(*args, ascii_only=True, **kwargs)


def _as_written(paragraph, first=""):
    """As :func:`._text._wrap` at ``WIDTH``, with the characters left as they are."""
    return textwrap.fill(
        str(paragraph), WIDTH, initial_indent=first, subsequent_indent=" " * len(first),
        break_on_hyphens=False,
    )


def _in_ascii(paragraph, first=""):
    return _wrap(paragraph, WIDTH, first)


def _analyzed(encoder, features):
    """The brief report, made with a copy of the encoder and of its transformer."""
    clone = copy.copy(encoder)
    if encoder.transformer is not None:
        clone.transformer = copy.deepcopy(encoder.transformer)
    return _report._analyze(clone, features, brief=True)


def _motive(error):
    lines = str(error).strip().splitlines()
    found = type(error).__name__ + (f": {lines[0]}" if lines else "")
    return found[:_MOTIVE_CHARS]


def unavailable(why, *, large=False, ascii_only=False):
    """The short text for a fit without summary."""
    wrap = _in_ascii if ascii_only else _as_written
    second = fixed.SUMMARY_UNAVAILABLE_LARGE if large else fixed.SUMMARY_UNAVAILABLE_TRY
    written = "\n".join(
        [wrap(fixed.SUMMARY_UNAVAILABLE.format(why=why)), second]
        + ["  " + line for line in fixed.SUMMARY_SNIPPET[:2]]
    )
    return _ascii(written) if ascii_only else written


# ------------------------------------------------------------------ the text


def compose(report, *, ascii_only=False):
    """The summary of a brief report: ``WIDTH`` columns except code and addresses.

    The names of the data stay as they are written; ``ascii_only`` escapes them.
    """
    found = notes(report, report._method)
    wrap = _in_ascii if ascii_only else _as_written
    explained = any(note["id"] == "BP1" for note in found)  # lost and shared are said there
    links = [f"{label + ':':<24}{address}" for label, address in fixed.LINKS]
    blocks = [
        [fixed.SUMMARY_TITLE, "=" * len(fixed.SUMMARY_TITLE), wrap(_header(report))],
        _section(fixed.SUMMARY_FEATURES, _features(report, explained), wrap),
        _section(fixed.SUMMARY_PIXELS, _pixels(report), wrap),
        _problems(report, found, wrap),
        _others(report, found, wrap),
        _section(fixed.SUMMARY_UNCHECKED, _unchecked(report), wrap),
        [wrap(fixed.SUMMARY_LIMITS)],
        [fixed.SUMMARY_SEE] + ["  " + line for line in fixed.SUMMARY_SNIPPET],
        links + list(fixed.SUMMARY_CITE),
        [fixed.SUMMARY_HIDE],
    ]
    written = "\n\n".join("\n".join(block) for block in blocks if block)
    return _ascii(written) if ascii_only else written


def _section(title, paragraphs, wrap):
    """A titled block, or nothing without paragraphs. An empty paragraph is an empty line."""
    if not paragraphs:
        return []
    return [title] + [wrap(paragraph, "  ") for paragraph in paragraphs]


def _header(report):
    contract, rows = report.contract, report.rows
    features = count(contract["n_features"], "feature") + image_pixels(contract)
    available = rows["n_available"]
    trained = count(available, "training row")
    if rows["status"] != "complete":
        trained += ", none of them drawn"
    else:
        drawn = rows["n_drawn"] - rows["n_invalid"]
        if drawn < available:
            trained += f", {drawn} of them drawn"
    return f"{method_title(contract)}: {features}, {trained}."


def _cluster_meaning(report):
    """What a pixel of CLUSTERS is."""
    if _cluster_words(report)[0] == "latent factor":
        return fixed.SUMMARY_FACTOR_PIXELS
    channels = _factor_channels(report)
    if not channels:
        return fixed.SUMMARY_CLUSTER_PIXELS
    named = fixed.SUMMARY_FACTOR_CHANNEL[len(channels) > 1].format(channel=joined(channels))
    return f"{fixed.SUMMARY_CLUSTER_PIXELS} {named}"


def _features(report, explained):
    """``explained``: the note BP1 says below which features are lost or share their pixel."""
    table, n_features = report.features, len(report.features)
    found = [_cluster_meaning(report)] if _clusters(report) else []
    if report.probe["status"] == "complete":
        represented = int((table["state"] == "represented").sum())
        if explained:  # with every feature represented, BP1 is about shared pixels
            below = (
                fixed.SUMMARY_ALL_SEE_BELOW if represented == n_features
                else fixed.SUMMARY_SEE_BELOW
            )
            found.append(below.format(r=represented, F=n_features))
        else:
            template = fixed.SUMMARY_ALL if represented == n_features else fixed.SUMMARY_SOME
            first = template.format(F=n_features, r=represented)
            # None without one pixel for each feature
            collisions = report.assignment["n_features_in_collisions"]
            if collisions == 0 and report._method not in _REGION + ("Clusters",):
                blur = report.contract["blur"]
                active = blur is not None and blur["active"]
                first += fixed.SUMMARY_NO_CENTER if active else fixed.SUMMARY_NO_SHARED
            found.append(first + ".")
            if represented == n_features:
                found.append(fixed.SUMMARY_NONE_LOST)
    else:
        of_time = report.probe["reason"] == _TIME
        found.append(fixed.SUMMARY_UNPROBED_TIME if of_time else fixed.SUMMARY_UNPROBED)
    others = " ".join(feature_sentences(report, lost=not explained))
    if others:
        found.append(others)
    meaning = _meaning(report)
    if meaning is not None:
        found.append(meaning)
    return found


def _meaning(report):
    method = report._method
    if method not in _MEANINGS:
        return None
    words = next(
        words for heading, words, _ in fixed.METHODS[method] if heading == fixed.MEANS
    ).replace("`", "")
    return fixed.SUMMARY_PIXEL.format(meaning=words[0].lower() + words[1:])


def _pixels(report):
    counted = _cluster_pixels(report) if _clusters(report) else _changed(report)
    found = counted + _invalid_rows(report) + _smallest(report)
    return [" ".join(found)] if found else []


def _invalid_rows(report):
    rows = report.rows
    if not rows["n_invalid"]:  # none, or the rows were not drawn
        return []
    return [fixed.SUMMARY_INVALID.format(k=rows["n_invalid"], n=rows["n_drawn"])]


def _held(report):
    """The pixels that the features change (``J``), in any channel; or None."""
    support = report.supports["masks"]["J"]
    if support is None:
        return None
    return support.any(axis=2) if support.ndim == 3 else support


def _cluster_pixels(report):
    """How many pixels there are for the clusters, and whether neighbors are alike.

    Nothing says that features or clusters change pixels.
    """
    canvas = report.contract["canvas"]
    number, _ = items_of(report)
    found, where = [], fixed.SUMMARY_WHERE
    if canvas is not None and number is not None:
        cells = canvas[0] * canvas[1]
        things = _cluster_words(report)[number != 1]
        found.append(fixed.SUMMARY_CELLS.format(cells=cells, n=number, things=things))
        if cells > number:
            empty = cells - number
            found.append(
                fixed.SUMMARY_EMPTY_ONE if empty == 1 else fixed.SUMMARY_EMPTY.format(k=empty)
            )
            # "These pixels" would be read as the empty ones.
            where = fixed.SUMMARY_WHERE_HELD.format(thing=_cluster_words(report)[0])
    held = _held(report)
    if held is not None and np.count_nonzero(held):
        found += _neighbors(report, held, int(np.count_nonzero(held)), where)
    return found


def _changed(report):
    """How many pixels the features change (``J``), and whether neighbors are alike there."""
    held = _held(report)
    if held is None:
        return []
    cells, changed = held.size, int(np.count_nonzero(held))
    summary = report.supports["summary"]
    exact = bool((summary[summary["domain"] == "J"]["quality"] == "exact").all())
    values = {
        "j": changed, "cells": cells, "p": percent(changed / cells), "k": cells - changed,
        "channels": fixed.ANY_CHANNEL if several_channels(report) else "",
    }
    first = fixed.SUMMARY_CHANGED_EXACT if exact else fixed.SUMMARY_CHANGED_SEEN
    found = [first.format(**values)]
    if values["k"]:
        # Such a feature can have a pixel of its own that never changes: it is not empty.
        states = set(report.features["state"])
        held_still = states & {"constant_in_train", "no_observed_influence", "not_evaluable"}
        if not exact:
            one, several = fixed.SUMMARY_UNCHANGED_SEEN_ONE, fixed.SUMMARY_UNCHANGED_SEEN
        elif held_still:
            one, several = fixed.SUMMARY_UNCHANGED_HELD_ONE, fixed.SUMMARY_UNCHANGED_HELD
        else:
            one, several = fixed.SUMMARY_UNCHANGED_ONE, fixed.SUMMARY_UNCHANGED_EXACT
        found.append((one if values["k"] == 1 else several).format(**values))
        if exact and "constant_in_train" in states:
            found.append(
                fixed.SUMMARY_UNCHANGED_CONSTANT_ONE if values["k"] == 1
                else fixed.SUMMARY_UNCHANGED_CONSTANT
            )
    if changed:
        found += _neighbors(report, held, changed)
    return found


def _neighbors(report, held, changed, where=fixed.SUMMARY_WHERE):
    spatial = report.spatial
    of_j = spatial[spatial["domain"] == "J"]
    edges = list(of_j["edges"])
    # The pixels of two channels can be neighbors of each other: then nothing is said.
    touching = bool((held[:, :-1] & held[:, 1:]).any() or (held[:-1] & held[1:]).any())
    if edges and all(value == 0 for value in edges) and not touching:
        return [(fixed.SUMMARY_ALONE if changed == 1 else fixed.SUMMARY_APART).format(j=changed)]

    values, missing = [], []
    used = [channel for channel, _ in _mixed(report)]
    for entry in of_j.itertuples(index=False):
        if used and entry.channel not in used:
            continue  # no algorithm writes in it
        if entry.quality != "not_evaluable":
            moran, geary = float(entry.moran_mean), float(entry.geary_mean)
            if math.isfinite(moran) and math.isfinite(geary):
                values.append({
                    "channel": entry.channel, "m": decimals(moran), "g": decimals(geary),
                    "r": at_random(entry.nodes),
                })
                continue
        missing.append(entry.channel)
    if not values:
        # With neighbors and the rows drawn, say that the question has no answer.
        neighbors = touching or any(pd.notna(value) and value > 0 for value in edges)
        if neighbors and report.rows["status"] == "complete":
            return [fixed.SUMMARY_NO_SPATIAL]
        return []
    if len(of_j) > 1:
        channels = "; ".join(fixed.SUMMARY_SPATIAL_CHANNEL.format(**value) for value in values)
        found = [fixed.SUMMARY_SPATIAL_CHANNELS.format(where=where, channels=channels)]
        if missing:
            found.append(
                fixed.SUMMARY_SPATIAL_MISSING[len(missing) > 1].format(channel=joined(missing))
            )
        found.append(fixed.SUMMARY_SPATIAL_READ_CHANNELS)
    else:
        found = [
            fixed.SUMMARY_SPATIAL.format(where=where, **values[0]), fixed.SUMMARY_SPATIAL_READ,
        ]
    blur = report.contract["blur"]
    if blur is not None and blur["active"]:
        found.append(fixed.SPATIAL_BLUR)
    return found


def _smallest(report):
    """The smallest square image size, for the methods that let the size be chosen."""
    number, items = items_of(report)
    canvas = report.contract["canvas"]
    if number is None or canvas is None:
        return []
    if _clusters(report):
        items = _cluster_words(report)[number != 1]
    elif number == 1:
        items = items[:-1]
    pixels = canvas[0] * canvas[1]
    if number > pixels:
        return [fixed.SUMMARY_TOO_SMALL.format(n=number, items=items)]
    blur = report.contract["blur"]
    side = resolve_shape(SQUARED, number)[0]
    if pixels <= side * side or (blur is not None and blur["active"]):
        return []  # with blur, the other pixels are not spare
    return [fixed.SUMMARY_SMALLEST.format(n=number, items=items, a=side)]


def _problems(report, found, wrap):
    paragraphs = []
    for note in found:
        if note["section"] == "problem":
            if paragraphs:
                paragraphs.append("")
            paragraphs += _problem(report, note)
    return _section(fixed.SUMMARY_PROBLEMS, paragraphs or [fixed.SHORT_NONE], wrap)


def _problem(report, note):
    """What happens and what to do, in one paragraph each."""
    export = report.numeric["export"]
    if note["id"] == "BP2" and export["scaling"] == "per_image_min_max":
        word = "color" if level_word(export) == "color" else "gray"
        happens = fixed.SUMMARY_BP2.format(word=word)
        limits = png_limits(report)
        what = fixed.SUMMARY_BP2_NPY
        if limits is not None:
            what = fixed.SUMMARY_BP2_LIMITS.format(limits=limits)
        has_code = False
    else:
        happens, what = note["problem"], note["what_to_do"]
        has_code = note["code"] is not None
    what = (what or "").replace("`", "")
    if len(what) > 1 and what[1].islower():  # after the colon; a name such as TINTOlib stays
        what = what[0].lower() + what[1:]
    second = [fixed.SUMMARY_WHAT.format(what=what)] if what else []
    if has_code:
        second.append(fixed.SUMMARY_CODE)
    paragraphs = [f"{note['title']}. {happens}", " ".join(second)]
    return [paragraph.replace("`", "") for paragraph in paragraphs if paragraph]


def _others(report, found, wrap):
    by_id = {note["id"]: note for note in found if note["section"] == "worth_knowing"}
    if _clusters(report):
        by_id.pop("BP9", None)  # already said: a pixel is a cluster or a factor, not a feature
    lines = [_other(report, by_id[identifier]) for identifier in _OTHERS if identifier in by_id]
    if report._method in fixed.SUMMARY_ROW_SCALE:  # not a note: the user cannot change it
        lines.insert(0, fixed.SUMMARY_ROW_SCALE[report._method])
    if not lines:
        return []
    return [fixed.SUMMARY_OTHERS] + [wrap(line, "  - ") for line in lines]


def _other(report, note):
    identifier = note["id"]
    if identifier == "BP11" and _clusters(report):
        return fixed.SUMMARY_BP11_CLUSTERS.format(things=_cluster_words(report)[1])
    # The note BP6 explains how: by this, the layout is the order of the columns.
    if identifier == "BP6" and note["how_it_happens"] == text.BP6_HOW["order"]:
        return fixed.SUMMARY_BP6_ORDER
    return {
        "BP11": fixed.SUMMARY_BP11, "BP6": fixed.SUMMARY_BP6, "BP9": fixed.SUMMARY_BP9,
        "BP3": fixed.SUMMARY_BP3, "BP12": fixed.SUMMARY_BP12,
    }[identifier]


def _unchecked(report):
    """The stages that did not run: those of time in one sentence, the others with why."""
    probe, rows, batch = report.probe, report.rows, report.batch
    coupling = report.numeric["coupling"]
    stages = [("the probe of the features", probe)]
    # Without a PNG there is nothing to probe; without the probe, it is already said.
    if coupling["reason"] not in ("probe_skipped", "format_npy_writes_no_png"):
        stages.append(("the probe of the exported PNG files", coupling))
    stages += [("the TRAIN rows", rows), ("the batch check", batch)]
    left = [(what, stage) for what, stage in stages if stage["status"] != "complete"]
    timed = [what for what, stage in left if stage["reason"] == _TIME]
    found = [fixed.SUMMARY_TIME.format(left=joined(timed))] if timed else []
    for what, stage in left:
        if stage["reason"] != _TIME:
            found.append(fixed.SUMMARY_REASON.format(
                what=what[0].upper() + what[1:],
                why=sentence(stage["reason"], stage.get("estimated_seconds")),
            ))
    return found
