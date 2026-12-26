"""``MorphologyReport.to_dict``: the report with the types of JSON only."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

SCHEMA_VERSION = 1
_DOMAINS_OF_MASKS = ("G", "J", "V", "S", "B", "undetermined")


def plain(value):
    """``value`` with JSON types only; NaN, NA and infinities become None.

    Something that cannot be converted is described by its type, never by its content.
    """
    if value is None or value is pd.NA or value is pd.NaT:
        return None
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, (np.datetime64, np.timedelta64)):  # a timedelta64 is a NumPy integer
        return str(type(value))
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        return float(value) if math.isfinite(value) else None
    if isinstance(value, str):
        return str.__str__(value)
    if isinstance(value, dict):
        return {str(key): plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [plain(item) for item in value]
    if isinstance(value, np.ndarray):
        return plain(value.tolist())
    if isinstance(value, np.dtype):
        return str(value)
    return str(type(value))


def label(value):
    """A feature label: str, int, float and bool keep their type, any other one is its str()."""
    kept = (str, bool, int, float, np.bool_, np.integer, np.floating)
    if isinstance(value, kept) and not isinstance(value, np.timedelta64):
        return plain(value)
    return str(value)


def records(table):
    """The rows of a DataFrame as a list of dicts."""
    columns = list(table.columns)
    values = {column: table[column].tolist() for column in columns}
    return [
        {str(column): plain(values[column][i]) for column in columns} for i in range(len(table))
    ]


def to_dict(report, *, include_masks=False):
    """See :meth:`MorphologyReport.to_dict`."""
    contract = plain(dict(report.contract, feature_names=None))
    names = report.contract["feature_names"]
    contract["feature_names"] = None if names is None else [label(name) for name in names]

    features = records(report.features.drop(columns="feature"))
    for record, name in zip(features, report.features["feature"].tolist()):
        record["feature"] = label(name)

    supports = {"summary": records(report.supports["summary"])}
    if include_masks:
        masks = report.supports["masks"]
        supports["masks"] = {
            domain: None if masks[domain] is None else masks[domain].astype(int).tolist()
            for domain in _DOMAINS_OF_MASKS
        }
        multiplicity = report.supports["multiplicity"]
        supports["multiplicity"] = None if multiplicity is None else multiplicity.tolist()

    pixels = []
    for channel in report._layout["channels"]:
        if channel in report._layout["pairs"]:  # d x d cells: only said
            pixels.append({"channel": channel, "holds": "pair of features"})
            continue
        table = report.pixel_map(channel=channel)
        found = records(table.drop(columns="features"))
        for record, held in zip(found, table["features"].tolist()):
            record["features"] = [label(name) for name in held]
        pixels.extend(found)

    average = {key: plain(report.average[key]) for key in ("images", "quality", "reason")}
    if include_masks:  # averages over the rows, not rows
        average["mean"] = plain(report.average["mean"])
        average["std"] = plain(report.average["std"])
    similarity = {
        key: plain(value) for key, value in report.similarity.items()
        if key not in ("table", "pairs")
    }
    similarity["table"] = records(report.similarity["table"])
    variogram = {
        key: plain(value) for key, value in report.variogram.items() if key != "table"
    }
    variogram["table"] = records(report.variogram["table"])

    numeric = report.numeric
    return {
        "schema_version": SCHEMA_VERSION,
        "contract": contract,
        "features": features,
        "assignment": plain(report.assignment),
        "supports": supports,
        "probe": plain(report.probe),
        "rows": plain(report.rows),
        "spatial": records(report.spatial),
        "numeric": {
            "native": plain(numeric["native"]),
            "export": plain(numeric["export"]),
            "values": records(numeric["values"]),
            "coupling": plain(numeric["coupling"]),
        },
        "batch": plain(report.batch),
        "average": average,
        "similarity": similarity,
        "variogram": variogram,
        "summary": records(report.summary()),
        "good_practices": records(report.good_practices()),
        "pixels": pixels,
    }
