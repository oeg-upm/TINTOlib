"""Numeric representation: what the PNG does with the native values, and the exported probe.

The export is described from the configuration of the encoder, as its ``_img_to_files`` writes
it. Its effect on the footprint of each feature is measured by repeating the probe with
``representation="exported"``.
"""

from __future__ import annotations

import numpy as np

from TINTOlib.utils import constants

from . import _probe
from ._contract import MAPPING_METHODS
from ._semivariogram import Semivariogram
from ._spatial import Autocorrelation, float_chunks

# Limits on the native array of the methods that write a PNG with fixed ones.
_FIXED_LIMITS = {
    "DistanceMatrix": (0.0, 1.0),
    "Combination": (0.0, 1.0),
    "Clusters": (0.0, 255.0),
    "BarGraph": (0.0, 255.0),
    "BIE": (0.0, 255.0),
    "FeatureWrap": (0.0, 255.0),
    "SuperTML": (0.0, 255.0),
}
_PILLOW = ("Clusters", "BarGraph", "DistanceMatrix", "Combination", "SuperTML")
_GRAY_MATPLOTLIB = ("BIE", "FeatureWrap")


def native_polarity(method):
    """Whether a larger feature value gives a larger native value, in the mapping methods."""
    if method not in MAPPING_METHODS:
        return None
    return "inverted" if method == "IGTD" else "direct"  # IGTD writes 255 - scaled value


def lut_polarity(name):
    """Direction of a gray and monotonic colormap; None for any other one."""
    import matplotlib.pyplot as plt

    colormap = plt.get_cmap(name)
    table = colormap(np.arange(colormap.N))[:, :3]
    if not np.allclose(table, table[:, :1], rtol=0.0, atol=1e-12):
        return None
    steps = np.diff(table[:, 0])
    if np.all(steps >= 0) and table[-1, 0] > table[0, 0]:
        return "higher_is_lighter"
    if np.all(steps <= 0) and table[-1, 0] < table[0, 0]:
        return "higher_is_darker"
    return None


def describe_export(encoder, method):
    """What the PNG does, from the configuration. ``dtype`` and channels come from the images."""
    export = dict.fromkeys((
        "status", "reason", "scaling", "limits", "lut", "polarity", "dtype", "channels",
        "replicated_channels",
    ))
    if encoder.format == constants.npy_format:
        export.update(status="not_applicable", reason="format_npy_writes_no_png")
        return export
    if method is None:
        export.update(status="unknown", reason="unknown_encoder_class")
        return export
    export["status"] = "available"
    if method in MAPPING_METHODS:
        import matplotlib.pyplot as plt

        if getattr(encoder, "png_clip", None) is None:
            export["scaling"] = "per_image_min_max"
        else:
            low, high = encoder._resolve_png_bounds()
            export.update(scaling="fixed_limits", limits=(float(low), float(high)))
        export["lut"] = plt.get_cmap(encoder.cmap).name
    else:
        export.update(scaling="fixed_limits", limits=_FIXED_LIMITS[method])
        if method in _GRAY_MATPLOTLIB:
            export["lut"] = "gray"
    if method in _PILLOW:
        export["polarity"] = "higher_is_lighter"
    else:
        export["polarity"] = lut_polarity(export["lut"])
    return export


class ValueRange:
    """Minimum, maximum and position against the limits of the values of one domain."""

    def __init__(self, domain, limits):
        self.domain = domain
        self.limits = limits
        channels = domain.shape[2]
        self.total = [0] * channels
        self.minimum = [None] * channels
        self.maximum = [None] * channels
        self.counts = np.zeros((channels, 4), dtype=np.int64)  # below, at low, at high, above

    def add(self, chunk):
        """``chunk``: float64 images ``(n, H, W, C)``."""
        for channel in range(self.domain.shape[2]):
            values = chunk[..., channel][:, self.domain[:, :, channel]]
            if not values.size:
                continue
            self.total[channel] += values.size
            low, high = float(values.min()), float(values.max())
            if self.minimum[channel] is None:
                self.minimum[channel], self.maximum[channel] = low, high
            else:
                self.minimum[channel] = min(self.minimum[channel], low)
                self.maximum[channel] = max(self.maximum[channel], high)
            if self.limits is not None:
                bottom, top = self.limits
                self.counts[channel] += [
                    np.count_nonzero(values < bottom), np.count_nonzero(values == bottom),
                    np.count_nonzero(values == top), np.count_nonzero(values > top),
                ]


class Moments:
    """Mean and variance (``ddof=0``) of each cell, updated block by block in a stable way.

    A result that cannot be computed in float64 is NaN, never infinite.
    """

    def __init__(self):
        self.count, self.mean, self._squares = 0, None, None
        self._low = self._high = None

    def add(self, chunk):
        """``chunk``: float64 images ``(n, H, W, C)``."""
        n = len(chunk)
        low, high = chunk.min(axis=0), chunk.max(axis=0)
        with np.errstate(over="ignore", under="ignore", invalid="ignore"):
            mean = chunk.mean(axis=0)
            squares = ((chunk - mean) ** 2).sum(axis=0)
            if self.mean is None:
                self.count, self.mean, self._squares = n, mean, squares
                self._low, self._high = low, high
            else:
                total = self.count + n
                delta = mean - self.mean
                self.mean += delta * (n / total)
                self._squares += squares + delta ** 2 * (self.count * n / total)
                self.count = total
                np.minimum(self._low, low, out=self._low)
                np.maximum(self._high, high, out=self._high)
        self.mean[~np.isfinite(self.mean)] = np.nan

    def std(self):
        with np.errstate(under="ignore", invalid="ignore"):
            found = np.sqrt(self._squares / self.count)
        # Too large for float64, or so small that the squares became 0.
        found[~np.isfinite(found) | ((found == 0) & (self._high > self._low))] = np.nan
        return found


# The semivariogram of the report: lags 1 to 6 have 42 offsets; this bounds its work.
_MAX_LAG = 6
_OFFSETS = 42
_VARIOGRAM_WORK = 2e8
_VARIOGRAM_ROWS = 20
_PAIR_BYTES = 16  # indices of the two ends of the pairs, per pixel of J and displacement


def variogram_fits(joined):
    """Whether the indices of the semivariograms of all the channels stay within the budget."""
    return _PAIR_BYTES * _OFFSETS * int(np.count_nonzero(joined)) <= _probe._PROBE_BYTES


def variogram_rows(joined, n):
    """The rows, out of ``n``, that enter the semivariogram: all, or evenly spread ones."""
    cells = int(np.count_nonzero(joined))
    limit = max(_VARIOGRAM_ROWS, int(_VARIOGRAM_WORK // (_OFFSETS * max(cells, 1))))
    if limit >= n:
        return None
    return np.unique(np.linspace(0, n - 1, limit).round().astype(np.int64))


class RowStatistics:
    """Everything measured on the TRAIN rows: range per cell and, in G and J, the rest."""

    def __init__(self, joined=None, limits=None, *, variogram=False, chosen=None, average=True):
        self.joined = joined  # structural support (H, W, C), or None without a probe
        self.limits = limits
        self.high = self.low = None
        self.moments, self.values = {}, {}
        self.average = Moments() if average else None  # only for the figure
        self.variograms = None  # one per channel
        if variogram and joined is not None:
            self.variograms = [
                Semivariogram(joined[:, :, c], _MAX_LAG) for c in range(joined.shape[2])
            ]
        self.chosen = chosen  # positions of the rows of the semivariogram; None, all

    def add(self, images, indices=None):
        """``images``: native values ``(n, H, W, C)`` on the unzoomed grid.

        ``indices``: the positions of their rows, to choose those of the semivariogram.
        """
        if self.high is None:
            domains = {"G": np.ones(images.shape[1:], dtype=bool)}
            if self.joined is not None:
                domains["J"] = self.joined
            self.moments = {name: Autocorrelation(mask) for name, mask in domains.items()}
            self.values = {name: ValueRange(mask, self.limits) for name, mask in domains.items()}
            self.high, self.low = images.max(axis=0), images.min(axis=0)
        else:
            np.maximum(self.high, images.max(axis=0), out=self.high)
            np.minimum(self.low, images.min(axis=0), out=self.low)
        used = images
        if self.variograms is not None and self.chosen is not None and indices is not None:
            used = images[np.isin(np.asarray(indices), self.chosen)]
        measures = [*self.moments.values(), *self.values.values()]
        if self.average is not None:
            measures.append(self.average)
        for chunk in float_chunks(images):
            for measure in measures:
                measure.add(chunk)
        if self.variograms is not None and len(used):
            for chunk in float_chunks(used):
                for channel, found in enumerate(self.variograms):
                    found.add(chunk[..., channel])


# ------------------------------------------------------------- exported probe


class ExportResult:
    def __init__(self):
        self.status, self.reason = "complete", None
        self.estimated_seconds = None
        self.n_records, self.n_invalid = None, None
        self.footprints = {}  # feature -> packed (height, width) mask
        self.shape = None
        self.dtype, self.channels, self.replicated = None, None, None

    def skip(self, reason):
        self.status, self.reason = "skipped", reason
        return self

    def footprint(self, feature):
        """``(height, width)`` mask of a feature that has an entry in ``footprints``."""
        cells = int(np.prod(self.shape))
        return np.unpackbits(self.footprints[feature], count=cells).astype(bool).reshape(self.shape)

    def look_at(self, images):
        """Dtype and channels of a batch of exported images."""
        self.dtype = str(images.dtype)
        self.channels = 1 if images.ndim == 3 else images.shape[3]
        same = self.channels >= 3 and bool(
            np.all(images[..., :3] == images[..., :1])
            and (self.channels == 3 or np.all(images[..., 3] == 255))
        )
        self.replicated = same if self.replicated is None else self.replicated and same


def _cells_that_differ(base, image):
    """``(height, width)`` pixels that change in any channel; exported values are integers."""
    different = image != base
    return different.any(axis=-1) if different.ndim == 3 else different


def run_export_probe(encoder, probe, *, batch_dependent=False, max_seconds=None,
                     out_of_time=False):
    """Repeat the records of the native probe on the exported images: all of them, or none."""
    result = ExportResult()
    if encoder.format == constants.npy_format:
        return result.skip("format_npy_writes_no_png")
    if probe.status != "complete":
        return result.skip("probe_skipped")
    if out_of_time:
        return result.skip(_probe._TIME)
    table = probe.table
    records = [int(i) + 1 for i in np.flatnonzero(probe.valid)]  # rows of the table
    zoom = probe.geometry.zoom
    result.shape = probe.geometry.shape
    height, width = (side * zoom for side in result.shape)

    def draw(indices):
        return encoder.transform_to_arrays(
            table.iloc[[0, *indices]], representation="exported", max_batch_bytes=None
        )

    with _probe._quiet():
        try:
            base = draw([])
        except ValueError:
            return result.skip("exported_image_not_drawable")
        result.look_at(base)
        if base.shape[1:3] != (height, width):
            return result.skip("exported_image_not_drawable")
        nbytes = base[0].nbytes
        divisible = not batch_dependent and probe.independent is not False
        if not divisible and (len(records) + 1) * nbytes > _probe._BATCH_BYTES:
            return result.skip("batch_too_large")
        rate, _ = _probe.measure_rate(draw, [], _probe.pilot_of(records, nbytes), extra=1)
        per_block = len(records) or 1
        if divisible:
            per_block = max(1, _probe._BLOCK_BYTES // nbytes - 1)
        blocks = [records[i:i + per_block] for i in range(0, len(records), per_block)]
        result.estimated_seconds = _probe.estimate(rate, len(blocks), len(records) + len(blocks))
        if max_seconds is not None and result.estimated_seconds > max_seconds:
            return result.skip("estimated_time_above_max_seconds")

        result.n_records = len(probe.features)
        result.n_invalid = int(np.count_nonzero(~probe.valid))  # omitted here too
        for block in blocks:
            for indices, images in _probe._isolating(draw, block):
                if images is None:
                    result.n_invalid += len(indices)
                    continue
                result.look_at(images)
                small = images[:, ::zoom, ::zoom]
                for offset, index in enumerate(indices, start=1):
                    feature = int(probe.features[index - 1])
                    packed = np.packbits(_cells_that_differ(small[0], small[offset]).ravel())
                    if feature in result.footprints:
                        result.footprints[feature] |= packed
                    else:
                        result.footprints[feature] = packed
    return result
