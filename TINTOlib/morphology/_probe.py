"""Drawing through ``transform_to_arrays``: the probe of each feature and the TRAIN rows.

The images are drawn in blocks and none is kept in the report: the probe keeps one packed bit
mask per feature, and the rows keep what their statistics accumulate.

Time model: ``seconds = per_call * calls + per_image * images``.
"""

from __future__ import annotations

import time
import warnings
from contextlib import contextmanager

import numpy as np
import pandas as pd

from ._spatial import Autocorrelation, float_chunks

_BLOCK_BYTES = 256 * 1024 ** 2  # native images of one block
_BATCH_BYTES = 2 * 1024 ** 3  # a batch that cannot be split
_PROBE_BYTES = 1024 ** 3  # records and footprints of the probe; indices of the semivariogram
_PILOT = 16
_BASE_CANDIDATES = 50
_EPS_FACTOR = 64
_TIME = "estimated_time_above_max_seconds"
_TOO_MANY = "too_many_features_to_probe"
# Clock noise: the m - 1 extra images are never taken to cost less than this share of the call.
_NOISE = 0.1


def time_model(t1, tm, m):
    """``(seconds per call, seconds per image)`` from a call with one image and one with ``m``.

    The extra images cost ``max(tm - t1, 0.1 * tm)`` and the rest of the larger call is a cost
    per call, so a fixed cost is not multiplied by the number of images, and the estimate does
    not jump when noise makes ``tm`` smaller than ``t1``. With one image or without ``t1``, the
    whole time is shared among the images.
    """
    if t1 is None or m <= 1:
        return 0.0, tm / m
    per_image = max(tm - t1, _NOISE * tm) / (m - 1)
    return max(0.0, tm - m * per_image), per_image


def estimate(rate, calls, images):
    per_call, per_image = rate
    return per_call * calls + per_image * images


def pilot_of(records, nbytes):
    """The records of a pilot of the probe: with the base, what fits in a block, at least one."""
    return records[:max(1, min(_PILOT, _BLOCK_BYTES // nbytes - 1))]


def _seconds(draw, indices):
    """Time of one call, or None if it cannot be drawn."""
    start = time.perf_counter()
    try:
        draw(indices)
    except ValueError:
        return None
    return time.perf_counter() - start


def measure_rate(draw, one, pilot, extra=0):
    """Rate from a call with ``one`` and one with ``pilot``, and the pieces of the pilot.

    ``draw`` adds ``extra`` images to the rows it is given (the base of the probe). The caller
    has already drawn one image, as warm-up. A pilot that had to be split because of rows
    that cannot be drawn gives no cost per call.
    """
    t1 = _seconds(draw, one)
    start = time.perf_counter()
    pieces = list(_isolating(draw, pilot))
    tm = time.perf_counter() - start
    split = len(pieces) != 1 or pieces[0][1] is None
    m = max(1, extra + sum(len(indices) for indices, images in pieces if images is not None))
    return time_model(None if split else t1, tm, m), pieces


class Geometry:
    """Unzoomed grid and measured channels, decided with the first image drawn."""

    def __init__(self, image, zoom, method):
        image = np.asarray(image)
        self.native_dtype = image.dtype
        self.native_channels = 1 if image.ndim == 2 else image.shape[2]
        self.native_bytes = image.nbytes
        self.zoom = 1
        if isinstance(zoom, (int, np.integer)) and zoom > 1 and _is_repeated(image, int(zoom)):
            self.zoom = int(zoom)
        self._first_only = False
        if method == "SuperTML" and image.ndim == 3:
            self._first_only = bool(np.all(image == image[:, :, :1]))
        self.channels = 1 if self._first_only else self.native_channels
        self.shape = image[::self.zoom, ::self.zoom].shape[:2]
        if self.channels == 1:
            self.channel_names = ("L",)
        elif self.channels == 3:
            self.channel_names = ("R", "G", "B")
        else:
            self.channel_names = tuple(str(i) for i in range(self.channels))

    def measure(self, images):
        """Batch ``(n, H, W[, C])`` as ``(n, height, width, channels)`` on the unzoomed grid."""
        images = images[:, ::self.zoom, ::self.zoom]
        if images.ndim == 3:
            return images[..., None]
        return images[..., :1] if self._first_only else images


def _is_repeated(image, zoom):
    if image.shape[0] % zoom or image.shape[1] % zoom:
        return False
    small = image[::zoom, ::zoom]
    return np.array_equal(np.repeat(np.repeat(small, zoom, axis=0), zoom, axis=1), image)


@contextmanager
def _quiet():
    """Artificial records: no division warnings from NumPy and no SuperTML-VF notice."""
    with warnings.catch_warnings(), np.errstate(divide="ignore", invalid="ignore"):
        warnings.filterwarnings("ignore", message="SuperTML-VF", category=UserWarning)
        yield


def _render(encoder, frame):
    return encoder.transform_to_arrays(frame, max_batch_bytes=None)


def _isolating(draw, indices):
    """``(indices, images)`` pieces; a row that cannot be drawn comes with ``None``."""
    try:
        images = draw(indices)
    except ValueError:
        if len(indices) == 1:
            yield indices, None
            return
        half = len(indices) // 2
        yield from _isolating(draw, indices[:half])
        yield from _isolating(draw, indices[half:])
        return
    yield indices, images


def _relative_limit(*arrays):
    scale = max((float(np.max(np.abs(a))) if a.size else 0.0) for a in arrays)
    return _EPS_FACTOR * np.finfo(np.float64).eps * scale


def transform_check(transformer, frame):
    """``(transformed table, whether its halves give the same values)``."""
    whole = np.asarray(transformer.transform(frame.copy()), dtype=np.float64)
    if len(frame) < 2:
        return whole, True
    half = len(frame) // 2
    parts = np.concatenate([
        np.asarray(transformer.transform(piece.copy()), dtype=np.float64)
        for piece in (frame.iloc[:half], frame.iloc[half:])
    ])
    if parts.shape != whole.shape:
        return whole, False
    same = np.isclose(whole, parts, rtol=0.0, atol=_relative_limit(whole, parts), equal_nan=True)
    return whole, bool(same.all())


def column_statistics(frame):
    """Values in float64 and the median, maximum and minimum of each column."""
    values = frame.to_numpy(dtype=np.float64)
    table = pd.DataFrame(values)
    return values, table.median().to_numpy(), table.max().to_numpy(), table.min().to_numpy()


def probe_table(base, maximum, minimum, columns):
    """Base record first and then one record per moved feature; ``features[i]`` is its column.

    A record equal to the base is omitted, so a feature that is constant has none.
    """
    rows, features = [base], []
    for j in range(len(base)):
        if maximum[j] == minimum[j]:
            continue
        for value in (maximum[j], minimum[j]):
            if value != base[j]:
                record = base.copy()
                record[j] = value
                rows.append(record)
                features.append(j)
    return pd.DataFrame(np.vstack(rows), columns=columns), np.array(features, dtype=np.int64)


def changed(base, image, tolerance):
    """Cells of ``image`` that differ from ``base``."""
    if tolerance is not None:
        return np.abs(image.astype(np.float64) - base.astype(np.float64)) > tolerance
    if base.dtype.kind not in "f":
        return image != base
    scale = max(float(np.max(np.abs(base))), float(np.max(np.abs(image))))
    return np.abs(image - base) > _EPS_FACTOR * np.finfo(base.dtype).eps * scale


class ProbeResult:
    def __init__(self):
        self.status, self.reason = "complete", None
        self.features = np.zeros(0, dtype=np.int64)  # column moved by each record
        self.valid = np.zeros(0, dtype=bool)  # record drawn
        self.footprints = None  # one packed mask (height, width, channels) per feature
        self.table = None  # base first and then the records
        self.transformed = None
        self.base, self.base_row = None, None
        self.tolerance = None
        self.n_blocks = 0
        self.estimated_seconds = None
        self.rate = None  # (seconds per call, seconds per image)
        self.independent = None
        self.geometry = None

    def footprint(self, feature):
        shape = (*self.geometry.shape, self.geometry.channels)
        bits = np.unpackbits(self.footprints[feature], count=int(np.prod(shape)))
        return bits.astype(bool).reshape(shape)

    def skip(self, reason):
        self.status, self.reason = "skipped", reason
        return self


def run_probe(encoder, frame, *, method=None, batch_dependent=False, max_seconds=None,
              tolerance=None, out_of_time=False):
    """Probe every feature, or none: a stage that would take too long is skipped whole.

    ``out_of_time``: the caller has no time left, so the stage does not start.
    """
    result = ProbeResult()
    if out_of_time:
        return result.skip(_TIME)
    values, median, maximum, minimum = column_statistics(frame)
    columns = frame.columns
    zoom = getattr(encoder, "zoom", 1)

    with _quiet():
        base = median
        result.base = "median"
        image = _draw_one(encoder, pd.DataFrame(base[None, :], columns=columns))
        if image is None:
            result.base = "nearest_train_row"
            span = maximum - minimum
            moving = span > 0
            distance = np.sqrt((((values[:, moving] - median[moving]) / span[moving]) ** 2).sum(axis=1))
            for position in np.argsort(distance, kind="stable")[:_BASE_CANDIDATES]:
                image = _draw_one(encoder, pd.DataFrame(values[[position]], columns=columns))
                if image is not None:
                    base, result.base_row = values[position].copy(), int(position)
                    break
            if image is None:
                result.base = None
                return result.skip("no_drawable_base")
        result.geometry = geometry = Geometry(image[0], zoom, method)
        d = len(base)
        # The records, and one packed mask per feature for this probe and the exported one.
        cells = int(np.prod(geometry.shape)) * geometry.channels
        records_bytes = (2 * d + 1) * d * np.dtype(np.float64).itemsize
        if records_bytes + 2 * d * ((cells + 7) // 8) > _PROBE_BYTES:
            return result.skip(_TOO_MANY)
        table, features = probe_table(base, maximum, minimum, columns)
        result.table, result.features = table, features
        result.valid = np.zeros(len(features), dtype=bool)
        if tolerance is not None:
            result.tolerance = float(tolerance)
        elif geometry.native_dtype.kind == "f":
            result.tolerance = float(_EPS_FACTOR * np.finfo(geometry.native_dtype).eps)
        else:
            result.tolerance = 0.0

        if encoder.transformer != None:
            result.transformed, result.independent = transform_check(encoder.transformer, table)
        else:
            result.transformed = table.to_numpy()
        divisible = not batch_dependent and result.independent is not False
        if not divisible and len(table) * geometry.native_bytes > _BATCH_BYTES:
            return result.skip("batch_too_large")

        def draw(indices):
            return _render(encoder, table.iloc[[0, *indices]])

        records = list(range(1, len(table)))
        pilot = pilot_of(records, geometry.native_bytes)  # the base above was the warm-up
        result.rate, _ = measure_rate(draw, [], pilot, extra=1)

        per_block = len(records) or 1
        if divisible:
            per_block = max(1, _BLOCK_BYTES // geometry.native_bytes - 1)
        blocks = [records[i:i + per_block] for i in range(0, len(records), per_block)]
        result.n_blocks = len(blocks)
        result.estimated_seconds = estimate(result.rate, len(blocks), len(records) + len(blocks))
        if max_seconds is not None and result.estimated_seconds > max_seconds:
            return result.skip(_TIME)

        packed = [np.zeros((cells + 7) // 8, dtype=np.uint8) for _ in range(frame.shape[1])]
        for block in blocks:
            for indices, images in _isolating(draw, block):
                if images is None:
                    continue
                images = geometry.measure(images)
                for offset, index in enumerate(indices, start=1):
                    mask = changed(images[0], images[offset], tolerance)
                    packed[features[index - 1]] |= np.packbits(mask.ravel())
                    result.valid[index - 1] = True
        result.footprints = packed
    return result


def _draw_one(encoder, frame):
    try:
        return _render(encoder, frame)
    except ValueError:
        return None


class RowsResult:
    def __init__(self, available):
        self.status, self.reason = "complete", None
        self.n_available = available
        self.n_drawn, self.n_invalid = 0, 0
        self.estimated_seconds = None
        self.variable = None  # mask (height, width, channels) of cells that vary
        self.geometry = None
        self.rate = None
        self.statistics = None  # what was accumulated on the rows, or None without valid rows
        self.equal_to_joined = None  # per channel, whether S is J
        self.effective = None  # Autocorrelation of S, when some channel differs from J
        self.effective_reason = None

    def skip(self, reason):
        self.status, self.reason = "skipped", reason
        return self


def run_rows(encoder, frame, positions, *, statistics, method=None, geometry=None, rate=None,
             batch_dependent=False, max_seconds=None, out_of_time=False):
    """Draw the chosen TRAIN rows and measure them.

    ``statistics()`` gives a new accumulator with ``add(images)``, ``high``, ``low`` and
    ``joined``. Its cost is measured on a pilot and added to the estimate of the stage.
    """
    result = RowsResult(len(frame))
    result.geometry = geometry
    if out_of_time:
        return result.skip(_TIME)
    positions = [int(p) for p in positions]
    zoom = getattr(encoder, "zoom", 1)
    chosen = frame.iloc[positions]
    n = len(positions)

    def draw(indices):
        return _render(encoder, chosen.iloc[list(indices)])

    def look(pieces):
        for _, images in pieces:
            if images is not None and result.geometry is None:
                result.geometry = Geometry(images[0], zoom, method)

    everything = list(range(n))
    if result.geometry is None:  # the size of an image, before drawing several
        for position in everything:
            image = _draw_one(encoder, chosen.iloc[[position]])
            if image is not None:
                result.geometry = Geometry(image[0], zoom, method)
                break
    independent = None
    if encoder.transformer != None:
        _, independent = transform_check(encoder.transformer, chosen)
    divisible = not batch_dependent and independent is not False

    if (not divisible and result.geometry is not None
            and n * result.geometry.native_bytes > _BATCH_BYTES):
        return result.skip("batch_too_large")

    pilot = everything[:_PILOT]
    if result.geometry is not None:  # as many images as fit in a block, at least one
        pilot = everything[:max(1, min(_PILOT, _BLOCK_BYTES // result.geometry.native_bytes))]
    pieces = None
    if rate is None:
        _seconds(draw, everything[:1])  # warm-up
        rate, pieces = measure_rate(draw, everything[:1], pilot)
        look(pieces)
    result.rate = rate

    def blocks_of():
        per_block = n
        if divisible:
            geometry = result.geometry
            per_block = 1 if geometry is None else max(1, _BLOCK_BYTES // geometry.native_bytes)
        return [everything[i:i + per_block] for i in range(0, n, per_block)]

    result.estimated_seconds = estimate(rate, len(blocks_of()), n)
    if max_seconds is not None and result.estimated_seconds > max_seconds:
        return result.skip(_TIME)

    # What measuring costs, on a pilot: on large canvases it can exceed the drawing.
    if pieces is None:
        pieces = list(_isolating(draw, pilot))
        look(pieces)
    drawn = [images for _, images in pieces if images is not None]
    if drawn:
        trial = statistics()
        start = time.perf_counter()
        for images in drawn:
            trial.add(result.geometry.measure(images))
        per_image = (time.perf_counter() - start) / sum(len(images) for images in drawn)
        result.estimated_seconds += per_image * n
        if max_seconds is not None and result.estimated_seconds > max_seconds:
            return result.skip(_TIME)
    del pieces, drawn

    collected = statistics()
    blocks = blocks_of()
    kept = [] if len(blocks) == 1 else None  # one block is kept until S is known
    for block in blocks:
        for indices, images in _isolating(draw, block):
            result.n_drawn += len(indices)
            if images is None:
                result.n_invalid += len(indices)
                continue
            look([(indices, images)])
            images = result.geometry.measure(images)
            collected.add(images, indices)
            if kept is not None:
                kept.append(images)
    if collected.high is None:
        return result
    result.statistics = collected
    result.variable = collected.high != collected.low

    joined = collected.joined
    if joined is None:
        return result
    effective = joined & result.variable
    result.equal_to_joined = [
        bool(np.array_equal(effective[:, :, c], joined[:, :, c])) for c in range(joined.shape[2])
    ]
    if all(result.equal_to_joined):
        return result
    moments = Autocorrelation(effective)
    if kept is None:  # second pass over the rows: S was not known during the first one
        if max_seconds is not None and 2 * result.estimated_seconds > max_seconds:
            result.effective_reason = _TIME
            return result
        kept = (
            result.geometry.measure(images)
            for block in blocks
            for _, images in _isolating(draw, block)
            if images is not None
        )
    for images in kept:
        for chunk in float_chunks(images):
            moments.add(chunk)
    result.effective = moments
    return result
