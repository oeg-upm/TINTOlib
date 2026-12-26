"""Empirical semivariogram of synthetic images on a domain, by Manhattan lag."""

from __future__ import annotations

import numpy as np
import pandas as pd

from TINTOlib.utils.image_io import _int

from ._spatial import _EPS_FACTOR, float_chunks


def _offsets(lag):
    """One ``(dy, dx)`` for each direction of pairs at Manhattan distance ``lag``."""
    yield 0, lag
    for dy in range(1, lag + 1):
        dx = lag - dy
        yield dy, dx
        if dx:
            yield dy, -dx


def _pair_slices(dy, dx, height, width):
    """Slices of the two ends of every pair separated by ``(dy, dx)``, with ``dy >= 0``."""
    first = (slice(0, height - dy), slice(max(0, -dx), width - max(0, dx)))
    second = (slice(dy, height), slice(max(0, dx), width - max(0, -dx)))
    return first, second


class Semivariogram:
    """Semivariogram of one domain ``(H, W)`` over the images added to it, by Manhattan lag.

    Only sums per lag are kept. The work of each image grows with the pairs of the domain, not
    with the canvas. An image that does not vary on the domain, up to rounding, is counted but
    adds nothing to any sum. A result that cannot be computed in float64 is NaN.

    The reference of ``gamma_normalized`` is 1: with the values of each image permuted at
    random inside the domain, the expected value of ``gamma`` is their sample variance.
    """

    def __init__(self, mask, max_lag=6):
        height, width = mask.shape
        self.max_lag = max_lag
        self.cells = int(np.count_nonzero(mask))
        self._mask = np.flatnonzero(mask)
        self.pairs = np.zeros(max_lag, dtype=np.int64)
        self._ends = []  # (lag position, flat indices of the two ends)
        positions = np.arange(height * width).reshape(height, width)
        for lag in range(1, max_lag + 1):
            for dy, dx in _offsets(lag):
                if dy >= height or abs(dx) >= width:
                    continue
                first, second = _pair_slices(dy, dx, height, width)
                inside = mask[first] & mask[second]
                count = int(np.count_nonzero(inside))
                if count:
                    self.pairs[lag - 1] += count
                    self._ends.append(
                        (lag - 1, positions[first][inside], positions[second][inside])
                    )
        self.images = 0
        self._squares = np.zeros(max_lag)
        self._spread = 0.0
        self._differs = np.zeros(max_lag, dtype=bool)  # whether a lag saw any difference

    def add(self, chunk):
        """``chunk``: float64 images ``(n, H, W)``."""
        self.images += len(chunk)
        if self.cells < 2:
            return  # no pairs
        flat = chunk.reshape(len(chunk), -1)
        with np.errstate(over="ignore", under="ignore", invalid="ignore"):
            values = flat[:, self._mask]
            low, high = values.min(axis=1), values.max(axis=1)
            scale = np.maximum(np.abs(low), np.abs(high))
            # A constant image adds nothing, not the rounding of its mean or of its pairs.
            varies = high - low > _EPS_FACTOR * np.finfo(np.float64).eps * scale
            constant = ~varies
            for position, first, second in self._ends:
                difference = flat[:, second] - flat[:, first]
                difference[constant] = 0.0
                self._differs[position] |= bool(difference.any())
                self._squares[position] += (difference ** 2).sum()
            values = values[varies]
            self._spread += ((values - values.mean(axis=1, keepdims=True)) ** 2).sum()

    def result(self):
        """DataFrame with ``lag``, ``pairs``, ``gamma`` and ``gamma_normalized``."""
        n = self.images
        gamma = np.full(self.max_lag, np.nan)
        found = (self.pairs > 0) & (n > 0)
        with np.errstate(over="ignore", under="ignore", invalid="ignore", divide="ignore"):
            gamma[found] = self._squares[found] / (2 * self.pairs[found] * n)
            # Too large for float64, or so small that it became 0.
            gamma[~np.isfinite(gamma) | ((gamma == 0) & self._differs)] = np.nan
            sill = self._spread / ((self.cells - 1) * n) if self.cells > 1 and n else 0.0
            normalized = np.full(self.max_lag, np.nan)
            if np.isfinite(sill) and sill > 0:
                normalized = gamma / sill
                normalized[~np.isfinite(normalized)] = np.nan
        return pd.DataFrame({
            "lag": np.arange(1, self.max_lag + 1), "pairs": self.pairs, "gamma": gamma,
            "gamma_normalized": normalized,
        })


def semivariogram(images, mask, *, max_lag=6):
    """Empirical semivariogram of synthetic images on a domain, for Manhattan lags ``1 .. max_lag``.

    ``gamma(h)`` is half the mean squared difference between the pixels of the domain at
    distance ``h``, averaged over the synthetic images. ``gamma_normalized`` divides it by the same
    quantity over all pairs of the domain, so that values below 1 mean that pixels at that
    distance are more alike than two pixels taken at random.

    A sparse support leaves few pairs at each lag: always read ``pairs``.

    Parameters:
    - images: synthetic images ``(n, height, width)``, native and without zoom, of one
      channel.
    - mask: boolean array ``(height, width)``, for example ``report.supports["masks"]["S"]``.
    - max_lag: largest distance.

    A synthetic image that does not vary on the domain, up to rounding, counts in the number of
    images but adds nothing to the differences. The values inside the mask must be finite; those
    outside it do not matter. There is no memory limit here: the indices of the pairs take about
    16 bytes for each pixel of the mask and displacement, 42 of them up to lag 6.

    Returns:
    - DataFrame with ``lag``, ``pairs``, ``gamma`` and ``gamma_normalized``. Without pairs,
      ``gamma`` is NaN. The normalized value is also NaN when the domain has fewer than two
      pixels or does not vary. A value that cannot be computed in float64, because the values
      are too large or too small, is NaN, never infinite.

    Raises:
    - ValueError: if a synthetic image has NaN or infinite values inside the mask.
    """
    max_lag = _int(max_lag, "max_lag", 1)
    images, mask = np.asarray(images), np.asarray(mask)
    if images.ndim != 3 or mask.ndim != 2:
        raise ValueError(
            "images must be (n, height, width) and mask (height, width); with several channels "
            f"pass one, as images[..., 0] and mask[..., 0] (got {images.shape} and {mask.shape})"
        )
    if mask.dtype != bool:
        raise TypeError(f"mask must be a boolean array (got dtype {mask.dtype})")
    if not len(images):
        raise ValueError("images is empty")
    if images.shape[1:] != mask.shape:
        raise ValueError(
            f"synthetic images of {images.shape[1:]} pixels and a mask of {mask.shape}: the synthetic images must "
            "be drawn without zoom, or take images[:, ::zoom, ::zoom]"
        )
    found, broken = Semivariogram(mask, max_lag), 0
    for chunk in float_chunks(images[..., None]):
        plane = chunk[..., 0]
        broken += int(np.count_nonzero(~np.isfinite(plane[:, mask]).all(axis=1)))
        if not broken:
            found.add(plane)
    if broken:
        raise ValueError(
            "the values inside the mask must be finite: NaN or infinite values in "
            f"{broken} of {len(images)} synthetic images"
        )
    return found.result()
