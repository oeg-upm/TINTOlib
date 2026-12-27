"""Moran's I and Geary's C of each image and channel, with Rook-4 binary weights on a domain."""

from __future__ import annotations

import numpy as np

_FLOAT_BYTES = 64 * 1024 ** 2  # float64 images converted at a time
_EPS_FACTOR = 64
_SAFE_SCALE = (1e-100, 1e100)  # outside, squares and products leave the range of float64


def float_chunks(images):
    """``(n, H, W, C)`` in float64 pieces of at most ``_FLOAT_BYTES``, and at least one image."""
    size = int(np.prod(images.shape[1:])) * np.dtype(np.float64).itemsize
    step = max(1, _FLOAT_BYTES // size)
    for first in range(0, len(images), step):
        yield images[first:first + step].astype(np.float64)


class Autocorrelation:
    """Values of one domain ``(H, W, C)`` over the images added to it.

    With ``E`` undirected Rook-4 edges between cells of the domain, ``n`` cells and ``m`` the
    mean of an image on them:

    ``I = (n / E) * sum_edges (a - m)(b - m) / sum (x - m)^2``

    ``C = ((n - 1) / (2 E)) * sum_edges (a - b)^2 / sum (x - m)^2``

    An image whose range on the domain is not above ``64 * eps * max(abs)`` has no value and is
    only counted. Both values do not depend on the scale, so an image whose largest absolute
    value on the domain is outside ``[1e-100, 1e100]`` is divided by it first. A value that is
    still not finite is only counted too. Only one number per image and channel is kept.
    """

    def __init__(self, domain):
        self.domain = domain
        channels = domain.shape[2]
        self.images = 0
        self._constant = [0] * channels
        self._moran = [[] for _ in range(channels)]
        self._geary = [[] for _ in range(channels)]

    def add(self, chunk):
        """``chunk``: float64 images ``(n, H, W, C)``."""
        self.images += len(chunk)
        for channel in range(self.domain.shape[2]):
            mask = self.domain[:, :, channel]
            right = mask[:, :-1] & mask[:, 1:]
            down = mask[:-1] & mask[1:]
            edges = int(np.count_nonzero(right)) + int(np.count_nonzero(down))
            if not edges:
                continue
            with np.errstate(over="ignore", under="ignore", invalid="ignore", divide="ignore"):
                self._add_channel(chunk[..., channel], mask, right, down, edges, channel)

    def _add_channel(self, plane, mask, right, down, edges, channel):
        values = plane[:, mask]
        low, high = values.min(axis=1), values.max(axis=1)
        scale = np.maximum(np.abs(low), np.abs(high))
        extreme = (scale > _SAFE_SCALE[1]) | ((scale < _SAFE_SCALE[0]) & (scale > 0))
        if extreme.any():  # the other images keep their bits
            plane = plane.copy()
            plane[extreme] /= scale[extreme][:, None, None]
            values = plane[:, mask]
            low, high = values.min(axis=1), values.max(axis=1)
            scale = np.maximum(np.abs(low), np.abs(high))
        varies = high - low > _EPS_FACTOR * np.finfo(np.float64).eps * scale
        self._constant[channel] += int(np.count_nonzero(~varies & np.isfinite(low + high)))
        if not varies.any():
            return
        plane, values = plane[varies], values[varies]
        mean = values.mean(axis=1)
        spread = ((values - mean[:, None]) ** 2).sum(axis=1)
        centred = plane - mean[:, None, None]
        products = (
            (centred[:, :, :-1] * centred[:, :, 1:])[:, right].sum(axis=1)
            + (centred[:, :-1] * centred[:, 1:])[:, down].sum(axis=1)
        )
        squares = (
            ((plane[:, :, 1:] - plane[:, :, :-1]) ** 2)[:, right].sum(axis=1)
            + ((plane[:, 1:] - plane[:, :-1]) ** 2)[:, down].sum(axis=1)
        )
        n = values.shape[1]
        moran = n / edges * products / spread
        geary = (n - 1) / (2 * edges) * squares / spread
        finite = np.isfinite(moran) & np.isfinite(geary)
        if finite.any():
            self._moran[channel].append(moran[finite])
            self._geary[channel].append(geary[finite])

    def result(self, channel):
        """Means and standard deviations (``ddof=0``) over the images that have a value.

        Call it only for a channel whose domain has edges.
        """
        found = {
            "moran_mean": None, "moran_std": None, "geary_mean": None, "geary_std": None,
            "images": self.images, "undefined_images": self.images,
            "constant_images": self._constant[channel],
        }
        if self._moran[channel]:
            moran = np.concatenate(self._moran[channel])
            geary = np.concatenate(self._geary[channel])
            found.update(
                moran_mean=float(moran.mean()), moran_std=float(moran.std()),
                geary_mean=float(geary.mean()), geary_std=float(geary.std()),
                undefined_images=self.images - len(moran),
            )
        return found
