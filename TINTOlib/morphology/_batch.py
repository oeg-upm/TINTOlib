"""Whether the native image of a row changes with the rows drawn with it.

It is a check on a few TRAIN rows, not a proof: it describes what was observed. What the
configuration says about it is in ``contract["batch_dependent"]``. The audits compare two
synthetic images with the same rule, :func:`equal_up_to_rounding`.
"""

from __future__ import annotations

import numpy as np

from . import _probe

_ALONE = 8
_BATCH = 64
_RELATIVE = 1e-6
_FLOOR = 1e-12  # of the largest value of the two images, so that 0 and 1e-17 are not a change
_NO_ROOM = "two_images_do_not_fit"


def equal_up_to_rounding(first, second):
    """Whether two native images of one row are equal but for rounding, pixel by pixel.

    Every pixel must hold ``|a - b| <= 1e-6 * max(|a|, |b|) + floor * largest``, where
    ``largest`` is the largest absolute value of the two images and ``floor`` is 1e-12, or
    ``64 * eps`` of their dtype if it is a float one and that is more.
    """
    floor = _FLOOR
    for image in (first, second):
        if image.dtype.kind == "f":
            floor = max(floor, 64 * float(np.finfo(image.dtype).eps))
    a, b = first.astype(np.float64), second.astype(np.float64)
    size = np.maximum(np.abs(a), np.abs(b))
    allowed = _RELATIVE * size + floor * float(size.max())
    return bool(np.all((a == b) | (np.abs(a - b) <= allowed)))


def spread(n, k):
    """``k`` positions out of ``n``, evenly spread, in order (all of them if ``k >= n``)."""
    if k >= n:
        return list(range(n))
    if k < 2:
        return [0] * k
    return [int(round(i * (n - 1) / (k - 1))) for i in range(k)]


def batch_rows(geometry):
    """Rows of the batch: up to ``_BATCH``, as many native images as fit in a block."""
    if geometry is None:  # no image could be drawn: nothing large to reserve
        return 2 * _ALONE
    return min(_BATCH, _probe._BLOCK_BYTES // geometry.native_bytes)


def run_batch(encoder, frame, positions, *, contract_dependent, geometry=None, rate=None,
              max_seconds=None, out_of_time=False):
    """Draw a few rows alone and inside a batch, and compare the native images.

    ``positions``: the TRAIN rows selected for the report. The batch has at most 64 of them
    and at most as many native images as fit in a block, from ``geometry``; without it, 16. At
    most 8 of them are also drawn alone. When two images do not fit, the check is skipped.
    ``rate``: the one already measured by the rows or the probe; without it, it is measured
    here with a warm-up and a pilot.
    """
    found = {
        "status": "complete", "reason": None, "contract_dependent": bool(contract_dependent),
        "result": None, "n_rows": None, "batch_size": None, "n_identical": None,
        "max_abs_difference": None, "estimated_seconds": None,
    }

    def skip(reason):
        found.update(status="skipped", reason=reason)
        return found

    if out_of_time:
        return skip(_probe._TIME)
    positions = [int(p) for p in positions]
    fitting = batch_rows(geometry)
    if fitting < 2:
        return skip(_NO_ROOM)
    chosen = spread(len(positions), min(_ALONE, fitting, len(positions)))
    # The batch holds the chosen rows and, around them, others of the selection, in its order.
    others = [i for i in range(len(positions)) if i not in set(chosen)]
    room = min(fitting, len(positions)) - len(chosen)
    members = sorted(chosen + [others[i] for i in spread(len(others), room)]) if room else chosen

    def draw(indices):
        return _probe._render(encoder, frame.iloc[[positions[i] for i in indices]])

    with _probe._quiet():
        if rate is None:
            _probe._seconds(draw, chosen[:1])  # warm-up
            rate, _ = _probe.measure_rate(draw, chosen[:1], members[:_probe._PILOT])
        found["estimated_seconds"] = _probe.estimate(
            rate, len(chosen) + 1, len(chosen) + len(members)
        )
        if max_seconds is not None and found["estimated_seconds"] > max_seconds:
            return skip(_probe._TIME)

        alone = {}
        for index in chosen:
            try:
                alone[index] = draw([index])[0]
            except ValueError:
                continue
        if len(alone) < 2:
            return skip("not_enough_valid_rows")
        batch = members
        try:
            together = draw(batch)
        except ValueError:
            batch = list(alone)
            try:
                together = draw(batch)
            except ValueError:
                return skip("batch_not_drawable")

    place = {index: offset for offset, index in enumerate(batch)}
    identical, difference, rounding = 0, 0.0, True
    for index, image in alone.items():
        other = together[place[index]]
        if np.array_equal(image, other):
            identical += 1
        largest = float(np.max(np.abs(image.astype(np.float64) - other.astype(np.float64))))
        rounding = rounding and equal_up_to_rounding(image, other)
        difference = max(difference, largest)
    if identical == len(alone):
        result = "identical"
    elif rounding:
        result = "rounding_differences"
    else:
        result = "different"
    found.update(
        result=result, n_rows=len(alone), batch_size=len(batch), n_identical=identical,
        max_abs_difference=difference,
    )
    return found
