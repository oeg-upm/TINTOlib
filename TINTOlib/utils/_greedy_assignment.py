"""Private greedy rectangular assignment for TINTOlib.

Scientific basis: Brown, Yang, Zhou and Pullan (2017), Journal of Combinatorial
Optimization 33, 551–566, doi:10.1007/s10878-015-9979-2. See also Brown et al.
(2016), doi:10.1093/bioinformatics/btv580, §2.1. The descriptor refresh rules,
integer comparison and seed streams are TINTOlib implementation decisions.

SPDX-License-Identifier: Apache-2.0
"""

import hashlib
import json
import math
import warnings
from functools import lru_cache

import numpy as np


_TINTO_E2 = "tinto-e2"
_PARAM_CENTROIDS = "param-centroids"
_PARAM_RELEVANCE = "param-relevance"
_SEED_PREFIX = b"TINTOlib.greedy/v1\0"


def _greedy_minimize(
    cost_matrix, *, random_seed=1, role=_TINTO_E2, row_order=None,
    allow_legacy_seed=False, diagnostics=None,
):
    """Minimize a finite rectangular cost by local swaps and free-column moves.

    A complete integer row_order selects diagnostic mode and bypasses the RNG.
    Production callers choose one private order using their existing seed.
    An optional private diagnostics dict receives counts after success.
    """
    values = np.asarray(cost_matrix)
    if values.ndim != 2 or values.dtype.kind not in "iuf":
        raise ValueError("Greedy assignment requires a real numeric matrix of rank two.")
    rows, columns = values.shape
    if rows > columns:
        raise ValueError(f"CAPACITY_EXCEEDED: {rows} rows exceed {columns} columns.")
    with np.errstate(over="ignore", invalid="ignore"):
        costs = np.asarray(values, dtype=np.float64, order="C")
    if not np.isfinite(costs).all():
        raise ValueError("Greedy assignment requires finite float64 costs.")

    if row_order is not None:
        order = np.asarray(row_order)
        if (
            order.shape != (rows,)
            or order.dtype.kind not in "iu"
            or np.any(order < 0)
            or np.any(order >= rows)
            or np.unique(order).size != rows
        ):
            raise ValueError("Greedy row_order must be a complete integer row permutation.")
        order = np.asarray(order, dtype=np.int64, order="C")
    if rows == 0:
        if diagnostics is not None:
            diagnostics.update(moves=0, full_refreshes=0, numeric_path="empty")
        return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64)

    initialize, improve_int64 = _numba_kernels()
    if row_order is None:
        stream = _private_stream(random_seed, role, allow_legacy_seed)
        order = np.asarray(stream.permutation(rows), dtype=np.int64)

    assignment, free = initialize(costs, order)
    scaled = _integer_lattice(costs)
    if scaled is None:
        moves, full_refreshes = _improve(_ExactCosts(costs), assignment, free)
        numeric_path = "python-dyadic"
    else:
        moves, full_refreshes = improve_int64(scaled, assignment, free)
        numeric_path = "numba-int64"
    if (
        np.any(assignment < 0)
        or np.any(assignment >= columns)
        or np.unique(assignment).size != rows
    ):
        raise RuntimeError("Greedy assignment produced invalid column indices.")
    if diagnostics is not None:
        diagnostics.update(moves=moves, full_refreshes=full_refreshes, numeric_path=numeric_path)
    return np.arange(rows, dtype=np.int64), assignment


def _private_stream(seed, role, allow_legacy_seed):
    if role not in (_TINTO_E2, _PARAM_CENTROIDS, _PARAM_RELEVANCE):
        raise ValueError("Unknown private greedy seed role.")
    if isinstance(seed, (int, np.integer)):
        kind = b"int"
        payload = _decimal_seed(seed)
    elif isinstance(seed, np.random.RandomState):
        kind = b"randomstate"
        payload = json.dumps(
            _rng_state_tree(seed.get_state(legacy=False)),
            ensure_ascii=True,
            sort_keys=True,
            separators=(",", ":"),
        ).encode("ascii")
    elif seed is None:
        return np.random.Generator(np.random.PCG64(np.random.SeedSequence()))
    elif allow_legacy_seed:
        warnings.warn(
            f"Fotomics greedy random_seed has unsupported type {type(seed).__name__}; "
            "using private entropy for compatibility. The greedy layout is not reproducible.",
            UserWarning,
            stacklevel=3,
        )
        return np.random.Generator(np.random.PCG64(np.random.SeedSequence()))
    else:
        raise TypeError("Greedy random_seed requires an integer, RandomState or None.")

    digest = hashlib.sha256(
        _SEED_PREFIX + role.encode("ascii") + b"\0" + kind + b"\0" + payload
    ).digest()
    words = [int.from_bytes(digest[i : i + 4], "little") for i in range(0, 32, 4)]
    return np.random.Generator(np.random.PCG64(np.random.SeedSequence(words)))


def _decimal_seed(seed):
    value = int(seed)
    try:
        return str(value).encode("ascii")
    except ValueError:
        # Some Python versions cap decimal conversion of large integers.
        remaining = abs(value)
        chunks = []
        while remaining >= 1_000_000_000:
            remaining, chunk = divmod(remaining, 1_000_000_000)
            chunks.append(f"{chunk:09d}")
        sign = "-" if value < 0 else ""
        return (sign + str(remaining) + "".join(reversed(chunks))).encode("ascii")


def _rng_state_tree(value):
    """Encode the built-in bit generator state without drawing from it."""
    if isinstance(value, dict):
        return {key: _rng_state_tree(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_rng_state_tree(item) for item in value]
    if isinstance(value, np.ndarray):
        array = np.asarray(value, dtype=value.dtype.newbyteorder("<"), order="C")
        return {"dtype": array.dtype.str, "shape": array.shape, "data": array.tobytes().hex()}
    if isinstance(value, (float, np.floating)):
        return {"floathex": float(value).hex()}
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, str) or value is None:
        return value
    raise TypeError("Unsupported RandomState snapshot for greedy assignment.")


def _integer_lattice(costs):
    """Return exact costs in a common power-of-two unit, if int64 suffices."""
    largest = max(abs(float(costs.min())), abs(float(costs.max())))
    shift = 60 - math.frexp(largest)[1] if largest else 0
    scaled = np.empty(costs.shape, dtype=np.int64)
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        for i, row in enumerate(costs):
            values = np.ldexp(row, shift)
            if np.any(np.abs(values) > (1 << 60)) or not np.isfinite(values).all():
                return None
            integers = values.astype(np.int64)
            if not np.array_equal(integers.astype(np.float64), values):
                return None
            if not np.array_equal(np.ldexp(values, -shift), row):
                return None
            scaled[i] = integers
    return scaled


class _ExactCosts:
    """Integer view, computed on demand in units of the least subnormal."""

    def __init__(self, costs):
        self._costs = costs

    def __getitem__(self, key):
        numerator, denominator = float(self._costs[key]).as_integer_ratio()
        return numerator << (1075 - denominator.bit_length())


def _initial_assignment(costs, order):
    rows, columns = costs.shape
    assignment = np.empty(rows, dtype=np.int64)
    free = np.ones(columns, dtype=np.bool_)
    for row in order:
        best = -1
        for column in range(columns):
            if free[column] and (best < 0 or costs[row, column] < costs[row, best]):
                best = column
        if best < 0:
            raise RuntimeError("Greedy initialization ran out of free columns.")
        assignment[row] = best
        free[best] = False
    return assignment, free


def _swap_gain(costs, assignment, row, partner):
    first = assignment[row]
    second = assignment[partner]
    return (costs[row, first] - costs[row, second]) + (
        costs[partner, second] - costs[partner, first]
    )


def _hole_gain(costs, assignment, row, column):
    return costs[row, assignment[row]] - costs[row, column]


def _best_swap(costs, assignment, row):
    partner, best = -1, 0
    for other in range(row + 1, len(assignment)):
        gain = _swap_gain(costs, assignment, row, other)
        if gain > best:
            partner, best = other, gain
    return partner, best


def _best_hole(costs, assignment, free, row):
    column, best = -1, 0
    for slot in range(len(free)):
        if free[slot]:
            gain = _hole_gain(costs, assignment, row, slot)
            if gain > best:
                column, best = slot, gain
    return column, best


def _refresh_all(costs, assignment, free, swaps, swap_gains, holes, hole_gains):
    for row in range(len(assignment)):
        swaps[row], swap_gains[row] = _best_swap(costs, assignment, row)
        holes[row], hole_gains[row] = _best_hole(costs, assignment, free, row)


def _refresh_after_move(
    costs, assignment, free, swaps, swap_gains, holes, hole_gains,
    first, second, occupied, released,
):
    for row in range(len(assignment)):
        moved = row == first or row == second
        if moved or swaps[row] == first or (second >= 0 and swaps[row] == second):
            swaps[row], swap_gains[row] = _best_swap(costs, assignment, row)
        else:
            for partner in (first, second):
                if partner > row:
                    gain = _swap_gain(costs, assignment, row, partner)
                    best = swap_gains[row]
                    if gain > best or (gain == best and gain > 0 and partner < swaps[row]):
                        swaps[row], swap_gains[row] = partner, gain

        if moved or (occupied >= 0 and holes[row] == occupied):
            holes[row], hole_gains[row] = _best_hole(costs, assignment, free, row)
        elif released >= 0:
            gain = _hole_gain(costs, assignment, row, released)
            best = hole_gains[row]
            if gain > best or (gain == best and gain > 0 and released < holes[row]):
                holes[row], hole_gains[row] = released, gain


def _best_row(gains):
    row, best = -1, 0
    for i, gain in enumerate(gains):
        if gain > best:
            row, best = i, gain
    return row, best


def _improve(costs, assignment, free):
    rows = len(assignment)
    swaps = np.empty(rows, dtype=np.int64)
    holes = np.empty(rows, dtype=np.int64)
    # Lists hold arbitrary-precision integers in the exact precision path.
    swap_gains = [0] * rows
    hole_gains = [0] * rows
    _refresh_all(costs, assignment, free, swaps, swap_gains, holes, hole_gains)
    complete = True
    moves = 0
    full_refreshes = 1

    while True:
        swap_row, swap_gain = _best_row(swap_gains)
        hole_row, hole_gain = _best_row(hole_gains)
        if swap_row < 0 and hole_row < 0 and complete:
            return moves, full_refreshes

        second = occupied = released = -1
        use_hole = hole_row >= 0 and hole_gain >= swap_gain
        if use_hole:
            row = hole_row
            occupied = holes[row]
            current = (
                0 <= occupied < len(free)
                and free[occupied]
                and _hole_gain(costs, assignment, row, occupied) == hole_gain
            )
        elif swap_row >= 0:
            row = swap_row
            second = swaps[row]
            current = (
                row < second < rows
                and _swap_gain(costs, assignment, row, second) == swap_gain
            )
        else:
            row = -1
            current = False

        if not current:
            if complete:
                raise RuntimeError("Fresh greedy assignment descriptor is inconsistent.")
            _refresh_all(costs, assignment, free, swaps, swap_gains, holes, hole_gains)
            full_refreshes += 1
            complete = True
            continue

        if use_hole:
            released = assignment[row]
            assignment[row] = occupied
            free[released] = True
            free[occupied] = False
        else:
            assignment[row], assignment[second] = assignment[second], assignment[row]

        moves += 1
        _refresh_after_move(
            costs, assignment, free, swaps, swap_gains, holes, hole_gains,
            row, second, occupied, released,
        )
        complete = False


@lru_cache(maxsize=1)
def _numba_kernels():
    try:
        from numba import njit
        from numba.extending import register_jitable
    except ImportError as exc:
        raise ImportError(
            "The greedy assignment algorithm requires optional dependencies. "
            "Install them with: pip install 'TINTOlib[greedy]'"
        ) from exc

    for helper in (
        _swap_gain, _hole_gain, _best_swap, _best_hole, _refresh_all,
        _refresh_after_move, _best_row,
    ):
        register_jitable(helper)
    return njit(fastmath=False)(_initial_assignment), njit(fastmath=False)(_improve)
