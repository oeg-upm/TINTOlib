"""Synthetic tests proposed for the native greedy solver, separate from ASG validation."""

import hashlib
import importlib.util
import json
import struct
import random
import sys
import unittest
import warnings
from contextlib import ExitStack, contextmanager
from fractions import Fraction
from unittest.mock import Mock, patch

import numpy as np

from TINTOlib.utils import _greedy_assignment as greedy


@contextmanager
def _block_asg_import():
    name = "asymmetric_greedy_search"
    missing = object()
    previous = sys.modules.get(name, missing)
    sys.modules[name] = None
    try:
        yield
    finally:
        if previous is missing:
            sys.modules.pop(name, None)
        else:
            sys.modules[name] = previous


def assignment_cost(cost, columns):
    return sum(
        Fraction.from_float(float(cost[row, column]))
        for row, column in enumerate(columns)
    )


def assert_random_state_equal(before, after):
    np.testing.assert_array_equal(before[1], after[1])
    if before[0] != after[0] or before[2:] != after[2:]:
        raise AssertionError("RandomState changed")


class GreedyBoundaryTests(unittest.TestCase):
    def test_empty_never_loads_backend_or_rng(self):
        with patch.object(greedy, "_numba_kernels") as backend, patch.object(
            greedy, "_private_stream"
        ) as stream:
            for shape in ((0, 0), (0, 4)):
                with self.subTest(shape=shape):
                    diagnostics = {}
                    rows, columns = greedy._greedy_minimize(np.empty(shape), diagnostics=diagnostics)
                    self.assertEqual(diagnostics, dict(moves=0, full_refreshes=0, numeric_path="empty"))
                    for indices in (rows, columns):
                        self.assertEqual(indices.shape, (0,))
                        self.assertEqual(indices.dtype, np.dtype("int64"))
            backend.assert_not_called()
            stream.assert_not_called()

    def test_malformed_and_over_capacity_inputs_fail_before_backend(self):
        bad = (
            np.array([3.0]), np.zeros((1, 2, 1)), np.array([[True]]),
            np.array([[1]], dtype=object), np.array([[1j]]),
            np.array([[np.inf]]), np.array([[np.nan]]),
        )
        with patch.object(greedy, "_numba_kernels") as backend:
            for cost in bad:
                with self.subTest(shape=cost.shape, dtype=cost.dtype):
                    with self.assertRaises(ValueError):
                        greedy._greedy_minimize(cost)
            for shape in ((3, 2), (1, 0)):
                with self.assertRaisesRegex(ValueError, "CAPACITY_EXCEEDED"):
                    greedy._greedy_minimize(np.zeros(shape))
            backend.assert_not_called()

    def test_diagnostic_order_validates_completeness_and_integer_dtype(self):
        cost = np.zeros((2, 3))
        bad_orders = ([0], [1, 1], [1, 2], [-1, 1], [0.0, 1.0],
                      [False, True], [[0, 1]], np.array([0, 2**64 - 1], dtype=np.uint64))
        with patch.object(greedy, "_numba_kernels") as backend:
            for order in bad_orders:
                with self.subTest(order=order):
                    with self.assertRaisesRegex(ValueError, "row_order"):
                        greedy._greedy_minimize(cost, row_order=order)
            backend.assert_not_called()

    def test_numba_absence_is_lazy_and_has_chained_help(self):
        base_without_numba = importlib.util.find_spec("numba") is None
        with ExitStack() as stack:
            if base_without_numba:
                self.assertNotIn("numba", sys.modules)
            else:
                stack.enter_context(
                    patch.object(greedy, "_numba_kernels", greedy._numba_kernels.__wrapped__)
                )
                stack.enter_context(patch.dict(sys.modules, {"numba": None}))
            stream = stack.enter_context(patch.object(greedy, "_private_stream"))
            with self.assertRaisesRegex(ImportError, r"TINTOlib\[greedy\]") as caught:
                greedy._greedy_minimize([[7]])
            self.assertIsInstance(caught.exception.__cause__, ImportError)
            stream.assert_not_called()
        if base_without_numba:
            self.assertNotIn("numba", sys.modules)

    def test_seed_and_roles_are_repeatable_without_advancing_randomstate(self):
        local = np.random.RandomState(42)
        before = local.get_state()
        global_before = np.random.get_state()
        python_before = random.getstate()
        values = (
            17, -42, 2**80 + 17, np.int64(17), local, None,
        )
        roles = (greedy._TINTO_E2, greedy._PARAM_CENTROIDS, greedy._PARAM_RELEVANCE)
        for seed in values:
            for role in roles:
                with self.subTest(seed=seed, role=role):
                    first = greedy._private_stream(seed, role, False).permutation(12)
                    np.testing.assert_array_equal(np.sort(first), np.arange(12))
                    if seed is not None:
                        second = greedy._private_stream(seed, role, False).permutation(12)
                        np.testing.assert_array_equal(first, second)
        for role in roles:
            digest = hashlib.sha256(
                b"TINTOlib.greedy/v1\0" + role.encode("ascii") + b"\0int\0" + b"17"
            ).digest()
            words = [int.from_bytes(digest[i : i + 4], "little") for i in range(0, 32, 4)]
            with patch.object(np.random, "SeedSequence", wraps=np.random.SeedSequence) as sequence:
                greedy._private_stream(17, role, False)
            sequence.assert_called_once_with(words)
        assert_random_state_equal(before, local.get_state())
        assert_random_state_equal(global_before, np.random.get_state())
        self.assertEqual(python_before, random.getstate())

    def test_large_integer_seed_is_decimal_and_is_not_truncated(self):
        positive = 10**5000 + 1
        self.assertEqual(greedy._decimal_seed(positive), b"1" + b"0" * 4999 + b"1")
        self.assertEqual(greedy._decimal_seed(-positive), b"-1" + b"0" * 4999 + b"1")

    def test_undocumented_seed_is_allowed_only_by_explicit_legacy_binding(self):
        invalid_seed = object()
        with self.assertRaisesRegex(TypeError, "random_seed"):
            greedy._private_stream(invalid_seed, greedy._PARAM_RELEVANCE, False)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            stream = greedy._private_stream(invalid_seed, greedy._PARAM_RELEVANCE, True)
        np.testing.assert_array_equal(np.sort(stream.permutation(12)), np.arange(12))


    def test_fotomics_inherited_seed_compatibility_and_warning_scope(self):
        from TINTOlib.deepInsight import DeepInsight
        from TINTOlib.fotomics import Fotomics

        class DerivedFotomics(Fotomics):
            pass

        class UnsupportedSeed:
            def __repr__(self):
                raise AssertionError("A seed repr must not be evaluated.")

        seed = UnsupportedSeed()
        for cls, allow in ((DeepInsight, False), (Fotomics, True), (DerivedFotomics, True)):
            with self.subTest(cls=cls):
                model = object.__new__(cls)
                model._random_seed = seed
                assigner = Mock()
                model._bind_native_greedy_seed(assigner)
                assigner._bind_greedy_seed.assert_called_once_with(seed, allow_legacy_seed=allow)
                self.assertIs(model._random_seed, seed)

        # Only the reference Python bodies are used by this test double.
        kernels = (greedy._initial_assignment, greedy._improve)
        role = greedy._PARAM_CENTROIDS
        with patch.object(greedy, "_numba_kernels", return_value=kernels):
            with warnings.catch_warnings(record=True) as events:
                warnings.simplefilter("always")
                greedy._greedy_minimize(np.empty((0, 1)), random_seed=seed, role=role, allow_legacy_seed=True)
                greedy._greedy_minimize([[7]], random_seed=seed, role=role, row_order=[0], allow_legacy_seed=True)
                for documented in (None, 17, np.int64(17), np.random.RandomState(42)):
                    greedy._private_stream(documented, role, True)
                with self.assertRaises(TypeError):
                    greedy._private_stream(seed, role, False)
            self.assertEqual(events, [])

            with warnings.catch_warnings(record=True) as events:
                warnings.simplefilter("always")
                _, columns = greedy._greedy_minimize([[7]], random_seed=seed, role=role, allow_legacy_seed=True)
            np.testing.assert_array_equal(columns, [0])
            self.assertEqual(len(events), 1)
            self.assertIs(events[0].category, UserWarning)
            self.assertIn("UnsupportedSeed", str(events[0].message))
            self.assertIn("not reproducible", str(events[0].message))


@unittest.skipUnless(importlib.util.find_spec("numba") is not None, "requires the greedy extra")
class GreedySolverTests(unittest.TestCase):
    def assert_local_minimum(self, cost, columns):
        actual = assignment_cost(cost, columns)
        occupied = set(columns.tolist())
        for row in range(len(columns)):
            for partner in range(row + 1, len(columns)):
                trial = columns.copy()
                trial[row], trial[partner] = columns[partner], columns[row]
                self.assertGreaterEqual(assignment_cost(cost, trial), actual)
            for hole in range(cost.shape[1]):
                if hole not in occupied:
                    trial = columns.copy()
                    trial[row] = hole
                    self.assertGreaterEqual(assignment_cost(cost, trial), actual)
        return actual

    def solve_diagnostic(self, cost, *, diagnostics=None):
        before = cost.tobytes()
        with (
            patch.object(greedy, "_private_stream", side_effect=AssertionError("diagnostic RNG")),
            _block_asg_import(),
        ):
            rows, columns = greedy._greedy_minimize(cost, row_order=np.arange(len(cost)), diagnostics=diagnostics)
        np.testing.assert_array_equal(rows, np.arange(len(cost)))
        self.assertEqual(columns.shape, (len(cost),))
        for indices in (rows, columns):
            self.assertEqual(indices.dtype, np.dtype("int64"))
        self.assertEqual(len(set(columns.tolist())), len(cost))
        self.assertTrue(np.all((columns >= 0) & (columns < cost.shape[1])))
        self.assertEqual(cost.tobytes(), before)
        return columns

    def test_swap_and_free_column_move_in_the_same_search(self):
        cost = np.array([[0, 5, 2], [0, 9, 10]], dtype=np.float64)
        cost.setflags(write=False)
        columns = self.solve_diagnostic(cost)
        np.testing.assert_array_equal(columns, [2, 0])
        self.assertEqual(self.assert_local_minimum(cost, columns), 2)

    def test_local_minimum_need_not_be_global(self):
        cost = np.array([[0, 3, 3], [0, 2, 9], [9, 0, 2]], dtype=np.float64)
        columns = self.solve_diagnostic(cost)
        np.testing.assert_array_equal(columns, [0, 1, 2])
        self.assertEqual(self.assert_local_minimum(cost, columns), 4)
        self.assertEqual(assignment_cost(cost, [2, 0, 1]), 3)

    def test_exact_ties_and_a_non_identity_diagnostic_order(self):
        cost = np.zeros((3, 4))
        np.testing.assert_array_equal(self.solve_diagnostic(cost), [0, 1, 2])
        rows, columns = greedy._greedy_minimize(cost, row_order=[2, 0, 1])
        np.testing.assert_array_equal(rows, [0, 1, 2])
        np.testing.assert_array_equal(columns, [1, 2, 0])

    def _improve_from(self, improve, cost, start, columns):
        assignment = np.array(start, dtype=np.int64, copy=True)
        free = np.ones(columns, dtype=np.bool_)
        free[assignment] = False
        counts = improve(cost, assignment, free)
        self.assertEqual(len(set(assignment.tolist())), len(start))
        self.assertTrue(np.all((assignment >= 0) & (assignment < columns)))
        expected_free = np.ones(columns, dtype=np.bool_)
        expected_free[assignment] = False
        np.testing.assert_array_equal(free, expected_free)
        return assignment, counts

    def _both_improvements(self, cost, start):
        lattice = greedy._integer_lattice(cost)
        self.assertIsNotNone(lattice)
        yield self._improve_from(greedy._improve, greedy._ExactCosts(cost), start, cost.shape[1])
        yield self._improve_from(greedy._numba_kernels()[1], lattice, start, cost.shape[1])

    def test_equal_positive_move_gain_prefers_a_hole(self):
        cost = np.array([[0, 3, 1], [0, 1, 9]], dtype=np.float64)
        start = [1, 0]
        starting_cost = assignment_cost(cost, start)
        self.assertEqual(starting_cost - assignment_cost(cost, [0, 1]), 2)
        self.assertEqual(starting_cost - assignment_cost(cost, [2, 0]), 2)
        for columns, counts in self._both_improvements(cost, start):
            np.testing.assert_array_equal(columns, [2, 0])
            self.assertEqual(counts, (1, 2))

    def test_positive_ties_inside_each_move_type(self):
        cases = (
            ([[2, 0, 0], [0, 0, 1], [0, 1, 0]], [0, 1, 2], [1, 0, 2], [2, 1, 0], 2),
            ([[1, 0, 0]], [0], [1], [2], 1),
            ([[1, 9, 0], [9, 1, 0]], [0, 1], [2, 1], [0, 2], 1),
        )
        for values, start, first, second, gain in cases:
            with self.subTest(values=values):
                cost = np.array(values, dtype=np.float64)
                before = assignment_cost(cost, start)
                self.assertEqual(before - assignment_cost(cost, first), gain)
                self.assertEqual(before - assignment_cost(cost, second), gain)
                for columns, _ in self._both_improvements(cost, start):
                    np.testing.assert_array_equal(columns, first)
                    self.assert_local_minimum(cost, columns)

    def test_local_updates_match_fraction_full_refresh_oracle(self):
        shapes = ((2, 3), (3, 3), (3, 5), (4, 6), (5, 7), (6, 9))
        improve_numba = greedy._numba_kernels()[1]

        def initial(cost, order):
            free = set(range(cost.shape[1]))
            mapping = [-1] * cost.shape[0]
            for i in order:
                column = min(free, key=lambda j: (Fraction.from_float(float(cost[i, j])), j))
                mapping[i] = column
                free.remove(column)
            return mapping

        def reference(cost, start):
            current = tuple(start)
            moves = 0
            while True:
                objective = assignment_cost(cost, current)
                candidates = []
                for i in range(len(current)):
                    for column in range(cost.shape[1]):
                        if column not in current:
                            trial = list(current)
                            trial[i] = column
                            candidates.append((assignment_cost(cost, trial), 0, i, column, tuple(trial)))
                    for j in range(i + 1, len(current)):
                        trial = list(current)
                        trial[i], trial[j] = trial[j], trial[i]
                        candidates.append((assignment_cost(cost, trial), 1, i, j, tuple(trial)))
                best = min(candidates, default=None)
                if best is None or best[0] >= objective:
                    return current, moves
                current = best[-1]
                moves += 1

        for case, (rows, columns) in enumerate(shapes, 1):
            values = [
                [((i + 1) * (j + 2) + (i + j + case) % 3 + case * i * j) % 4 for j in range(columns)]
                for i in range(rows)
            ]
            cost = np.array(values, dtype=np.float64)
            lattice = greedy._integer_lattice(cost)
            self.assertIsNotNone(lattice)
            for order in (range(rows), range(rows - 1, -1, -1)):
                with self.subTest(case=case, order=tuple(order)):
                    start = initial(cost, order)
                    expected, expected_moves = reference(cost, start)
                    # These costs and all scaled differences fit in int64.
                    for improve, numeric_cost in (
                        (greedy._improve, greedy._ExactCosts(cost)),
                        (greedy._improve, lattice),
                        (improve_numba, lattice),
                    ):
                        columns_out, counts = self._improve_from(improve, numeric_cost, start, columns)
                        np.testing.assert_array_equal(columns_out, expected)
                        self.assertEqual(counts[0], expected_moves)
                        self.assertEqual(counts[1], 2 if expected_moves else 1)

    def test_positive_gain_lost_by_naive_float_cancellation(self):
        linear = np.array([[1e16, 0, 2e16], [1e16, 1, 2e16]], dtype=np.float64)
        exact = np.array([[1e16, 0, 3e16], [1e16, 1, 3e16], [3e16, 3e16, 0.1]], dtype=np.float64)
        for cost, start, expected in ((linear, [0, 1], [1, 0]), (exact, [0, 1, 2], [1, 0, 2])):
            with self.subTest(shape=cost.shape):
                naive = (float(cost[0, 0]) - float(cost[0, 1])) + (float(cost[1, 1]) - float(cost[1, 0]))
                self.assertEqual(naive, 0.0)
                self.assertEqual(assignment_cost(cost, start) - assignment_cost(cost, expected), 1)
                lattice = greedy._integer_lattice(cost)
                if cost is linear:
                    self.assertIsNotNone(lattice)
                    improve, numeric_cost = greedy._numba_kernels()[1], lattice
                else:
                    self.assertIsNone(lattice)
                    improve, numeric_cost = greedy._improve, greedy._ExactCosts(cost)
                found, counts = self._improve_from(improve, numeric_cost, start, cost.shape[1])
                np.testing.assert_array_equal(found, expected)
                self.assertEqual(counts, (1, 2))

    def test_seed_encoding_determines_order_and_mapping(self):
        mt = np.random.RandomState(42)
        legacy_state = mt.get_state()
        algorithm, key, position, cached, gaussian = legacy_state
        key_payload = struct.pack("<" + "I" * len(key), *(int(word) for word in key)).hex()
        snapshot = {
            "bit_generator": algorithm,
            "state": {"key": {"data": key_payload, "dtype": "<u4", "shape": [len(key)]}, "pos": position},
            "has_gauss": cached,
            "gauss": {"floathex": float(gaussian).hex()},
        }
        snapshot_payload = json.dumps(snapshot, sort_keys=True, ensure_ascii=True, separators=(",", ":")).encode("ascii")
        seeds = (
            (17, b"int", b"17"),
            (-42, b"int", b"-42"),
            (np.int64(17), b"int", b"17"),
            (mt, b"randomstate", snapshot_payload),
        )
        cost = np.zeros((3, 4))
        for role in ("tinto-e2", "param-centroids", "param-relevance"):
            for seed, tag, payload in seeds:
                with self.subTest(role=role, seed=seed):
                    data = b"\0".join((b"TINTOlib.greedy/v1", role.encode("ascii"), tag, payload))
                    words = struct.unpack("<8I", hashlib.sha256(data).digest())
                    pcg = np.random.PCG64(np.random.SeedSequence(words))
                    order = np.random.Generator(pcg).permutation(cost.shape[0])
                    expected = np.empty(cost.shape[0], dtype=np.int64)
                    expected[order] = np.arange(cost.shape[0])
                    actual_order = greedy._private_stream(seed, role, False).permutation(cost.shape[0])
                    np.testing.assert_array_equal(actual_order, order)
                    rows, columns = greedy._greedy_minimize(cost, random_seed=seed, role=role)
                    np.testing.assert_array_equal(rows, np.arange(cost.shape[0]))
                    np.testing.assert_array_equal(columns, expected)
        assert_random_state_equal(legacy_state, mt.get_state())

    def test_signed_cost_and_near_tie_improvement(self):
        signed = np.array([[3, 5, 0], [1, -1, 6]], dtype=np.float64)
        self.assertEqual(self.assert_local_minimum(signed, self.solve_diagnostic(signed)), -1)
        near = np.array([[0.0, 1.0], [0.0, np.nextafter(1.0, np.inf)]])
        np.testing.assert_array_equal(self.solve_diagnostic(near), [1, 0])

    def test_unequal_extreme_scales_take_exact_dyadic_path(self):
        tiny = np.nextafter(0.0, 1.0)
        huge = np.finfo(np.float64).max
        cost = np.array([[0, tiny, huge], [0, 2 * tiny, huge]])
        self.assertIsNone(greedy._integer_lattice(cost))
        diagnostics = {}
        columns = self.solve_diagnostic(cost, diagnostics=diagnostics)
        self.assertEqual(diagnostics, dict(moves=1, full_refreshes=2, numeric_path="python-dyadic"))
        np.testing.assert_array_equal(columns, [1, 0])
        self.assertEqual(self.assert_local_minimum(cost, columns), Fraction.from_float(tiny))

    def test_production_seed_repeats_and_preserves_input_and_global_state(self):
        cost = np.zeros((3, 4), dtype=np.float64)[:, ::-1]
        cost.setflags(write=False)
        original = cost.tobytes()
        global_before = np.random.get_state()
        python_before = random.getstate()
        diagnostics = {}
        _, first = greedy._greedy_minimize(cost, random_seed=17, role=greedy._PARAM_RELEVANCE, diagnostics=diagnostics)
        self.assertEqual(diagnostics, dict(moves=0, full_refreshes=1, numeric_path="numba-int64"))
        rows, second = greedy._greedy_minimize(cost, random_seed=17, role=greedy._PARAM_RELEVANCE)
        np.testing.assert_array_equal(rows, [0, 1, 2])
        np.testing.assert_array_equal(first, second)
        self.assertEqual(cost.tobytes(), original)
        assert_random_state_equal(global_before, np.random.get_state())
        self.assertEqual(python_before, random.getstate())
