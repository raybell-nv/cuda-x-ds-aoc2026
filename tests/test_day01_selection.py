"""CPU checks for selection on precomputed Day 1 counts."""

import unittest
from unittest.mock import Mock, patch

import numpy as np
import pandas as pd

import day01_selection as selection


class TestDay01Selection(unittest.TestCase):
    def test_shuffle_keeps_observed_ids_and_counts_together(self):
        ids = selection.frequency_ids(10_000, 100)
        keys, counts = selection.table(ids)
        self.assertEqual(keys.dtype, np.int64)
        self.assertEqual(counts.dtype, np.float32)
        self.assertTrue(np.all(counts > 0))
        self.assertFalse(np.array_equal(keys, np.arange(1, 101)))
        self.assertEqual(sorted(keys), list(range(1, 101)))
        np.testing.assert_array_equal(counts, np.bincount(ids)[keys])
        other_keys, other_counts = selection.table(ids[::-1])
        np.testing.assert_array_equal(other_keys, keys)
        np.testing.assert_array_equal(other_counts, counts)

    def test_sparse_ids_in_both_directions(self):
        large = 2**40 + 3
        ids = np.repeat([large, -57, 0, 200, 82, 89], [5, 1, 2, 4, 3, 6])
        keys, counts = selection.table(ids)
        series = pd.Series(counts, index=keys)
        for smallest, expected, reference in (
            (False, [89, 200, large], selection.reference),
            (True, [-57, 0, 82], selection.rarest),
        ):
            with self.subTest(smallest=smallest):
                self.assertEqual(reference(ids), expected)
                winners = selection.frame_select(series, smallest)
                self.assertCountEqual(winners, expected)
                actual = selection.partition(np, keys, counts, smallest)
                self.assertCountEqual(actual, expected)
                self.assertCountEqual(selection.scan(keys, counts, smallest), expected)

    def test_ties_only_matter_at_the_cutoff(self):
        ids = np.repeat([9, 21, 33, 43, 71, 99], [1, 1, 2, 2, 5, 5])
        for reference in (selection.reference, selection.rarest):
            with self.assertRaises(ValueError):
                reference(ids)
            with self.assertRaises(ValueError):
                reference([9, 21])
        with self.assertRaises(ValueError):
            selection.table([9, 21])
        ids = np.repeat([9, 21, 33, 43, 71, 99], [1, 1, 2, 3, 5, 5])
        self.assertEqual(selection.reference(ids), [43, 71, 99])
        self.assertEqual(selection.rarest(ids), [9, 21, 33])

    def test_measure_excludes_warmups_and_times_gpu_sync(self):
        cpu = Mock(return_value=[3, 6, 2])
        gpu = Mock(return_value=[6, 2, 3])
        clock = Mock(return_value=0)

        def sync():
            clock.return_value += 10

        with patch.object(selection, "perf_counter_ns", clock):
            times = selection.measure({"cpu": cpu}, {"gpu": gpu}, sync, [2, 3, 6], 3)
        trials = selection.WARMUPS + 3
        self.assertEqual(cpu.call_count, trials)
        self.assertEqual(gpu.call_count, trials)
        self.assertEqual(clock.return_value, 10 * (1 + trials))
        self.assertEqual(times, {"cpu": [0] * 3, "gpu": [10] * 3})

    def test_measure_checks_ids_even_when_products_match(self):
        expected = [2, 3, 6]
        wrong = [1, 4, 9]
        for trial in (0, selection.WARMUPS + 1):
            solve = Mock(side_effect=[expected] * trial + [wrong])
            with self.assertRaises(AssertionError):
                selection.measure({}, {"gpu": solve}, Mock(), expected, 2)
