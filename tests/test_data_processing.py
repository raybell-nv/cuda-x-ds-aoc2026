"""CPU checks for the shared Parquet workloads and timing loop."""

import unittest
from unittest.mock import Mock

import numpy as np
import pandas as pd

import barcode_query
import data_processing as proc
import day04
import day05


class TestDataProcessing(unittest.TestCase):
    def test_cardinality_keeps_leading_ids_fixed(self):
        small = proc.frequency_ids(10_000, 100)
        large = proc.frequency_ids(10_000, 1_000)
        for ids, keys in ((small, 100), (large, 1_000)):
            self.assertEqual(len(np.unique(ids)), keys)
            np.testing.assert_array_equal(np.bincount(ids)[1:4], [1000, 800, 600])
        np.testing.assert_array_equal(np.minimum(small, 4), np.minimum(large, 4))
        with self.assertRaises(ValueError):
            proc.frequency_ids(100, 100)

    def test_pandas_ranking(self):
        frame = pd.DataFrame({"id": [9, 5, 5, 2, 2, 2, 7, 7, 7, 7]})
        for topk in (False, True):
            winners = proc.dataframe(1, {"ids": frame}.__getitem__, topk=topk)
            self.assertCountEqual(winners, [7, 2, 5])

    def test_pandas_barcode(self):
        tables = barcode_query.tables(*day04.parse(day04.EXAMPLES[1]))
        self.assertEqual(proc.dataframe(4, lambda name: pd.DataFrame(tables[name])), 16)

    def test_distinct_values_per_keypad(self):
        # Each keypad can produce 1 or 11 in three ways and 0 or 111 in one.
        pads = np.stack([day05.parse("[1]")] * 2)
        table = proc.display_table(pads)["displays"]
        for keypad in (0, 1):
            values = table["val"][table["keypad"] == keypad]
            self.assertCountEqual(values.tolist(), [0, 1, 1, 1, 11, 11, 11, 111])
        self.assertEqual(proc.dataframe(5, lambda _: pd.DataFrame(table)), 2 * 123)

    def test_measure_excludes_warmups(self):
        solve = Mock(return_value=[7, 2, 5])
        times = proc.measure(solve, [2, 5, 7], 3)
        self.assertEqual(len(times), 3)
        self.assertEqual(solve.call_count, proc.WARMUPS + 3)

    def test_measure_validates_each_result(self):
        # Products alone cannot distinguish these two sets of IDs.
        with self.assertRaises(AssertionError):
            proc.measure(lambda: [1, 4, 9], [2, 3, 6], 1)
        solve = Mock(side_effect=[16] * (proc.WARMUPS + 1) + [17])
        with self.assertRaises(AssertionError):
            proc.measure(solve, 16, 2)
