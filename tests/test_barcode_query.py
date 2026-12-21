"""CPU checks for the Day 4 join and reductions, independent of file order."""

import os
import unittest
from importlib.util import find_spec
from itertools import product

import numpy as np

import barcode_query
import day04


def cases():
    yield day04.EXAMPLES[1], 16
    yield "?\n???\n?????", 3
    yield "r?b\nr???b\nrr\nr?b", 10
    yield "r" + "?" * 14 + "b", 2
    rows = ["".join(row) for n in range(1, 7) for row in product("rb?", repeat=n)]
    text = "\n".join(rows)
    yield text, day04.cpu_solve(*day04.parse(text), part=1)


class TestBarcodeQuery(unittest.TestCase):
    def test_tables(self):
        data = barcode_query.tables(*day04.parse("r?b\ng"))
        for table in data.values():
            for values in table.values():
                self.assertEqual(values.dtype, np.int32)
        np.testing.assert_array_equal(data["symbols"]["pos"], [0, 1, 2, 0])
        self.assertEqual(len(data["slots"]["slot"]), 1 + 4 + 9)
        with self.assertRaises(ValueError):
            barcode_query.tables(*day04.parse("r" * 17))

    def check_query(self, solve):
        rng = np.random.default_rng(2026)
        for text, expected in cases():
            with self.subTest(sample=text[:30]):
                data = barcode_query.tables(*day04.parse(text))
                for table in data.values():
                    order = rng.permutation(len(next(iter(table.values()))))
                    for name, values in table.items():
                        table[name] = values[order]
                self.assertEqual(solve(data), expected)

    def test_pandas(self):
        import pandas as pd

        for known_only in (False, True):
            self.check_query(
                lambda data, known_only=known_only: barcode_query.dataframe(
                    lambda name: pd.DataFrame(data[name]), known_only=known_only
                )
            )

    @unittest.skipUnless(os.getenv("BARCODE_TEST_GPU") == "1", "requires CUDA")
    def test_cudf(self):
        import cudf

        for known_only in (False, True):
            self.check_query(
                lambda data, known_only=known_only: barcode_query.dataframe(
                    lambda name: cudf.DataFrame(data[name]), known_only=known_only
                )
            )

    @unittest.skipUnless(find_spec("polars"), "requires Polars")
    def test_polars(self):
        import polars as pl

        def solve(data):
            query = barcode_query.polars(lambda name: pl.LazyFrame(data[name]))
            return query.collect(engine="in-memory").item()

        self.check_query(solve)

    @unittest.skipUnless(find_spec("duckdb"), "requires DuckDB")
    def test_duckdb(self):
        import duckdb
        import pandas as pd

        def solve(data):
            with duckdb.connect() as con:
                for name, columns in data.items():
                    con.register(name, pd.DataFrame(columns))
                query = barcode_query.sql({name: name for name in data})
                return con.execute(query).fetchone()[0]

        self.check_query(solve)
