"""Day 4 checks. Set DAY04_TEST_GPU=1 to test CuPy on CUDA."""

import os
import random
import unittest
from itertools import product

import numpy as np

import day04

PART_ONE = "rgbrgbrgbr\n?rv\no??v???y\n??bg?v??\n??b?????\n???"
PART_TWO = """rro??
?g
?g???
??r?????
??g?
??
yy?v?o
???v
b?g??
?y??v?or
????r?o
??
?????
?r??v?r"""


def shortest(row):
    """Try every length and inspect all the copies of each instruction."""
    for p in range(1, len(row) + 1):
        if all(len(set(row[i::p]) - {"?"}) <= 1 for i in range(p)):
            return p
    raise AssertionError("A full-length pattern must fit")


def random_rows(lengths):
    rng = random.Random(2026)
    return "\n".join("".join(rng.choices("roygbv??????", k=n)) for n in lengths)


class TestBarcodes(unittest.TestCase):
    def check(self, text, part, expected):
        result = day04.cpu_solve(*day04.parse(text), part)
        self.assertIs(type(result), int)
        self.assertEqual(result, expected, (part, text))

    def test_parse(self):
        symbols, offsets = day04.parse("r?o\r\nb\r\nygv?\r\n")
        self.assertEqual(symbols.dtype, np.uint8)
        self.assertEqual(offsets.dtype, np.int32)
        np.testing.assert_array_equal(symbols, list(b"r?obygv?"))
        np.testing.assert_array_equal(offsets, [0, 3, 4, 8])

    def test_invalid(self):
        for text in ("", "\n", "\nr", "r\n\nb", "r\n\n", "B", "rx", "o ?v", "y!"):
            with self.subTest(text=text), self.assertRaises(ValueError):
                day04.parse(text)

    def test_examples(self):
        for row, n in zip(PART_ONE.splitlines(), (3, 2, 5, 4, 1, 1), strict=True):
            self.check(row, 1, n)
        self.check(PART_ONE, 1, 16)
        self.check(PART_TWO, 2, 16)
        self.check(PART_TWO.replace("\n", ""), 2, 16)

    def test_row_boundaries(self):
        self.check("???\n?\n????", 1, 3)
        self.check("???\n?\n????", 2, 1)
        self.check("rr\nbb", 1, 2)
        self.check("rr\nbb", 2, 4)
        self.check("ro\nyro\nyr", 2, 3)

    def test_conflicts_across_unknown_copies(self):
        # A comparison at distance p alone misses a conflict at 2p or 3p.
        for row, expected in (("r?b", 3), ("r???b", 3), ("r" + "?" * 59 + "b", 7)):
            for part in (1, 2):
                self.check(row, part, expected)

    def test_exhaustive_short_rows(self):
        for n in range(1, 7):
            for cells in product("rb?", repeat=n):
                row = "".join(cells)
                # Try every completion before testing exact repetition.
                expected = n
                for fill in product("rb", repeat=row.count("?")):
                    colors = iter(fill)
                    full = "".join(next(colors) if c == "?" else c for c in row)
                    period = next(p for p in range(1, n + 1) if full[p:] == full[:-p])
                    expected = min(expected, period)
                for part in (1, 2):
                    self.check(row, part, expected)

    def test_period_boundaries(self):
        for p in (31, 32, 33, 63, 64, 65, 255, 256, 257):
            block = "r" * (p - 1) + "v"
            for part in (1, 2):
                self.check(block + block[:-1], part, p)

    def test_random_rows(self):
        for sizes in ([7] * 6, [1, 7, 31, 32, 33, 63, 64, 65], [257, 511]):
            text = random_rows(sizes)
            self.check(text, 1, sum(map(shortest, text.splitlines())))
            self.check(text, 2, shortest(text.replace("\n", "")))

    def test_joined_methods(self):
        # With a blank prefix every candidate passes the initial filter.
        for text in (
            "?",
            "r?b",
            PART_TWO,
            "?" * 130 + "r" * 1024 + "v",
            random_rows([128, 256, 1024]),
        ):
            data, offsets = day04.parse(text)
            expected = shortest(text.replace("\n", ""))
            self.assertEqual(day04.cpu_solve(data, offsets, 2, parallel=True), expected)
            self.assertEqual(day04.filtered_period(data), expected)
            self.assertEqual(day04.fft_solve(data), expected)

    @unittest.skipUnless(os.getenv("DAY04_TEST_GPU") == "1", "requires CUDA")
    def test_conflict_distances(self):
        # Repeated conflicts at one distance must set only one bit.
        for text in ("rbrbrbrb\n???\nr??b\nb", random_rows(list(range(1, 31)) * 10),
                     "r" + "?" * 29 + "b", "???\nrrr\nbbb"):
            args = day04.parse(text)
            expected = sum(map(shortest, text.splitlines()))
            for use_cudf in (False, True):
                self.assertEqual(day04.conflict_solve(*args, use_cudf=use_cudf), expected)

    @unittest.skipUnless(os.getenv("DAY04_TEST_GPU") == "1", "requires CUDA")
    def test_gpu_alternatives(self):
        import cupy as cp

        for text in ("?", "??\n???", "r?b\n??\nbrr?\ngv", PART_ONE, PART_TWO):
            symbols, offsets = day04.parse(text)
            expected = sum(map(shortest, text.splitlines()))
            self.assertEqual(day04.cudf_solve(symbols, offsets), expected)
            self.assertEqual(
                day04.fft_solve(symbols, cp), shortest(text.replace("\n", ""))
            )

    @unittest.skipUnless(os.getenv("DAY04_TEST_GPU") == "1", "requires CUDA")
    def test_gpu_library_period(self):
        for text in (
            "?",
            "r?b",
            "?" * 300,
            PART_TWO,
            "?" * 130 + "r" * 1024 + "v",
            random_rows([128, 256, 1024]),
        ):
            symbols, _ = day04.parse(text)
            expected = shortest(text.replace("\n", ""))
            # A tiny chunk splits the multiples of one candidate across chunks.
            for chunk in (3, 1 << 24):
                self.assertEqual(day04.library_period(symbols, chunk), expected)

    @unittest.skipUnless(os.getenv("DAY04_TEST_GPU") == "1", "requires CUDA")
    def test_gpu_reuse(self):
        for text in (
            PART_ONE,
            PART_TWO,
            random_rows([1, 31, 32, 33, 64, 257]),
            "?" * 130 + "r" * 1024 + "v",
        ):
            symbols, offsets = day04.parse(text)
            for part in (1, 2):
                solver = day04.GpuSolver(symbols, offsets, part)
                expected = (
                    sum(map(shortest, text.splitlines()))
                    if part == 1
                    else shortest(text.replace("\n", ""))
                )
                blank = np.full_like(symbols, ord("?"))
                minimum = len(offsets) - 1 if part == 1 else 1
                for data, answer in (
                    (symbols, expected),
                    (blank, minimum),
                    (symbols, expected),
                ):
                    self.assertEqual(solver.solve(data, offsets), answer)
                    self.assertEqual(solver.solve(), answer)
