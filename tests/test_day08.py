"""Day 8 checks. Set DAY08_TEST_GPU=1 to exercise CUDA graph replay."""

import os
import unittest
from itertools import product
from math import isqrt
from pathlib import Path

import numpy as np

import day08

EXAMPLE = "Seed: abcde\nPassword start: 60\nPassword length: 8"
SHIFT = 100_000_000_000_000
LOCAL_INPUT = Path(__file__).resolve().parents[1] / "inputs/day08.txt"


def expand(seed, steps):
    """Construct a short string literally, using the rules in forward order."""
    text = seed
    for n in range(1, steps + 1):
        text += text[n - 1 : 2 * n - 1][::-1]
    return text


def reference(seed, start, length):
    """Trace individual positions with exact integer arithmetic."""
    result = []
    for index in range(start - 1, start - 1 + length):
        while index >= len(seed):
            appended = index - len(seed)
            step = (1 + isqrt(1 + 8 * appended)) // 2
            offset = appended - step * (step - 1) // 2
            index = 2 * step - 2 - offset
        result.append(seed[index])
    return "".join(result)


class TestGrowingString(unittest.TestCase):
    def check(self, seed, start, expected):
        for solve in (day08.python_solve, day08.cpu_solve):
            self.assertEqual(solve(seed, start, len(expected)), expected)

    def test_example(self):
        args = day08.parse(EXAMPLE.replace("\n", "\r\n") + "\r\n")
        self.assertEqual(args, ("abcde", 60, 8))
        self.check("abcde", 60, "dceacbed")
        self.check("abcde", 60 + SHIFT, "edebcaac")

    def test_invalid_input(self):
        for text in (
            "",
            EXAMPLE.replace("abcde", "a"),
            EXAMPLE.replace("abcde", "ab8"),
            EXAMPLE.replace("abcde", "aé"),
            EXAMPLE.replace("60", "0"),
            EXAMPLE.replace("60", "-1"),
            EXAMPLE.replace("8", "0"),
            EXAMPLE.replace("8", "-2"),
            EXAMPLE.splitlines()[0],
            EXAMPLE + "\nSeed: extra",
        ):
            with self.subTest(text=text), self.assertRaises(ValueError):
                day08.parse(text)

    def test_all_short_slices(self):
        for size in (2, 3, 4):
            for letters in product("aB", repeat=size):
                seed = "".join(letters)
                text = expand(seed, 6)
                self.assertEqual(reference(seed, 1, len(text)), text)
                for left in range(len(text)):
                    for right in range(left + 1, len(text) + 1):
                        self.check(seed, left + 1, text[left:right])

    def test_many_blocks(self):
        seed = "xZabcde"
        text = expand(seed, 150)
        self.check(seed, 1, text)
        self.check(seed, 7, text[6:])
        self.assertEqual(day08.forward_check(seed, 1, len(text)), text)

    def test_long_reads(self):
        for start in (1500, 1500 + SHIFT):
            args = ("qWbrNaeJ", start, 65536)
            expected = reference(*args)
            self.assertEqual(day08.forward_check(*args), expected)
            self.assertEqual(day08.cpu_solve(*args), expected)
            self.assertEqual(day08.cpu_solve(*args, parallel=True), expected)

    def test_upper_limit(self):
        args = ("abcde", 2**63 - 128, 128)
        expected = reference(*args)
        self.check(*args[:2], expected)
        self.assertEqual(day08.cpu_solve(*args, parallel=True), expected)

    def test_large_boundaries(self):
        seed = "abcdefghijkLMNOP"
        for n in (14_142_136, 2**27 + 3, 1_000_000_000):
            # Last letter of step n, then first letter of step n + 1.
            end = len(seed) + n * (n + 1) // 2
            with self.subTest(step=n):
                self.check(seed, end, reference(seed, n, 1))
                self.check(seed, end + 1, reference(seed, 2 * n + 1, 1))
                self.check(seed, end - 64, reference(seed, end - 64, 130))

    @unittest.skipUnless(LOCAL_INPUT.is_file(), "optional local input")
    def test_local_input(self):
        seed, start, length = day08.parse(LOCAL_INPUT.read_text(encoding="ascii"))
        for pos in (start, start + SHIFT):
            self.check(seed, pos, reference(seed, pos, length))

    @unittest.skipUnless(os.getenv("DAY08_TEST_GPU") == "1", "requires CUDA")
    def test_gpu_reuse(self):
        step = 2**27 + 3
        end = 5 + step * (step + 1) // 2
        for length in (8, 257, 1025):
            gpu = day08.GpuSolver("abcde", 60, length)
            for seed, start in (
                ("abcde", 60),
                ("ABCxy", 60),
                ("ABCxy", 60 + SHIFT),
                ("uvwYZ", end - 2),
                ("abcde", 60),
            ):
                expected = reference(seed, start, length)
                self.assertEqual(gpu.solve(seed, start), expected)
                self.assertEqual(gpu.solve(), expected)

    def test_array_indices(self):
        # The run splitting written for CuPy also runs on NumPy arrays.
        def solve(seed, start, length):
            index, limit = day08.letter_indices(np, len(seed), start, length)
            text = day08.prefix_letters(np, seed, limit)
            return str(text[index].tobytes(), "ascii")

        for seed in ("ab", "aBc", "abcde"):
            for left in range(1, 40):
                for size in (1, 2, 7, 30):
                    args = (seed, left, size)
                    self.assertEqual(solve(*args), reference(*args))
        for args in (
            ("abcde", SHIFT + 60, 8),
            ("xyz", 2**63 - 512, 512),
            ("qWbrNaeJ", 1500, 65536),
            ("qWbrNaeJ", 1500 + SHIFT, 65536),
        ):
            self.assertEqual(solve(*args), reference(*args))

    @unittest.skipUnless(os.getenv("DAY08_TEST_GPU") == "1", "requires CUDA")
    def test_gpu_gather(self):
        for args in (
            ("ab", 1, 13),
            ("abcde", SHIFT + 60, 8),
            ("xyz", 2**63 - 512, 512),
            ("qWbrNaeJ", 1500 + SHIFT, 65536),
        ):
            expected = reference(*args)
            self.assertEqual(day08.library_solve(*args), expected)
            self.assertEqual(day08.library_solve(*args, frame=True), expected)
            self.assertEqual(day08.GpuSolver(*args).solve(), expected)


if __name__ == "__main__":
    unittest.main()
