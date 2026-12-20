"""Day 7 checks. Set DAY07_TEST_GPU=1 to exercise CuPy graph replay."""

import os
import random
import unittest
from fractions import Fraction
from pathlib import Path

import numpy as np

import day07

EXAMPLE = """A is at 10606,13707
B is +17,-161 from A
C is -91,+60 from D
E is at 10379,13888
G is +0,-0 from H
SHOVEL is between F and C
F is at 9960,13817
D is between E and B"""
LOCAL_INPUT = Path(__file__).resolve().parents[1] / "inputs/day07.txt"


def shuffled_case(seed):
    """Only the sum of LEFT and RIGHT is known. It suffices to determine X."""
    rng = random.Random(seed)
    x, y = (rng.randrange(1000) for _ in range(2))
    a, b, c, d, u, v = (rng.randrange(-500, 501) for _ in range(6))
    lines = [
        f"M is at {x},{y}",
        "M is between LEFT and RIGHT",
        f"A is {2 * a:+},{2 * b:+} from LEFT",
        f"B is {2 * c:+},{2 * d:+} from RIGHT",
        "P is between A and B",
        f"P is {u:+},{v:+} from X",
    ]
    rng.shuffle(lines)
    return "\n".join(lines), (x + a + c - u, y + b + d - v)


class TestLocations(unittest.TestCase):
    def check(self, text, target, answer):
        rows, n = day07.parse(text, target)
        reference = day07.exact(rows, n)
        self.assertTrue(all(isinstance(v, Fraction) for v in reference))
        self.assertEqual(reference, answer)
        self.assertEqual(day07.cpu_solve(rows, n), answer)
        return rows, n

    def test_example(self):
        text = EXAMPLE.replace("\n", "\r\n") + "\r\n"
        rows, n = self.check(text, "SHOVEL", (10185, 13797))
        # G and H are disconnected from the target.
        self.assertEqual(n, 7)
        self.assertEqual(rows.shape, (7, 5))
        self.assertEqual(rows.dtype, np.int32)
        self.assertTrue(np.all((rows[:, :3] >= -1) & (rows[:, :3] < n)))
        self.assertEqual(np.count_nonzero(rows[:, 0] == 0), 1)

    def test_reverse_offset(self):
        self.check("A is +7,-12 from X\nA is at 2,1", "X", (-5, 13))

    def test_reverse_midpoint(self):
        self.check("M is between A and X\nM is at 3,7\nA is at 9,4", "X", (-3, 10))

    def test_free_endpoints(self):
        for seed in range(32):
            with self.subTest(seed=seed):
                text, expected = shuffled_case(seed)
                rows, n = self.check(text, "X", expected)
                self.assertEqual((len(rows), n), (6, 7))
                self.assertFalse(np.any(rows[:, 0] == 0))

    def test_fractional_intermediates(self):
        text = """A is at 2,5
B is at 3,6
C is at 5,8
D is at 6,9
M is between A and B
N is between C and D
X is between M and N"""
        self.check(text, "X", (4, 7))
        self.assertEqual(
            day07.exact(*day07.parse(text, "M")), (Fraction(5, 2), Fraction(11, 2))
        )

    def test_no_single_occurrence(self):
        # Each label occurs twice, so solving needs more than leaf removal.
        text = "A is at 10,20\nA is between X and B\nB is +4,+6 from X"
        self.assertEqual(day07.exact(*day07.parse(text, "X")), (8, 17))

    def test_ambiguous_or_inconsistent(self):
        for text in ("X is between A and B", "X is at 3,4\nX is at 3,5"):
            with self.subTest(text=text), self.assertRaises(ValueError):
                day07.exact(*day07.parse(text, "X"))

    def test_invalid_input(self):
        for text in (
            "",
            "A is at 1,2",
            "X is at 1",
            "X is between A or B",
            "X is +1,2 from",
            "X is at 1,2 trailing",
        ):
            with self.subTest(text=text), self.assertRaises(ValueError):
                day07.parse(text, "X")

    @unittest.skipUnless(LOCAL_INPUT.is_file(), "optional local location list")
    def test_local_input(self):
        text = LOCAL_INPUT.read_text(encoding="ascii")
        for target in day07.TARGETS:
            with self.subTest(target=target):
                rows, n = day07.parse(text, target)
                self.check(text, target, day07.exact(rows, n))

    def test_generated_batches(self):
        for part in (1, 2):
            batch, n, answers = day07.synthetic(part, 5, 1234)
            self.assertEqual(day07.exact(batch[0], n), tuple(answers[0]))
            np.testing.assert_array_equal(day07.serial(batch, n), answers)
            np.testing.assert_array_equal(day07.parallel(batch, n), answers)

    @unittest.skipUnless(os.getenv("DAY07_TEST_GPU") == "1", "requires CUDA")
    def test_gpu_preparation(self):
        for text, target in [(EXAMPLE, "SHOVEL"), (day07.REVERSE, "X")]:
            rows, n = day07.parse(text, target)
            packed, count = day07.gpu_parse(text, target)
            self.assertEqual(count, n)
            np.testing.assert_array_equal(packed, rows)

    @unittest.skipUnless(os.getenv("DAY07_TEST_GPU") == "1", "requires CUDA")
    def test_gpu_reuse(self):
        for size in (1, 65):
            cases = [shuffled_case(i) for i in range(2 * size)]
            systems = np.stack([day07.parse(text, "X")[0] for text, _ in cases])
            answers = np.array([answer for _, answer in cases])
            for solver in (
                day07.GpuSolver(systems[:size], 7),
                day07.LibrarySolver(systems[:size], 7),
            ):
                for i in (0, size, 0):
                    batch, expected = systems[i : i + size], answers[i : i + size]
                    np.testing.assert_array_equal(solver.solve(batch), expected)
                    np.testing.assert_array_equal(solver.solve(), expected)

    @unittest.skipUnless(os.getenv("DAY07_TEST_GPU") == "1", "requires CUDA")
    def test_library_batches(self):
        for part in (1, 2):
            batch, n, answers = day07.synthetic(part, 9, 1234)
            solved = day07.LibrarySolver(batch, n).solve()
            np.testing.assert_array_equal(solved, answers)
        # Each label occurs twice, so peeling cannot isolate the target.
        rows, n = day07.parse("A is at 10,20\nA is between X and B\nB is +4,+6 from X", "X")
        self.assertTrue(np.isnan(day07.LibrarySolver(rows[None], n).solve()).all())


if __name__ == "__main__":
    unittest.main()
