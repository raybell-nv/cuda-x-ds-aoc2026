"""Day 9 checks. Set DAY09_TEST_GPU=1 to include the CUDA solver."""

import os
import unittest
from itertools import product

import numpy as np

import day09

TINY = "F-7\n|#|\nL-J"
LARGE = """..........
.|.F..|...
..|....-..
...L.F-..J
L...#...-.
.....-...|
..7#L..|..
|.........
..||..-.-.
.........."""


def print_time(text):
    costs = {"#": 0, ".": 0, "|": 2, "-": 3, "F": 5, "7": 7, "L": 11, "J": 13}
    return sum(
        costs[tile] * (row + 1 + 1000 * col)
        for row, line in enumerate(text.splitlines())
        for col, tile in enumerate(line)
    )


def perimeter(height, width):
    bar = "-" * (width - 2)
    middle = "|" + "#" * (width - 2) + "|\n"
    return f"F{bar}7\n" + middle * (height - 2) + f"L{bar}J"


def gpus(shape):
    """The CUDA solver and the two library solvers for one board shape."""
    return (
        day09.Gpu(shape),
        day09.Library(shape),
        day09.Library(shape, graph=True),
    )


class TestCircuit(unittest.TestCase):
    def test_examples(self):
        for text, answers in (
            (day09.EXAMPLE, (290521, 662985)),
            (TINY, (50104, 50104)),
            (LARGE, (1853455, 2663193)),
        ):
            board = day09.parse(text.strip().replace("\n", "\r\n") + "\r\n")
            original = board.copy()
            for part, answer in enumerate(answers, 1):
                with self.subTest(shape=board.shape, part=part):
                    self.assertEqual(day09.solve(board, part), answer)
                    self.assertEqual(day09.parallel_solve(board, part), answer)
                    self.assertTrue((board == original).all())

    def test_invalid_input(self):
        for text in ("", "\n", "..\n...", "..\n\n..", "F7\nLX"):
            with self.subTest(text=text), self.assertRaises(ValueError):
                day09.parse(text)

    def test_impossible_connections(self):
        for text in ("L7\nLJ", "F#\nLJ", "F7\nL7"):
            with self.subTest(text=text), self.assertRaises(ValueError):
                day09.solve(day09.parse(text), 1)

    def test_two_loops(self):
        text = "F7#F7\nLJ#LJ"
        board = day09.parse(text)
        self.assertEqual(day09.solve(board, 1), print_time(text))
        with self.assertRaises(ValueError):
            day09.solve(board, 2)

    def test_every_damage_pattern_on_two_by_four(self):
        # Exactly two completions satisfy the local rules. The second closes
        # two separate squares. An inner clue distinguishes the two.
        loop = "F--7\nL--J"
        squares = "F7F7\nLJLJ"
        corners = print_time("F..7\nL..J")
        for complete in (loop, squares):
            for visible in product((False, True), repeat=8):
                clues = iter(visible)
                text = "".join(c if c == "\n" or next(clues) else "." for c in complete)
                fixed = any(visible[i] for i in (1, 2, 5, 6))
                expected = print_time(complete) if fixed else corners
                with self.subTest(text=text):
                    board = day09.parse(text)
                    self.assertEqual(day09.solve(board, 1), expected)
                    if fixed and complete == squares:
                        with self.assertRaises(ValueError):
                            day09.solve(board, 2)
                    else:
                        self.assertEqual(day09.solve(board, 2), print_time(loop))

    def test_position_weights(self):
        for shape in ((2, 2), (26, 3), (3, 26), (3, 1300)):
            loop = perimeter(*shape)
            damaged = "".join("." if c in "|-F7LJ" else c for c in loop)
            board = day09.parse(damaged)
            self.assertEqual(board.shape, shape)
            for part in (1, 2):
                with self.subTest(shape=shape, part=part):
                    self.assertEqual(day09.solve(board, part), print_time(loop))

    def test_stitched_circuits(self):
        for seed in range(5):
            board, partial, complete = day09.synthetic(18, np.random.default_rng(seed))
            for part, expected in enumerate((partial, complete), 1):
                with self.subTest(seed=seed, part=part):
                    _, masks = day09.repair(board, part)
                    np.testing.assert_array_equal(
                        day09.COST[masks], day09.COST[expected]
                    )
            day09.check_circuit(complete, board)

    def test_incomplete_board(self):
        # Local and short-cycle deductions alone cannot decide every grid.
        with self.assertRaises(ValueError):
            day09.solve(day09.parse("....\n....\n....\n...."), 2)

    @unittest.skipUnless(os.getenv("DAY09_TEST_GPU") == "1", "requires CUDA")
    def test_gpu_components(self):
        board = day09.parse(LARGE)
        separate = day09.parse(
            "\n".join(row * 2 for row in perimeter(10, 5).splitlines())
        )
        cuda, *libraries = gpus(board.shape)
        self.assertEqual(cuda.solve(board, 2), 2663193)
        self.assertEqual(cuda.solve(None, 2), 2663193)
        for gpu in (cuda, *libraries):
            with self.subTest(gpu=gpu):
                self.assertEqual(gpu.solve(board, 2), 2663193)
                with self.assertRaises(ValueError):
                    gpu.solve(separate, 2)

    @unittest.skipUnless(os.getenv("DAY09_TEST_GPU") == "1", "requires CUDA")
    def test_gpu_reuse(self):
        loop = perimeter(6, 6)
        for gpu in gpus((6, 6)):
            for text, part, answer in (
                (day09.EXAMPLE, 2, 662985),
                (loop, 1, print_time(loop)),
                (day09.EXAMPLE, 1, 290521),
                (loop, 2, print_time(loop)),
                (day09.EXAMPLE, 2, 662985),
            ):
                with self.subTest(gpu=gpu, text=text, part=part):
                    self.assertEqual(gpu.solve(day09.parse(text), part), answer)

    @unittest.skipUnless(os.getenv("DAY09_TEST_GPU") == "1", "requires CUDA")
    def test_gpu_width_and_sum(self):
        loop = perimeter(3, 1300)
        self.assertGreater(print_time(loop), 2**32)
        board = day09.parse(loop)
        for gpu in gpus(board.shape):
            for part in (1, 2):
                with self.subTest(gpu=gpu, part=part):
                    self.assertEqual(gpu.solve(board, part), print_time(loop))

    @unittest.skipUnless(os.getenv("DAY09_TEST_GPU") == "1", "requires CUDA")
    def test_library_matches_cpu(self):
        for text in ("L7\nLJ", "F#\nLJ", "F7\nL7", ".#\n##", "F7#F7\nLJ#LJ"):
            board = day09.parse(text)
            for gpu in gpus(board.shape)[1:]:
                with self.subTest(text=text, gpu=gpu):
                    with self.assertRaises(ValueError):
                        gpu.solve(board, 2)
        for seed in range(3):
            board, partial, complete = day09.synthetic(36, np.random.default_rng(seed))
            for gpu in gpus(board.shape)[1:]:
                for part, expected in enumerate((partial, complete), 1):
                    with self.subTest(seed=seed, gpu=gpu, part=part):
                        self.assertEqual(
                            gpu.solve(board, part), day09.solve(board, part)
                        )
                        np.testing.assert_array_equal(
                            day09.COST[gpu.masks()], day09.COST[expected]
                        )


if __name__ == "__main__":
    unittest.main()
