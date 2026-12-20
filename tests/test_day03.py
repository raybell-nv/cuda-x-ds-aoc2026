"""Checks for Day 3. Set DAY03_TEST_GPU=1 to include the CuPy kernel."""

import os
import unittest
from itertools import combinations, product

import numpy as np

import day03


def count_squares(grid):
    """For each pair of rows, try every possible top-left corner."""
    height, width = grid.shape
    total = 0
    for top, bottom in combinations(range(height), 2):
        side = bottom - top
        for left in range(width - side):
            right = left + side
            if (
                grid[top, left]
                and grid[top, right]
                and grid[bottom, left]
                and grid[bottom, right]
            ):
                total += 1
    return total


def count_by_diagonals(grid):
    """Rotate each candidate diagonal 90 degrees about its midpoint."""
    points = set(map(tuple, np.argwhere(grid).tolist()))
    diagonals = 0
    for (a, b), (c, d) in combinations(points, 2):
        dy, dx = c - a, d - b
        if (dy + dx) % 2:
            continue  # The other two corners would fall between cells.
        left = ((a + c - dx) // 2, (b + d + dy) // 2)
        right = ((a + c + dx) // 2, (b + d - dy) // 2)
        if left in points and right in points:
            diagonals += 1
    return diagonals // 2


class TestSquares(unittest.TestCase):
    def check_counts(self, grid, expected):
        packed = day03.pack_rows(grid)
        self.assertEqual(packed.dtype, np.uint32)
        self.assertEqual(packed.ndim, 2)
        self.assertEqual(day03.numpy_count(grid), expected)
        self.assertEqual(day03.bitset_count(grid), expected)
        self.assertEqual(day03.sparse_count(grid), expected)
        self.assertEqual(day03.packed_count(packed, grid.shape[1]), expected)

    def test_parse_grid(self):
        grid = day03.parse_grid("#..\r\n.##\r\n")
        self.assertEqual(grid.dtype, np.bool_)
        self.assertTrue(grid.flags.c_contiguous)
        np.testing.assert_array_equal(grid, [[1, 0, 0], [0, 1, 1]])

    def test_invalid_grids(self):
        for text in ("", "\n", ".#\n.", "#\n\n#", "#x", ". ."):
            with self.subTest(text=text), self.assertRaises(ValueError):
                day03.parse_grid(text)

    def test_public_examples(self):
        for text, expected in (
            ("#...#\n.....\n.....\n.....\n#...#", 1),
            (".#..#\n.....\n.....\n.#..#\n.....", 1),
            (".....\n.....\n.##..\n.##..\n.....", 1),
            ("#.###\n.##.#\n##.##\n.#.#.\n.##.#", 1),
            ("#..#\n.##.\n.##.\n#..#", 2),
            ("#...#\n.....\n..#.#\n.....\n#.#.#", 2),
            ("#...#..\n.......\n..#...#\n.......\n#...#..\n.......\n..#...#", 2),
            (".##..\n.##.#\n.....\n#.##.\n..##.", 2),
            ("#.#.#\n.....\n#.#.#\n.....\n#.#.#", 5),
            ("#####\n#####\n#####\n#####\n#####", 30),
        ):
            with self.subTest(text=text):
                self.check_counts(day03.parse_grid(text), expected)

    def test_all_three_by_three(self):
        for cells in product((False, True), repeat=9):
            grid = np.array(cells).reshape(3, 3)
            self.check_counts(grid, count_squares(grid))

    def test_rectangles_and_word_boundaries(self):
        rng = np.random.default_rng(2026)
        for shape in (
            (1, 33),
            (33, 1),
            (37, 31),
            (34, 32),
            (40, 33),
            (65, 67),
            (5, 1025),
        ):
            with self.subTest(shape=shape):
                grid = rng.random(shape) < 0.5
                self.check_counts(grid, count_squares(grid))

    def test_corners_across_words(self):
        for side in (1, 31, 32, 33, 63, 64, 65):
            with self.subTest(side=side):
                grid = np.zeros((side + 1, side + 32), dtype=bool)
                grid[::side, [31, -1]] = True
                self.check_counts(grid, 1)

    def test_packed_high_bits(self):
        # Two 32-bit words must remain integers when combining high and low bits.
        grid = np.ones((141, 141), dtype=bool)
        expected = sum(i * i for i in range(141))
        self.check_counts(grid, expected)
        self.assertEqual(day03.parallel_count(day03.pack_rows(grid), 141), expected)

    @unittest.skipUnless(os.getenv("DAY03_TEST_GPU") == "1", "requires CUDA")
    def test_gpu_with_changing_inputs(self):
        rng = np.random.default_rng(2026)
        shapes = ((1, 1), (5, 5), (32, 33), (67, 65), (5, 1025))
        for shape, on_gpu in product(shapes, (False, True)):
            with self.subTest(shape=shape, pack_on_gpu=on_gpu):
                counter = day03.GpuCounter(shape, pack_on_gpu=on_gpu)
                grid = rng.random(shape) < 0.5
                self.assertEqual(counter.solve(grid), count_squares(grid))
                self.assertEqual(counter.solve(), count_squares(grid))
                grid.fill(False)
                self.assertEqual(counter.solve(grid), 0)
                self.assertEqual(counter.solve(), 0)
                grid.fill(True)
                self.assertEqual(counter.solve(grid), count_squares(grid))

    @unittest.skipUnless(os.getenv("DAY03_TEST_GPU") == "1", "requires CUDA")
    def test_gpu_count_exceeds_uint32(self):
        grid = np.ones((2400, 2400), dtype=bool)
        expected = sum(n * n for n in range(2400))
        self.assertEqual(day03.GpuCounter(grid.shape).solve(grid), expected)


class TestAllOrientations(unittest.TestCase):
    def check_counts(self, grid, expected):
        result = day03.rotated_count(grid)
        self.assertIs(type(result), int)
        self.assertEqual(result, expected)
        self.assertEqual(day03.sparse_rotated(grid), expected)
        self.assertEqual(day03.parallel_rotated(grid), expected)

    def test_examples(self):
        for text, expected in (
            ("#...#\n.....\n.....\n.....\n#...#", 1),
            (".#...\n....#\n.....\n#....\n...#.", 1),
            ("..#..\n.....\n#...#\n.....\n..#..", 1),
            ("....#..\n.......\n#......\n.......\n......#\n.......\n..#....", 1),
            ("#..#..#\n.......\n.......\n#..#..#\n.......\n.......\n#..#..#", 6),
            ("..#....\n....#..\n.#....#\n...#...\n#....#.\n..#....\n....#..", 6),
            ("#.###\n.##.#\n##.##\n.#.#.\n.##.#", 5),
            ("\n".join(["#######"] * 7), 196),
        ):
            with self.subTest(text=text):
                grid = day03.parse_grid(text)
                self.assertEqual(count_by_diagonals(grid), expected)
                self.check_counts(grid, expected)

    def test_rectangles(self):
        rng = np.random.default_rng(2026)
        for shape in ((1, 33), (33, 1), (7, 10), (35, 29), (37, 67)):
            with self.subTest(shape=shape):
                grid = rng.random(shape) < 0.2
                self.check_counts(grid, count_by_diagonals(grid))

    def test_dense(self):
        for n in (1, 32, 33, 65):
            with self.subTest(n=n):
                self.check_counts(np.ones((n, n), dtype=bool), n**2 * (n**2 - 1) // 12)

    @unittest.skipUnless(os.getenv("DAY03_TEST_GPU") == "1", "requires CUDA")
    def test_gpu_with_changing_inputs(self):
        rng = np.random.default_rng(2026)
        for shape, on_gpu in product(
            ((1, 1), (7, 10), (37, 67), (65, 65)), (False, True)
        ):
            with self.subTest(shape=shape, pack_on_gpu=on_gpu):
                counter = day03.GpuCounter(shape, pack_on_gpu=on_gpu, part=2)
                grid = rng.random(shape) < 0.2
                expected = count_by_diagonals(grid)
                self.assertEqual(counter.solve(grid), expected)
                self.assertEqual(counter.solve(), expected)
                grid.fill(False)
                self.assertEqual(counter.solve(grid), 0)
                self.assertEqual(counter.solve(), 0)
                grid.fill(True)
                self.assertEqual(counter.solve(grid), day03.rotated_count(grid))

    @unittest.skipUnless(os.getenv("DAY03_TEST_GPU") == "1", "requires CUDA")
    def test_gpu_count_exceeds_uint32(self):
        n = 512
        grid = np.ones((n, n), dtype=bool)
        counter = day03.GpuCounter(grid.shape, part=2)
        self.assertEqual(counter.solve(grid), n**2 * (n**2 - 1) // 12)

    @unittest.skipUnless(os.getenv("DAY03_TEST_GPU") == "1", "requires CUDA")
    def test_gpu_library(self):
        rng = np.random.default_rng(2026)
        for shape in ((1, 1), (5, 5), (7, 10), (10, 7), (37, 67), (67, 37), (130, 70)):
            for tile_words in (64, 1 << 25):
                with self.subTest(shape=shape, tile_words=tile_words):
                    grid = rng.random(shape) < 0.2
                    expected = day03.rotated_count(grid)
                    self.assertEqual(day03.library_rotated(grid, tile_words), expected)
        n = 512
        grid = np.ones((n, n), dtype=bool)
        self.assertEqual(day03.library_rotated(grid), n**2 * (n**2 - 1) // 12)
