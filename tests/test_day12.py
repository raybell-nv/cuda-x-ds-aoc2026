"""Day 12 checks. Set DAY12_TEST_GPU=1 to include the CuPy paths."""

import os
import unittest
from collections import deque

import numpy as np

import day12
from day12_graph import graph_benchmark

# Only the central row connects the two sides. X has four isolated doors.
CORRIDOR = """Room "T":

XXXXX
XXXXX
TTTTT
XXXXX
XXXXX

##.##
#####
.....
#####
##.##


Room "X":

XXXXX
XXXXX
XXXXX
XXXXX
XXXXX

##.##
#####
.###.
#####
##.##"""


def explicit_distance(text, expansions):
    """Expand small maps literally and start a BFS at every left opening."""
    layouts, floors = {}, {}
    for block in text.split("\n\n\n"):
        header, layout, floor = block.split("\n\n")
        name = header.split('"')[1]
        layouts[name] = layout.splitlines()
        floors[name] = floor.splitlines()

    grid = layouts["T"]
    for diagrams in [layouts] * expansions + [floors]:
        grid = [
            "".join(strip)
            for row in grid
            for strip in zip(*(diagrams[name] for name in row), strict=True)
        ]

    n = len(grid)
    seen = {(y, 0) for y, row in enumerate(grid) if row[0] == "."}
    queue = deque((y, x, 0) for y, x in seen)
    while queue:
        y, x, distance = queue.popleft()
        if x == n - 1:
            return distance
        for r, c in ((y - 1, x), (y + 1, x), (y, x - 1), (y, x + 1)):
            if 0 <= r < n and 0 <= c < n and grid[r][c] == "." and (r, c) not in seen:
                seen.add((r, c))
                queue.append((r, c, distance + 1))
    return None


class TestRooms(unittest.TestCase):
    def test_weighted_search(self):
        tiles, floors = day12.parse(day12.EXAMPLE)
        result = graph_benchmark(
            tiles,
            day12.floor_distances(floors),
            day12.LEVELS,
            1,
            os.getenv("DAY12_TEST_GPU") == "1",
        )
        self.assertEqual(result["answer"], 19472200)
        self.assertEqual(result["directed_edges"], [324] + [294] * 8)

    def test_public_example(self):
        text = day12.EXAMPLE.replace("\n", "\r\n") + "\r\n"
        for expansions, expected in ((0, 40), (1, 222), (2, 1168), (8, 19472200)):
            with self.subTest(expansions=expansions):
                self.assertEqual(day12.solve(text, expansions), expected)

    def test_explicit_maps(self):
        for text in (day12.EXAMPLE, CORRIDOR):
            for expansions in range(3):
                with self.subTest(room=text[:20], expansions=expansions):
                    self.assertEqual(
                        day12.solve(text, expansions),
                        explicit_distance(text, expansions),
                    )

    def test_invalid_diagrams(self):
        for text in (
            "",
            CORRIDOR.replace("T", "Z"),
            CORRIDOR.replace('Room "X"', 'Room "T"'),
            CORRIDOR.replace("TTTTT", "TTtTT"),
            CORRIDOR.replace("TTTTT", "TTTT"),
            CORRIDOR.replace(".....", "..o.."),
            CORRIDOR.replace("##.##", "#.###", 1),
            CORRIDOR.replace("#####", "....#", 1),
        ):
            with self.subTest(text=text), self.assertRaises(ValueError):
                day12.parse(text)

    def test_disconnected(self):
        for text in (
            CORRIDOR.replace(".....", ".###."),
            CORRIDOR.replace("TTTTT", "TTXTT"),
        ):
            self.assertIsNone(explicit_distance(text, 0))
            with self.assertRaises(ValueError):
                day12.solve(text)

    def test_unsupported_routes(self):
        # A second crossing above the center violates the four-port reduction.
        off_center = CORRIDOR.replace("XXXXX\nTTTTT", "TTTTT\nTTTTT")
        with self.assertRaisesRegex(ValueError, "noncentral"):
            day12.solve(off_center)
        # A square of four-way junctions creates a reachable cycle.
        cycle = CORRIDOR.replace("XXXXX\nTTTTT", "XTTXX\nTTTTT")
        cycle = cycle.replace("#####\n.....\n#####", "##.##\n.....\n##.##")
        with self.assertRaisesRegex(ValueError, "Cycle"):
            day12.solve(cycle)

    def test_disappearing_child_route(self):
        # Y has a horizontal corridor on its floor but only isolated doors
        # in its template. T cannot reuse the original crossing indefinitely.
        y = CORRIDOR.split("\n\n\n")[0].replace('"T"', '"Y"').replace("TTTTT", "XXXXX")
        text = CORRIDOR.replace("TTTTT", "TTYTT") + "\n\n\n" + y
        self.assertEqual(explicit_distance(text, 0), 24)
        self.assertIsNone(explicit_distance(text, 1))
        with self.assertRaisesRegex(ValueError, "child route"):
            day12.solve(text)

    def test_range(self):
        # Each level multiplies the number of cells by five, including both ends.
        self.assertEqual(day12.solve(CORRIDOR, 23), 5**25 - 1)
        with self.assertRaises(OverflowError):
            day12.solve(CORRIDOR, 26)
        with self.assertRaises(ValueError):
            day12.solve(CORRIDOR, -1)

    def test_batch(self):
        routes, costs = day12.synthetic(17, 2026)
        for levels in (1, 2, day12.LEVELS):
            expected = [
                day12.reference(r, c, levels)
                for r, c in zip(routes, costs, strict=True)
            ]
            for solver in (day12.serial, day12.parallel):
                np.testing.assert_array_equal(solver(routes, costs, levels), expected)
            np.testing.assert_array_equal(
                day12.array_solve(np, routes, costs, levels), expected
            )

    @unittest.skipUnless(os.getenv("DAY12_TEST_GPU") == "1", "requires CUDA")
    def test_gpu_reuse(self):
        first = day12.synthetic(17, 2026)
        second = day12.synthetic(17, 2027)
        gpu = day12.Gpu(*first)
        for routes, costs in (first, second, first):
            expected = day12.serial(routes, costs, day12.LEVELS)
            np.testing.assert_array_equal(
                gpu.solve(routes, costs, day12.LEVELS), expected
            )
            np.testing.assert_array_equal(gpu.solve(None, None, day12.LEVELS), expected)
            np.testing.assert_array_equal(
                gpu.solve(routes, costs, day12.LEVELS, columns=True), expected
            )

    @unittest.skipUnless(os.getenv("DAY12_TEST_GPU") == "1", "requires CUDA")
    def test_gpu_large_distance(self):
        _, routes, costs = day12.prepare(*day12.parse(CORRIDOR))
        gpu = day12.Gpu(routes, costs)
        for columns in (False, True):
            result = gpu.solve(routes, costs, 24, columns=columns)
            self.assertEqual(int(result[0]), 5**25 - 1)


if __name__ == "__main__":
    unittest.main()
