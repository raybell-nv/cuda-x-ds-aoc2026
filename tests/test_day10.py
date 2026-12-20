"""Day 10 checks. Set DAY10_TEST_GPU=1 to include CuPy and cuGraph."""

import os
import random
import unittest
from collections import deque
from itertools import permutations, product
from math import prod
from unittest import mock

import numpy as np

import day10

EXAMPLE_COUNTS = ((28, 36, 48), (21, 16, 34))


def reference(text, broadcast):
    """Search tuples of coordinates directly, without packing or pruning."""
    cells = {
        (x, y): tile
        for y, line in enumerate(text.splitlines())
        for x, tile in enumerate(line)
        if tile != "#"
    }
    initial = tuple(p for p in cells if cells[p] == "@")
    queue = deque([(initial, 0)])
    visited = {initial}
    while queue:
        state, depth = queue.popleft()
        if all(cells[p] == "S" for p in state):
            return depth
        for dx, dy in ((0, 1), (0, -1), (1, 0), (-1, 0)):
            moves = tuple(
                (x + dx, y + dy) if (x + dx, y + dy) in cells else (x, y)
                for x, y in state
            )
            if broadcast:
                successors = [moves]
            else:
                successors = [
                    state[:i] + (p,) + state[i + 1 :] for i, p in enumerate(moves)
                ]
            for successor in successors:
                if successor not in visited:
                    visited.add(successor)
                    queue.append((successor, depth + 1))
    return None


def room(start, goal):
    cells = list("....")
    cells[start], cells[goal] = "@", "S"
    return "".join(cells[:2]), "".join(cells[2:])


def corridor(*rooms):
    row = "#" + "#".join(rooms) + "#"
    wall = "#" * len(row)
    return f"{wall}\n{row}\n{wall}"


class TestRobots(unittest.TestCase):
    def test_public_regions(self):
        problem = day10.parse(day10.EXAMPLE.strip().replace("\n", "\r\n") + "\r\n")
        self.assertEqual(day10.bounded_solve(problem), EXAMPLE_COUNTS[1])
        for part, counts in enumerate(EXAMPLE_COUNTS, 1):
            for parallel in (False, True):
                with self.subTest(part=part, parallel=parallel):
                    result = day10.solve(problem, part, parallel=parallel)
                    self.assertEqual(result, counts)
                    self.assertEqual(prod(result), (48384, 11424)[part - 1])

    def test_invalid_maps(self):
        for text in (
            "",
            "\n",
            "####\n#@S#\n###",
            corridor("@XS"),
            corridor("..."),
            corridor("@.."),
            corridor("@.", ".S"),
            corridor("@@SS"),
            corridor("@SS"),
        ):
            with self.subTest(text=text), self.assertRaises(ValueError):
                day10.parse(text)

    def test_all_pairs_of_two_by_two_rooms(self):
        rooms = [room(a, b) for a, b in permutations(range(4), 2)]
        for left, right in product(rooms, repeat=2):
            top, bottom = (f"#{a}#{b}#" for a, b in zip(left, right))
            text = f"#######\n{top}\n{bottom}\n#######"
            problem = day10.parse(text)
            for part in (1, 2):
                with self.subTest(text=text, part=part):
                    count = reference(text, broadcast=part == 2)
                    if count is None:
                        with self.assertRaises(ValueError):
                            day10.solve(problem, part)
                    else:
                        self.assertEqual(day10.solve(problem, part), (count,))

    def test_leave_and_reenter(self):
        # RRDL moves the first robot into, out of, and back into its shelter.
        # The last left command is blocked for the second robot.
        text = "#########\n#@S.#@..#\n#.#####S#\n#########"
        problem = day10.parse(text)
        self.assertEqual(reference(text, broadcast=True), 4)
        self.assertEqual(day10.solve(problem, 2), (4,))

    def test_unreachable_broadcast(self):
        # Identical starts and walls keep the robots in lockstep forever.
        problem = day10.parse(corridor("@S.", "@.S"))
        self.assertEqual(day10.solve(problem, 1), (3,))
        with self.assertRaises(ValueError):
            day10.solve(problem, 2)
        with self.assertRaises(ValueError):
            day10.bounded_solve(problem)

    def test_twelve_robots(self):
        # Only the last robot keeps moving after the first instruction.
        text = corridor(*([".......@S"] * 11 + ["@.......S"]))
        problem = day10.parse(text)
        self.assertEqual(day10.solve(problem, 1), (19,))
        self.assertEqual(day10.solve(problem, 2), (8,))
        self.assertEqual(day10.bounded_solve(problem), (8,))

    def test_seeded_regions(self):
        a = day10.synthetic(4, random.Random(2026))
        b = day10.synthetic(4, random.Random(2026))
        self.assertEqual(len(a.moves), 4 * 3 * 17)
        for left, right in zip(a, b, strict=True):
            self.assertTrue((left == right).all())
        self.assertEqual(day10.bounded_solve(a), day10.solve(a, 2))

    def test_array_search(self):
        # The library search written for CuPy also runs on NumPy arrays.
        # Twelve robots exceed the direct table and use the sorted key set.
        texts = (
            day10.EXAMPLE,
            corridor(*([".......@S"] * 11 + ["@.......S"])),
            "#########\n#@S.#@..#\n#.#####S#\n#########",
        )
        problems = [day10.parse(t) for t in texts]
        problems.append(day10.synthetic(8, random.Random(3)))
        for problem in problems:
            moves, robots, regions = problem
            dist = day10.room_distances(np, moves, robots[:, 2])
            self.assertTrue((dist == day10.distances(moves, robots)).all())
            sums = day10.region_sums(np, dist, robots, regions)
            self.assertEqual(day10.checked(sums), day10.solve(problem, 1))
            found = day10.region_broadcasts(np, moves, robots, regions, dist)
            self.assertEqual(day10.checked(found), day10.solve(problem, 2))
        # Without direct tables, the example restarts searches in the key set.
        problem = problems[0]
        dist = day10.distances(problem.moves, problem.robots)
        with mock.patch.object(day10, "DENSE", 0):
            found = day10.region_broadcasts(np, *problem, dist)
        self.assertEqual(day10.checked(found), EXAMPLE_COUNTS[1])
        problem = day10.parse(corridor("@S.", "@.S"))
        dist = day10.distances(problem.moves, problem.robots)
        self.assertEqual(list(day10.region_broadcasts(np, *problem, dist)), [-1])

    @unittest.skipUnless(os.getenv("DAY10_TEST_GPU") == "1", "requires CUDA")
    def test_gpu_and_graph(self):
        problem = day10.parse(day10.EXAMPLE)
        gpu = day10.Gpu(problem)
        for part, counts in enumerate(EXAMPLE_COUNTS, 1):
            self.assertEqual(gpu.solve(problem, part), counts)
            self.assertEqual(gpu.solve(None, part), counts)

    @unittest.skipUnless(os.getenv("DAY10_TEST_GPU") == "1", "requires CUDA")
    def test_gpu_library(self):
        texts = (
            day10.EXAMPLE,
            corridor(*(["@" + "." * 299 + "S"] * 3)),
            "#########\n#@S.#@..#\n#.#####S#\n#########",
        )
        problems = [day10.parse(t) for t in texts]
        problems.append(day10.synthetic(16, random.Random(1)))
        for problem in problems:
            for part, graph in product((1, 2), (False, True)):
                with self.subTest(part=part, graph=graph):
                    self.assertEqual(
                        day10.library_solve(problem, part, graph=graph),
                        day10.solve(problem, part),
                    )
        with self.assertRaises(ValueError):
            day10.library_solve(day10.parse(corridor("@S.", "@.S")), 2)

    @unittest.skipUnless(os.getenv("DAY10_TEST_GPU") == "1", "requires CUDA")
    def test_gpu_unreachable(self):
        problem = day10.parse(corridor("@S.", "@.S"))
        with self.assertRaises(ValueError):
            day10.Gpu(problem).solve(problem, 2)

    @unittest.skipUnless(os.getenv("DAY10_TEST_GPU") == "1", "requires CUDA")
    def test_gpu_queue_retry(self):
        # A corridor forces the search past the initial 256-state queue.
        # Three 9-bit positions switch the visited set to a sparse table.
        for copies in (1, 3):
            problem = day10.parse(corridor(*(["@" + "." * 299 + "S"] * copies)))
            gpu = day10.Gpu(problem)
            gpu.allocate(256)
            self.assertEqual(gpu.solve(problem, 2), (300,))
            self.assertGreater(gpu.capacity, 256)
            self.assertEqual(gpu.solve(None, 2), (300,))

    @unittest.skipUnless(os.getenv("DAY10_TEST_GPU") == "1", "requires CUDA")
    def test_gpu_refresh(self):
        a = day10.parse(corridor("@..S", "@..S"))
        b = day10.parse(corridor("..@S", ".@.S"))
        gpu = day10.Gpu(a)
        for problem, count in ((a, 3), (b, 2), (a, 3)):
            self.assertEqual(gpu.solve(problem, 2), (count,))
            self.assertEqual(gpu.solve(None, 2), (count,))


if __name__ == "__main__":
    unittest.main()
