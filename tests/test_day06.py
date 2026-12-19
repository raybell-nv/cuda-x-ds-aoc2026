"""Day 6 checks. Set DAY06_TEST_GPU=1 to include CuPy and cuGraph."""

import os
import random
import unittest
from collections import defaultdict
from itertools import product
from pathlib import Path

import numpy as np

import day06

EXAMPLE = "7-8\n6-9,8\n1-4,6\n5-7,6,2\n9-2,4\n3-1\n8-3"
EXAMPLE_ANCHORS = ((11, 20), (10, 22), (12, 20))
LOCAL_INPUT = Path(__file__).resolve().parents[1] / "inputs/day06.txt"


def shuffled_grid(side, seed):
    """Generate a known embedding, then hide row order and wire directions."""
    rng = random.Random(seed)
    labels = [2026] + [2**33 + 17 * i for i in range(side * side - 4)]
    rng.shuffle(labels)
    for label, index in enumerate((1, side + 2, 2 * side), 1):
        labels.insert(index, label)
    positions = {label: divmod(i, side) for i, label in enumerate(labels)}
    wires = []
    for i, label in enumerate(labels):
        r, c = positions[label]
        for step, valid in ((1, c + 1 < side), (side, r + 1 < side)):
            if valid:
                a, b = label, labels[i + step]
                if rng.randrange(2):
                    a, b = b, a
                wires.append(f"{a}-{b}")
    rng.shuffle(wires)
    return "\n".join(wires), positions, labels[len(labels) // 2]


def reference(text):
    """Walk one boundary and reconstruct each next row by elimination."""
    graph = defaultdict(set)
    for line in text.splitlines():
        start, rest = line.split("-")
        for end in rest.split(","):
            graph[int(start)].add(int(end))
            graph[int(end)].add(int(start))
    corner = next(v for v in graph if len(graph[v]) == 2)
    edge = [corner, next(iter(graph[corner]))]
    while len(graph[edge[-1]]) > 2:
        (next_node,) = (v for v in graph[edge[-1]] - {edge[-2]} if len(graph[v]) < 4)
        edge.append(next_node)
    grid = [edge]
    seen = set(edge)
    for _ in range(len(edge) - 1):
        row = []
        for node in grid[-1]:
            (below,) = graph[node] - seen
            row.append(below)
        seen.update(row)
        grid.append(row)
    mid = len(edge) // 2
    points = {v: (i, j) for i, row in enumerate(grid) for j, v in enumerate(row)}

    # Each output axis is a translated row or column, possibly reversed.
    def axis(a, b, c):
        (value,) = (
            a + sign * (points[2026][i] - points[1][i])
            for i, sign in product((0, 1), (-1, 1))
            if sign * (points[2][i] - points[1][i]) == b - a
            and sign * (points[3][i] - points[1][i]) == c - a
        )
        return value

    return grid[mid][mid], (axis(47, 29, 56), axis(30, 59, 35))


class TestGrid(unittest.TestCase):
    def check_cpu(self, ids, edges, part, expected, **options):
        problem = (ids, edges, part)
        self.assertEqual(day06.cpu_solve(*problem, **options), expected)
        self.assertEqual(day06.cpu_solve(*problem, walk=False, **options), expected)
        self.assertEqual(day06.scipy_solve(*problem, **options), expected)

    def test_example(self):
        # Reverse and repeated wires must not increase the degree of a vertex.
        text = EXAMPLE.replace("\n", "\r\n") + "\r\n8-7\r\n5-7,6,2\r\n"
        ids, edges = day06.parse(text)
        self.assertEqual(ids.dtype, np.int64)
        self.assertEqual(edges.dtype, np.int32)
        self.assertEqual(ids.shape, (9,))
        self.assertEqual(edges.shape, (12, 2))
        self.assertEqual(set(ids), set(range(1, 10)))
        self.assertTrue(np.all((0 <= edges) & (edges < len(ids))))
        self.check_cpu(ids, edges, 1, 6)
        self.check_cpu(ids, edges, 2, (12, 22), anchors=EXAMPLE_ANCHORS, target=7)

    def test_invalid(self):
        for text in (
            "",
            "1",
            "1-",
            "1-x",
            "1-2,,3",
            "1-1",
            "1-2,3\n2-4\n3-4",
            "1-2\n2-3",
        ):
            with self.subTest(text=text), self.assertRaises(ValueError):
                day06.parse(text)

    def test_impossible_anchors(self):
        with self.assertRaises(ValueError):
            day06.cpu_solve(
                *day06.parse(EXAMPLE),
                2,
                anchors=((11, 20), (10, 22), (15, 20)),
                target=7,
            )

    def test_missing_square(self):
        # Swap two endpoints without changing the degree of any vertex.
        broken = EXAMPLE.replace("5-7,6,2", "5-7,1,2").replace("3-1", "3-6")
        with self.assertRaisesRegex(ValueError, "Missing grid square"):
            day06.cpu_solve(*day06.parse(broken), 1)

    def test_synthetic_labels(self):
        # ID 2026 must be available on both sides of the 2026-vertex threshold.
        for side in (3, 45, 47):
            ids, edges, anchors, target, answers = day06.synthetic(side, 2026)
            for part, expected in enumerate(answers, 1):
                self.check_cpu(
                    ids, edges, part, expected, anchors=anchors, target=target
                )

    def test_orientations(self):
        for side in (5, 7, 33):
            text, pos, center = shuffled_grid(side, seed=side)
            ids, edges = day06.parse(text)
            answer = day06.cpu_solve(ids, edges, 1)
            self.assertIs(type(answer), int)
            self.assertEqual(answer, center)
            for axis, sx, sy in product((0, 1), (-1, 1), (-1, 1)):
                with self.subTest(side=side, axis=axis, sx=sx, sy=sy):
                    *anchors, expected = [
                        (-53 + sx * pos[v][axis], 37 + sy * pos[v][1 - axis])
                        for v in (1, 2, 3, 2026)
                    ]
                    self.check_cpu(
                        ids, edges, 2, expected, anchors=tuple(anchors), target=2026
                    )

    def test_projection_for_every_target(self):
        # The original embedding covers four corners, twelve edge vertices,
        # eight inner-ring vertices and a center two steps from any boundary.
        text, pos, _ = shuffled_grid(5, seed=13)
        ids, edges = day06.parse(text)
        anchors = tuple(pos[i] for i in (1, 2, 3))
        for target, expected in pos.items():
            with self.subTest(target=target, expected=expected):
                self.assertEqual(
                    day06.cpu_solve(ids, edges, 2, anchors, target, walk=True),
                    expected,
                )

    @unittest.skipUnless(LOCAL_INPUT.is_file(), "optional local wiring list")
    def test_local_input(self):
        text = LOCAL_INPUT.read_text(encoding="ascii")
        ids, edges = day06.parse(text)
        for part, expected in enumerate(reference(text), 1):
            self.check_cpu(ids, edges, part, expected)

    @unittest.skipUnless(os.getenv("DAY06_TEST_GPU") == "1", "requires CUDA")
    def test_gpu_reuse(self):
        grids = [shuffled_grid(33, seed) for seed in (5, 6)]
        inputs = [day06.parse(text) for text, _, _ in grids]
        anchors = tuple(grids[0][1][i] for i in (1, 2, 3))
        for part in (1, 2):
            problem = (part, anchors, 2026)
            solvers = [day06.GpuSolver(*inputs[0], *problem)]
            if part == 2:
                solvers.append(day06.GpuSolver(*inputs[0], *problem, walk=False))
            for i in (0, 1, 0):
                _, pos, center = grids[i]
                expected = center if part == 1 else pos[2026]
                for solver in solvers:
                    self.assertEqual(solver.solve(*inputs[i]), expected)
                    self.assertEqual(solver.solve(), expected)
            graph = day06.GraphSolver(*inputs[0], *problem)
            _, pos, center = grids[0]
            expected = center if part == 1 else pos[2026]
            self.assertEqual(graph.solve(), expected)
            self.assertEqual(graph.solve(), expected)
