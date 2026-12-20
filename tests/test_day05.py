"""Day 5 checks. Set DAY05_TEST_GPU=1 to include CuPy on CUDA."""

import os
import re
import unittest
from pathlib import Path

import numpy as np

import day05

EXAMPLE = "[9] [*9] [/2] [1->9] [oct] [bksp]"
LOCAL_INPUT = Path(__file__).resolve().parents[1] / "inputs/day05.txt"
GPU = os.getenv("DAY05_TEST_GPU") == "1"


def press(value, key):
    """Apply a token to a decimal display without using the solver's encoding."""
    display = str(value)
    if key == "oct":
        return int(format(value, "o"))
    if key == "bksp":
        return int(display[:-1] or "0")
    if key.startswith("*"):
        return value * int(key[1:])
    if key.startswith("/"):
        return value // int(key[1:])
    if "->" in key:
        return int(display.replace(*key.split("->")))
    return int(display + key)


def reachable(text, part):
    keys = re.findall(r"\[([^]]+)\]", text)
    seen = {0}
    frontier = {0}
    depth = 0
    while frontier and (part == 2 or depth < 3):
        values = (press(x, key) for x in frontier for key in keys)
        frontier = {x for x in values if part == 1 or x < 10000} - seen
        seen.update(frontier)
        depth += 1
    return seen


class TestKeypads(unittest.TestCase):
    def check(self, text, part, expected):
        buttons = day05.parse(text)
        for solve in (day05.python_solve, day05.cpu_solve):
            with self.subTest(solver=solve.__name__, part=part):
                answer = solve(buttons, part)
                self.assertIs(type(answer), int)
                self.assertEqual(answer, expected)

    def test_parse(self):
        buttons = day05.parse(EXAMPLE)
        self.assertEqual(buttons.dtype, np.int32)
        self.assertEqual(buttons.shape, (6, 3))
        np.testing.assert_array_equal(
            buttons, day05.parse(" \t[9][*9]\r\n[/2] [1->9][oct]\t[bksp]\n")
        )

    def test_invalid(self):
        for text in ("", "  ", "9", "[]", "[9", "[/0]", "[1->]", "[oct]x", "[+3]"):
            with self.subTest(text=text), self.assertRaises(ValueError):
                day05.parse(text)

    def test_example(self):
        self.check(EXAMPLE, 1, 4268)
        self.check(EXAMPLE, 2, 35332647)

    def test_press_and_display_limits(self):
        # No idle button. Each depth contributes a different number.
        self.check("[99]", 1, 99 + 9999 + 999999)
        self.check("[99]", 2, 99 + 9999)
        # 25 -> 500 -> 10000. An overflowing press leaves the display alone.
        self.check("[25][*20]", 1, 25 + 500 + 2525 + 10000 + 50025 + 50500 + 252525)
        self.check("[25][*20]", 2, 25 + 500 + 2525)

    def test_all_digits(self):
        digits = "".join(f"[{i}]" for i in range(10))
        self.check(digits, 1, sum(range(1000)))
        self.check(digits, 2, sum(range(10000)))

    def test_operations_and_collisions(self):
        for text in (
            "[bksp][oct][*9][/2]",
            "[9][9][*1][/1]",
            "[7][*11][/13]",
            "[0->8][8->1][1->0]",
            "[101][1->8][0->2]",
            "[9][oct][bksp]",
            "[1][2][3][4][5][6]",
        ):
            for part in (1, 2):
                with self.subTest(text=text, part=part):
                    self.check(text, part, sum(reachable(text, part)))

    @unittest.skipUnless(LOCAL_INPUT.is_file(), "optional local keypad")
    def test_local_input(self):
        text = LOCAL_INPUT.read_text(encoding="ascii")
        for part in (1, 2):
            self.check(text, part, sum(reachable(text, part)))

    @unittest.skipUnless(GPU, "requires CUDA")
    def test_gpu_reuse(self):
        keypads = (
            (EXAMPLE, "[99][*1][/1][1->2][3->4][bksp]", EXAMPLE),
            (
                "[1][2][3][4][5][6]",
                "[0->5][7][*11][/12][5->0][oct]",
                "[bksp][oct][*5][/2][1->9][7->0]",
            ),
        )
        batches = [np.stack([day05.parse(text) for text in group]) for group in keypads]
        for part in (1, 2):
            solver = day05.GpuSolver(batches[0], part)
            for i in (0, 1, 0):
                expected = sum(sum(reachable(text, part)) for text in keypads[i])
                self.assertEqual(solver.solve(batches[i]), expected)
                self.assertEqual(solver.solve(), expected)

    @unittest.skipUnless(GPU, "requires CUDA")
    def test_gpu_large_sum(self):
        # Each keypad has its own visited states. Their sum exceeds 32 bits.
        batch = np.stack([day05.parse(EXAMPLE)] * 129)
        self.assertEqual(day05.GpuSolver(batch, 2).solve(batch), 129 * 35332647)

    @unittest.skipUnless(GPU, "requires CUDA")
    def test_gpu_libraries(self):
        # Multi-source BFS must keep keypads separate even with duplicate edges.
        texts = [
            EXAMPLE,
            "[0][2][2][*2][*1][/2]",
            "[3][3][*3][/4][oct][bksp]",
            "[0->8][8->1][1->0][101][1->8][0->2]",
            "[9999][0->7][25][*20][oct][3->0]",
        ]
        batch = np.stack([day05.parse(text) for text in texts])
        expected = sum(sum(reachable(t, 1)) for t in texts)
        self.assertEqual(day05.cudf_solve(batch), expected)
        self.assertEqual(day05.cupy_solve(batch, 1), expected)
        graph = day05.GraphSolver(batch)
        expected = sum(sum(reachable(t, 2)) for t in texts)
        self.assertEqual(graph.solve(), expected)
        self.assertEqual(graph.solve(), expected)
        self.assertEqual(day05.cupy_solve(batch, 2), expected)

    @unittest.skipUnless(GPU, "requires CUDA")
    def test_gpu_wide_keypad(self):
        text = "[9999][0->7]" + EXAMPLE * 3
        batch = day05.parse(text)[None]
        self.assertEqual(day05.GpuSolver(batch, 1).solve(), sum(reachable(text, 1)))
