"""Checks for Day 2. Set DAY02_TEST_GPU=1 to include CUDA graph replay."""

import os
import unittest
from itertools import product

import numpy as np

import day02

COLORS = b"roygbv"


def walk(program):
    """Walk forward at least one waypoint for each target, starting on red."""
    steps = 0
    for target in program:
        steps += 1
        while COLORS[steps % len(COLORS)] != target:
            steps += 1
    return steps


def greedy_walk(program):
    """Try the next six waypoints from farthest to nearest on each move."""
    remaining = list(program)
    steps = 0
    while remaining:
        for distance in range(6, 0, -1):
            color = COLORS[(steps + distance) % len(COLORS)]
            if color in remaining:
                remaining.remove(color)
                steps += distance
                break
    return steps


class TestWaypoints(unittest.TestCase):
    def check_part_two(self, program, expected):
        results = (
            day02.rearranged_distance(day02.encode(program)),
            day02.bytes_distance(program),
        )
        for result in results:
            self.assertIs(type(result), int)
            self.assertEqual(result, expected, program)

    def test_encoding(self):
        ranks = day02.encode(b" \t\r\nroygbv\v\f ")
        self.assertEqual(ranks.dtype, np.uint8)
        np.testing.assert_array_equal(ranks, np.arange(6, dtype=np.uint8))

    def test_invalid_programs(self):
        for program in (b"", b" \r\n", b"o r", b"o\nr", b"r\tv", b"R", b"gx", b"\xff"):
            with self.subTest(program=program), self.assertRaises(ValueError):
                day02.encode(program)

    def test_part_one_examples(self):
        for program, expected in (
            (b"obbvb", 16),
            (b"roygbv", 11),
            (b"vbgyor", 30),
            (b"vvvvvv", 35),
        ):
            with self.subTest(program=program):
                result = day02.distance(day02.encode(program))
                self.assertIs(type(result), int)
                self.assertEqual(result, expected)

    def test_part_two_examples(self):
        for program, expected in (
            (b"rybryb", 32),
            (b"vrvbvg", 33),
            (b"groovyyoyo", 55),
            (b"roygbvroygbvroygbv", 103),
        ):
            with self.subTest(program=program):
                self.check_part_two(program, expected)

    def test_missing_colors(self):
        for program, expected in ((b"rrrr", 24), (b"bob", 13), (b"yrgr", 20)):
            with self.subTest(program=program):
                self.check_part_two(program, expected)

    def test_matching_the_current_color_requires_a_full_lap(self):
        for color, first in zip(COLORS, (6, 1, 2, 3, 4, 5)):
            for length in (1, 2, 65_537):
                with self.subTest(color=chr(color), length=length):
                    program = bytes([color]) * length
                    expected = first + 6 * (length - 1)
                    self.assertEqual(day02.distance(day02.encode(program)), expected)
                    self.check_part_two(program, expected)

    def test_every_program_through_five_instructions(self):
        for length in range(1, 6):
            for sequence in product(COLORS, repeat=length):
                program = bytes(sequence)
                ranks = day02.encode(program)
                self.assertEqual(day02.distance(ranks), walk(program), program)
                self.check_part_two(program, greedy_walk(program))

    @unittest.skipUnless(os.getenv("DAY02_TEST_GPU") == "1", "requires CUDA")
    def test_replay_with_changing_inputs(self):
        rng = np.random.default_rng(2026)
        for size in (1, 31, 32, 33, 255, 256, 257, 994, 262_147):
            red = np.zeros(size, np.uint8)
            for part in (1, 2):
                replay = day02.FusedDistance(red, part)
                for ranks in (rng.integers(0, 6, size, dtype=np.uint8), red):
                    expected = day02.reference(ranks, part)
                    self.assertEqual(replay.solve(ranks), expected)
                    self.assertEqual(replay.solve(), expected)
                    replay.host[:] = red
                    self.assertEqual(replay.solve(replay.host), size * 6)
