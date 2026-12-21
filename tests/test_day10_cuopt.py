"""Check the Day 10 cuOpt formulation without requiring a CUDA host."""

import json
import unittest
from itertools import product
from pathlib import Path

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp

import day10
import day10_cuopt


class TestBroadcastModel(unittest.TestCase):
    def test_pair_flows_against_command_enumeration(self):
        for text in (
            "#@S#",
            "#@S#@.S#",
            "#@S.#@.S#",
            "#@S#@.S#@..S#",
            "#########\n#@.#@...#\n#.S#...S#\n#########",
        ):
            p = day10.parse(text)
            for steps in range(1, 5):
                feasible = any(
                    day10_cuopt.replay(p, "".join(command))
                    for command in product("RDLU", repeat=steps)
                )
                with self.subTest(text=text, steps=steps):
                    a, rhs, binary = day10_cuopt.formulation(p, steps, pairwise=True)
                    n = a.shape[1]
                    sol = milp(
                        np.zeros(n),
                        integrality=np.arange(n) < binary,
                        bounds=Bounds(0, 1),
                        constraints=LinearConstraint(a, rhs, rhs),
                    )
                    self.assertEqual(sol.status, 0 if feasible else 2)

    def test_small_regions(self):
        # At two steps a wall holds robot 1 still as robot 2 finishes.
        # Identical starts in equal corridors cannot reach distinct targets.
        for row, steps, feasible in [
            ("#@S#@.S#", 1, False),
            ("#@S#@.S#", 2, True),
            ("#@S.#@.S#", 3, False),
        ]:
            with self.subTest(row=row, steps=steps):
                p = day10.parse(row)
                matrix, rhs, binary = day10_cuopt.formulation(p, steps)
                n = matrix.shape[1]
                sol = milp(
                    np.zeros(n),
                    integrality=np.arange(n) < binary,
                    bounds=Bounds(0, 1),
                    constraints=LinearConstraint(matrix, rhs, rhs),
                )
                self.assertEqual(sol.status, 0 if feasible else 2)

    def test_recorded_models(self):
        path = Path(__file__).resolve().parents[1] / "results/day10-cuopt.json"
        report = json.loads(path.read_text())
        p = day10.parse(day10.EXAMPLE.split("\n\n")[0])
        self.assertEqual(report["reference_minimum"], day10.solve(p, 2)[0])
        self.assertEqual([r["steps"] for r in report["results"]], [20, 21])
        self.assertEqual(
            [r["termination"] for r in report["results"]], ["TimeLimit", "Optimal"]
        )
        self.assertIn("commands", report["results"][1])
        for row in report["results"]:
            matrix, _, binary = day10_cuopt.formulation(p, row["steps"])
            self.assertEqual(
                matrix.shape, (row["constraints"], row["continuous"] + binary)
            )
            self.assertEqual((binary, matrix.nnz), (row["binary"], row["nonzeros"]))
            if "commands" in row:
                self.assertEqual(len(row["commands"]), row["steps"])
                self.assertTrue(day10_cuopt.replay(p, row["commands"]))
