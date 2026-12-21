# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = [
#   "cuopt-cu13==26.10.1", "cudf-cu13==26.10.2", "numpy==2.4.6",
#   "numba==0.64.0", "scipy==1.18.1", "cuda-toolkit==13.4.3",
# ]
# ///
"""Run uv run cuopt_check.py 7 or 10 on an L4 with original inputs."""

import json
import sys
from importlib.metadata import version
from pathlib import Path
from statistics import median
from time import perf_counter_ns

import numpy as np
from scipy.sparse import coo_matrix

import day07
import day10
import day10_cuopt


def isolate(rows, n):
    """Find weights w with A.T w = e_target, then compute both coordinates."""
    from cuopt import linear_programming as lp

    m = len(rows)
    i, j = np.nonzero(rows[:, :3] >= 0)
    coefficients = np.where(j == 0, 1 + (rows[i, 2] >= 0), -1).astype(float)
    a = coo_matrix((coefficients, (rows[i, j], i)), shape=(n, m)).tocsr()
    rhs = np.zeros(n)
    rhs[0] = 1
    model = lp.DataModel()
    model.set_csr_constraint_matrix(a.data, a.indices, a.indptr)
    model.set_constraint_lower_bounds(rhs)
    model.set_constraint_upper_bounds(rhs)
    model.set_variable_lower_bounds(np.full(m, -np.inf))
    model.set_variable_upper_bounds(np.full(m, np.inf))
    model.set_objective_coefficients(np.zeros(m))
    settings = lp.SolverSettings()
    settings.set_parameter("time_limit", 5)
    sol = lp.Solve(model, settings)
    if sol.get_termination_reason() != "Optimal":
        raise RuntimeError(sol.get_termination_reason())
    w = np.asarray(sol.get_primal_solution())
    return w @ rows[:, 3:], w


def equations(text):
    results = []
    for target in day07.TARGETS:
        rows, n = day07.parse(text, target)
        expected = day07.cpu_solve(rows, n)
        times = {"numba": [], "cuopt": []}
        for trial in range(8):
            start = perf_counter_ns()
            answer = day07.cpu_solve(rows, n)
            cpu = perf_counter_ns() - start
            start = perf_counter_ns()
            xy, w = isolate(rows, n)
            elapsed = perf_counter_ns() - start
            # Exact dyadic arithmetic verifies the certificate outside timing.
            from fractions import Fraction

            residual = [Fraction(0)] * n
            coords = [Fraction(0), Fraction(0)]
            for row, weight in zip(rows, w, strict=True):
                weight = Fraction(float(weight))
                for j, label in enumerate(row[:3]):
                    if label >= 0:
                        residual[label] += weight * (
                            (2 if row[2] >= 0 else 1) if j == 0 else -1
                        )
                for j in range(2):
                    coords[j] += weight * int(row[3 + j])
            if (
                residual != [1] + [0] * (n - 1)
                or tuple(coords) != expected
                or answer != expected
            ):
                raise AssertionError("Invalid target certificate")
            np.testing.assert_array_equal(xy, expected)
            if trial:
                times["numba"].append(cpu)
                times["cuopt"].append(elapsed)
        results.append(
            {
                "target": target,
                "rows": len(rows),
                "labels": n,
                "answer": list(expected),
                "samples_ns": times,
                "median_us": {k: median(v) / 1000 for k, v in times.items()},
            }
        )
        print(results[-1], flush=True)
    return results


def robots(text):
    p = day10.parse(text.split("\n\n")[0])
    (optimum,) = day10.solve(p, 2)
    print(len(p.moves), len(p.robots), optimum, flush=True)
    results = []
    for trial in range(4):
        start = perf_counter_ns()
        answer = day10.solve(p, 2)
        elapsed = perf_counter_ns() - start
        if answer != (optimum,):
            raise AssertionError(answer)
        checks = [
            day10_cuopt.check(p, h, 5, optimum, pairwise=True)
            for h in (optimum - 1, optimum)
        ]
        if trial:
            results.append({"numba_ns": elapsed, "steps": optimum, "checks": checks})
        print(checks, flush=True)
    return results


if __name__ == "__main__":
    d = int(sys.argv[1])
    data = Path(f"inputs/day{d:02}.txt").read_text()
    results = {7: equations, 10: robots}[d](data)
    Path(f"opt{d}.json").write_text(
        json.dumps(
            {"day": d, "cuopt": version("cuopt-cu13"), "results": results}, indent=2
        )
        + "\n"
    )
