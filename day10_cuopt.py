# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = [
#   "cuopt-cu13==26.10.1",
#   "cudf-cu13==26.10.2",
#   "numpy==2.4.6",
#   "numba==0.64.0",
#   "scipy==1.18.1",
#   "cuda-toolkit==13.4.3",
# ]
# ///
"""Test cuOpt feasibility at 20 and 21 broadcasts on Day 10’s first public map."""

import argparse
import json
from importlib.metadata import version
from pathlib import Path
from time import perf_counter_ns

import numpy as np
from scipy.sparse import coo_matrix

import day10


def formulation(p, steps):
    """Continuous unit flow for each robot, linked by four binary choices per step."""
    if len(p.regions) != 1 or steps < 1:
        raise ValueError("Expected one region and a positive step count")
    to_goal = day10.distances(p.moves, p.robots)
    reverse = p.robots.copy()
    reverse[:, 2] = reverse[:, 1]
    from_start = day10.distances(p.moves, reverse)
    binary = 4 * steps
    rhs = [1.0] * steps
    rows, cols, data = [], [], []

    def put(row, column, value):
        rows.append(row)
        cols.append(column)
        data.append(value)

    for k in range(binary):
        put(k // 4, k, 1)
    total = binary
    for i, (base, start, goal, _) in enumerate(p.robots):
        # Each robot must use exactly the same direction, even for a blocked move.
        links = len(rhs)
        rhs.extend([0.0] * binary)
        for k in range(binary):
            put(links + k, k, -1)
        end = p.robots[i + 1, 0] if i + 1 < len(p.robots) else len(p.moves)
        nodes = {}
        for t in range(steps + 1):
            for cell in range(base, end):
                if from_start[cell] <= t and to_goal[cell] <= steps - t:
                    nodes[t, cell] = len(rhs)
                    rhs.append(1.0 if t == 0 else -1.0 if t == steps else 0.0)
        for (t, cell), row in nodes.items():
            if t == steps:
                continue
            for d, target in enumerate(p.moves[cell]):
                dest = nodes.get((t + 1, target))
                if dest is not None:
                    put(row, total, 1)
                    put(dest, total, -1)
                    put(links + 4 * t + d, total, 1)
                    total += 1
    matrix = coo_matrix((data, (rows, cols)), shape=(len(rhs), total), dtype=np.float64)
    return matrix.tocsr(), np.array(rhs), binary


def replay(p, command):
    cells = p.robots[:, 1]
    for move in command:
        cells = p.moves[cells, "RDLU".index(move)]
    return np.array_equal(cells, p.robots[:, 2])


def model_for(p, steps):
    from cuopt import linear_programming as lp

    a, rhs, binary = formulation(p, steps)
    size = a.shape[1]
    types = np.full(size, "C", dtype="U1")
    types[:binary] = "I"
    model = lp.DataModel()
    model.set_csr_constraint_matrix(a.data, a.indices, a.indptr)
    model.set_constraint_lower_bounds(rhs)
    model.set_constraint_upper_bounds(rhs)
    model.set_variable_lower_bounds(np.zeros(size))
    model.set_variable_upper_bounds(np.ones(size))
    model.set_variable_types(types)
    model.set_objective_coefficients(np.zeros(size))
    return model, {
        "constraints": a.shape[0],
        "binary": binary,
        "continuous": size - binary,
        "nonzeros": a.nnz,
    }


def check(p, steps, limit, optimum):
    from cuopt import linear_programming as lp

    model, result = model_for(p, steps)
    settings = lp.SolverSettings()
    settings.set_parameter("time_limit", limit)
    start = perf_counter_ns()
    sol = lp.Solve(model, settings)
    elapsed = perf_counter_ns() - start
    reason = sol.get_termination_reason()
    result.update(steps=steps, termination=reason, solve_ns=elapsed)
    if reason == "Optimal":
        y = np.asarray(sol.get_primal_solution()[: 4 * steps]).reshape(-1, 4)
        choice = y.argmax(axis=1)
        if not np.allclose(y, np.eye(4)[choice], atol=1e-5, rtol=0):
            raise AssertionError("Invalid direction variables")
        command = "".join("RDLU"[d] for d in choice)
        if steps < optimum or not replay(p, command):
            raise AssertionError("Solution disagrees with the maze")
        result["commands"] = command
    elif reason == "Infeasible" and steps == optimum:
        raise AssertionError("A solution exists at the reference optimum")
    elif sol.get_error_status() != 0:
        raise RuntimeError(f"cuOpt failed with {reason}")
    # A time limit without a witness proves nothing about feasibility.
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--time-limit", type=int, default=60)
    args = parser.parse_args()
    if args.time_limit <= 0:
        parser.error("Expected a positive time limit")
    p = day10.parse(day10.EXAMPLE.split("\n\n")[0])
    (optimum,) = day10.solve(p, 2)
    # All shelters are along the bottom wall. Any shorter route could
    # be extended to exactly 20 broadcasts by repeatedly sending down.
    if optimum != 21 or not np.array_equal(p.moves[p.robots[:, 2], 1], p.robots[:, 2]):
        raise AssertionError("Expected the first public region")
    report = {
        "case": "first public region",
        "environment": {
            **day10.environment(False),
            "cuopt": version("cuopt-cu13"),
            "cudf": version("cudf-cu13"),
            "scipy": version("scipy"),
        },
        "reference_minimum": optimum,
        "time_limit_s": args.time_limit,
        "results": [
            check(p, steps, args.time_limit, optimum)
            for steps in (optimum - 1, optimum)
        ],
    }
    print(json.dumps(report, indent=2))
    if args.output:
        args.output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
