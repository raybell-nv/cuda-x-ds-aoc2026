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
from collections import deque
from importlib.metadata import version
from itertools import combinations
from pathlib import Path
from time import perf_counter_ns

import numpy as np
from scipy.sparse import coo_matrix

import day10


def pair_systems(p):
    """Synchronized robot pairs strengthen the continuous-flow relaxation.

    This constructs transitions, not a joint search over all robots. Charge
    construction to the reported model time as well as reporting solve time.
    """
    for i, j in combinations(range(len(p.robots)), 2):
        rooms = []
        for k in (i, j):
            base, start, goal, _ = p.robots[k]
            end = p.robots[k + 1, 0] if k + 1 < len(p.robots) else len(p.moves)
            rooms.append((p.moves[base:end] - base, start - base, goal - base))
        (a, start_a, goal_a), (b, start_b, goal_b) = rooms
        moves = (a[:, None, :] * len(b) + b[None, :, :]).reshape(-1, 4)
        yield moves, start_a * len(b) + start_b, goal_a * len(b) + goal_b


def directed_distances(moves, origin, reverse=False):
    edges = [[] for _ in moves]
    for cell, targets in enumerate(moves):
        for target in targets:
            edges[target if reverse else cell].append(cell if reverse else target)
    distances = np.full(len(moves), len(moves) + 1, dtype=np.int32)
    distances[origin] = 0
    queue = deque([origin])
    while queue:
        cell = queue.popleft()
        for target in edges[cell]:
            if distances[target] > distances[cell] + 1:
                distances[target] = distances[cell] + 1
                queue.append(target)
    return distances


def formulation(p, steps, *, pairwise=False):
    """Continuous unit flow for each robot, linked by four binary choices per step."""
    if len(p.regions) != 1 or steps < 1:
        raise ValueError("Expected one region and a positive step count")
    systems = []
    for i, (base, start, goal, _) in enumerate(p.robots):
        end = p.robots[i + 1, 0] if i + 1 < len(p.robots) else len(p.moves)
        systems.append((p.moves[base:end] - base, start - base, goal - base))
    if pairwise and len(systems) > 1:
        systems = list(pair_systems(p))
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
    for moves, start, goal in systems:
        from_start = directed_distances(moves, start)
        to_goal = directed_distances(moves, goal, reverse=True)
        # Each robot must use exactly the same direction, even for a blocked move.
        links = len(rhs)
        rhs.extend([0.0] * binary)
        for k in range(binary):
            put(links + k, k, -1)
        nodes = {}
        for t in range(steps + 1):
            for cell in range(len(moves)):
                if from_start[cell] <= t and to_goal[cell] <= steps - t:
                    nodes[t, cell] = len(rhs)
                    rhs.append(1.0 if t == 0 else -1.0 if t == steps else 0.0)
        for (t, cell), row in nodes.items():
            if t == steps:
                continue
            for d, target in enumerate(moves[cell]):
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


def model_for(p, steps, *, pairwise=False):
    from cuopt import linear_programming as lp

    a, rhs, binary = formulation(p, steps, pairwise=pairwise)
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


def check(p, steps, limit, optimum, *, pairwise=False):
    from cuopt import linear_programming as lp

    build_start = perf_counter_ns()
    model, result = model_for(p, steps, pairwise=pairwise)
    build_ns = perf_counter_ns() - build_start
    settings = lp.SolverSettings()
    settings.set_parameter("time_limit", limit)
    start = perf_counter_ns()
    sol = lp.Solve(model, settings)
    elapsed = perf_counter_ns() - start
    reason = sol.get_termination_reason()
    result.update(
        steps=steps,
        termination=reason,
        model_ns=build_ns,
        solve_ns=elapsed,
        total_ns=build_ns + elapsed,
    )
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
    parser.add_argument(
        "--pairwise",
        action="store_true",
        help="Strengthen the model with synchronized robot pairs",
    )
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
        "formulation": "pairs" if args.pairwise else "individual",
        "results": [
            check(p, steps, args.time_limit, optimum, pairwise=args.pairwise)
            for steps in (optimum - 1, optimum)
        ],
    }
    print(json.dumps(report, indent=2))
    if args.output:
        args.output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
