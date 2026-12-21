# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = [
#   "cuopt-cu13==26.10.1", "cudf-cu13==26.10.2", "numpy==2.4.6",
#   "numba==0.64.0", "scipy==1.18.1", "cuda-toolkit==13.4.3",
# ]
# ///
"""Alternate individual and pair-flow cuOpt models, retaining time limits."""

import argparse
import json
from pathlib import Path

import day10
import day10_cuopt


def run(args):
    problem = day10.parse(day10.EXAMPLE.split("\n\n")[0])
    (optimum,) = day10.solve(problem, 2)
    report = {
        "warmups": 1,
        "repeats": args.repeats,
        "time_limit_s": args.time_limit,
        "note": "Pair models were resolved in CPU presolve in the recorded L4 run.",
        "results": [],
    }
    for trial in range(args.repeats + 1):
        cases = [(False, optimum), (True, optimum), (True, optimum - 1)]
        if trial % 2:
            cases.reverse()
        for pairwise, steps in cases:
            row = day10_cuopt.check(
                problem, steps, args.time_limit, optimum, pairwise=pairwise
            )
            expected = "Infeasible" if steps < optimum else "Optimal"
            if pairwise and row["termination"] != expected:
                raise AssertionError(row)
            row.update(trial=trial, pairwise=pairwise)
            if trial:
                report["results"].append(row)
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repeats", type=int, default=7)
    parser.add_argument("--time-limit", type=int, default=5)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if args.repeats < 1 or args.time_limit < 1:
        parser.error("repeats and time-limit must be positive")
    run(args)
