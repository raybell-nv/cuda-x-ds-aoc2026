# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = [
#   "numpy==2.4.6", "numba==0.64.0", "pandas==3.0.6", "scipy==1.18.1",
#   "cupy-cuda13x[ctk]==14.3.0", "cudf-cu13==26.12.0",
#   "pylibcugraph-cu13==26.12.0", "cuda-toolkit==13.4.3",
# ]
# ///
"""Compare remaining puzzle library paths with the original checkout."""

import argparse
import importlib
import json
from functools import partial
from pathlib import Path

import numpy as np

import day11
import gpu_pool
from vroom import load, measure


def workloads(day, module):
    path = Path(__file__).parent / "inputs" / f"day{day:02d}.txt"
    text = path.read_text() if path.exists() else None
    if day == 1:
        from data_processing import frequency_ids

        if text:
            yield "input", 1, np.loadtxt(path, dtype=np.int64)
        yield "synthetic_10m_1m_keys", 1, frequency_ids(10_000_000, 1_000_000)
    elif day == 2:
        for case, ranks in [("input", module.encode(text.encode()))] + [
            (
                f"synthetic_{n}",
                np.random.default_rng(2026).integers(0, 6, n, dtype=np.uint8),
            )
            for n in (1_000, 4096, 4097, 1_000_000, 100_000_000)
        ]:
            for part in (1, 2):
                yield case, part, ranks
    elif day == 3:
        boards = [
            ("input", module.parse_grid(text)),
            ("synthetic_256", np.random.default_rng(2026).random((256, 256)) < 0.12),
        ]
        for case, board in boards:
            for part in (1, 2):
                yield case, part, board
        yield (
            "synthetic_1024",
            1,
            np.random.default_rng(2026).random((1024, 1024)) < 0.12,
        )
    elif day == 4:
        from types import SimpleNamespace

        args = SimpleNamespace(input=path, sizes=[500_000, 2_000_000], seed=2026)
        for case, symbols, offsets, _ in module.workloads(args, 1):
            yield f"{case}_{len(symbols)}", 1, (symbols, offsets)
    elif day == 5:
        for case, batch in [
            ("input", module.parse(text)[None]),
            ("synthetic_256", module.synthetic(256, 2026)),
        ]:
            for part in (1, 2):
                yield case, part, batch
    elif day == 6:
        for size in (81, 321):
            ids, edges, anchors, target, answers = module.synthetic(size, 2026)
            for part in (1, 2):
                yield f"synthetic_{size}", part, (ids, edges, anchors, target, answers)
    elif day == 7:
        for part in (1, 2):
            rows, n = module.parse(text, module.TARGETS[part - 1])
            yield "input", part, (rows[None], n)
            rows, n, _ = module.synthetic(part, 1024, 2026)
            yield "synthetic_1024", part, (rows, n)
    elif day == 8:
        seed, start, length = module.parse(text)
        for case, data in [
            ("input", (seed, start, length)),
            ("synthetic_4m", ("abcdefgh", 1500, 4_194_304)),
        ]:
            for part in (1, 2):
                s, begin, count = data
                yield case, part, (s, begin + (10**14 if part == 2 else 0), count)
    elif day == 10:
        for case, data in [
            ("input", module.parse(text)),
            ("synthetic_1024", module.synthetic(1024, np.random.default_rng(2026))),
        ]:
            for part in (1, 2):
                yield case, part, data
    elif day == 12:
        _, routes, costs = module.prepare(*module.parse(text))
        yield "input", 1, (routes, costs)
        for size in (512, 32768):
            yield f"synthetic_{size}", 1, module.synthetic(size, 2026)


def solver(day, module, part, data, cp):
    if day == 1:
        import cudf

        def solve():
            return sorted(module.top_three(cudf.Series(data)))

        return solve
    if day == 2:
        return partial(
            module.distance if part == 1 else module.rearranged_distance, data, cp
        )
    if day == 3:
        return (
            partial(module.numpy_count, data, cp)
            if part == 1
            else partial(module.library_rotated, data)
        )
    if day == 4:
        return partial(module.cudf_solve, *data)
    if day == 5:
        return (
            partial(module.cudf_solve, data)
            if part == 1
            else partial(module.cupy_solve, data, part)
        )
    if day == 6:
        ids, edges, anchors, target, _ = data
        return lambda: module.GraphSolver(ids, edges, part, anchors, target).solve()
    if day == 7:
        rows, n = data
        gpu = module.LibrarySolver(rows, n)
        return partial(gpu.solve, rows)
    if day == 8:
        return partial(module.library_solve, *data)
    if day == 10:
        return partial(module.library_solve, data, part)
    if day == 12:
        routes, costs = data
        gpu = module.Gpu(routes, costs)
        return partial(gpu.solve, routes, costs, module.LEVELS, columns=True)
    raise ValueError(day)


def expected(day, module, part, data):
    if day == 1:
        return module.reference(data)
    if day == 2:
        return (module.distance if part == 1 else module.rearranged_distance)(data)
    if day == 3:
        return module.sparse_count(data) if part == 1 else module.parallel_rotated(data)
    if day == 4:
        return module.cpu_solve(*data, 1)
    if day == 5:
        return int(module.serial_batch(data, part))
    if day == 6:
        return data[-1][part - 1]
    if day == 7:
        rows, n = data
        return np.array([module.cpu_solve(row, n) for row in rows])
    if day == 8:
        return module.cpu_solve(*data)
    if day == 10:
        return module.solve(data, part)
    if day == 12:
        return module.serial(*data, module.LEVELS)
    raise ValueError(day)


def run(args):
    import cupy as cp

    pool = gpu_pool.setup()
    report = {
        "environment": {**day11.environment(True), **pool},
        "warmups": 3,
        "repeats": args.repeats,
        "results": [],
    }
    for day in args.days:
        before = load(args.baseline, day)
        after = importlib.import_module(f"day{day:02d}")
        for case, part, data in workloads(day, after):
            print("START", day, case, part, flush=True)
            try:
                answer = expected(day, after, part, data)
                methods = {
                    "baseline": solver(day, before, part, data, cp),
                    "candidate": solver(day, after, part, data, cp),
                }
                row = {
                    "day": day,
                    "case": case,
                    "part": part,
                    **measure(
                        methods, answer, args.repeats, cp.cuda.runtime.deviceSynchronize
                    ),
                }
                print(
                    "DONE",
                    day,
                    case,
                    part,
                    row["median_us"],
                    row["speedup"],
                    flush=True,
                )
            except (
                AssertionError,
                ValueError,
                RuntimeError,
                TypeError,
                IndexError,
                MemoryError,
            ) as exc:
                row = {"day": day, "case": case, "part": part, "error": repr(exc)}
                print("FAILED", row, flush=True)
            report["results"].append(row)
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(json.dumps(report, indent=2) + "\n")
    if any("error" in row for row in report["results"]):
        raise SystemExit("Some experiments failed; inspect the saved report")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", required=True, type=Path)
    parser.add_argument(
        "--days",
        nargs="+",
        type=int,
        required=True,
        choices=(1, 2, 3, 4, 5, 6, 7, 8, 10, 12),
    )
    parser.add_argument("--repeats", type=int, default=11)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("repeats must be positive")
    run(args)
