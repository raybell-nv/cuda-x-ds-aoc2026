# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = [
#   "numpy==2.4.6", "numba==0.64.0", "pandas==3.0.6", "scipy==1.18.1",
#   "cupy-cuda13x[ctk]==14.3.0", "cudf-cu13==26.12.0",
#   "pylibcugraph-cu13==26.12.0", "cuda-toolkit==13.4.3",
# ]
# ///
"""Time Part 1 from parsed host arrays through host answer. Run with uv run cudf_sweep.py DAY."""

import json
import sys
from math import prod
from pathlib import Path
from statistics import median
from time import perf_counter_ns
from types import SimpleNamespace

import numpy as np

import day01
import day04
import day05
import day11
import gpu_pool


def packed(row, x):
    """Encode a keypad and display as a single key for cuDF distinct."""
    import cudf
    import cupy as cp

    span, top = (int(v) + 1 for v in cp.stack([x.max(), row.max()]).get())
    if span > np.iinfo(np.int64).max // top:
        return day05.cudf_pairs(row, x)
    key = row * span + x
    if span * top <= 2**31:
        key = key.astype(cp.int32)
    keys = cudf.Series(key).unique().values.astype(cp.int64, copy=False)
    return keys // span, keys % span


def indexed(row, x):
    import cudf

    frame = cudf.DataFrame({"row": row, "x": x}).drop_duplicates()
    return frame["row"].values, frame["x"].values


def leaders(ids):
    import cudf
    import cupy as cp

    counts = cudf.Series(ids).value_counts(sort=False)
    idx = cp.argpartition(counts.values, -3)[-3:]
    return prod(counts.index.values[idx].get().tolist())


def cases(day):
    from data_processing import frequency_ids

    path = Path(f"inputs/day{day:02}.txt")
    if day == 1:
        import cudf
        import pandas as pd

        for n, k in [
            (1993, 0),
            (100000, 100),
            (1000000, 100),
            (1000000, 100000),
            (10000000, 1000000),
        ]:
            a = frequency_ids(n, k) if k else np.loadtxt(path, dtype=np.int64)
            yield (
                [len(a), len(np.unique(a))],
                {
                    "cpu": lambda a=a: prod(day01.dense_top_three(a)),
                    "pandas": lambda a=a: prod(day01.top_three(pd.Series(a))),
                    "old": lambda a=a: prod(day01.top_three(cudf.Series(a))),
                    "candidate": lambda a=a: leaders(a),
                },
            )
    elif day == 4:
        args = SimpleNamespace(
            input=path,
            sizes=[
                50000,
                100000,
                250000,
                500000,
                600000,
                700000,
                800000,
                900000,
                1000000,
                2000000,
                5000000,
            ],
            seed=2026,
        )
        for _, a, b, _ in day04.workloads(args, 1):
            yield (
                [len(a), len(b) - 1],
                {
                    "cpu": lambda a=a, b=b: day04.cpu_solve(a, b, 1),
                    "parallel": lambda a=a, b=b: day04.cpu_solve(
                        a, b, 1, parallel=True
                    ),
                    "old": lambda a=a, b=b: day04.grouped_solve(a, b),
                    "candidate": lambda a=a, b=b: day04.conflict_solve(a, b),
                    "cupy_unique": lambda a=a, b=b: day04.conflict_solve(
                        a, b, use_cudf=False
                    ),
                },
            )
    elif day == 5:
        for n in [1, 64, 1024, 4096, 16384, 65536, 262144]:
            a = (
                day05.synthetic(n, 2026)
                if n > 1
                else day05.parse(path.read_text())[None]
            )
            yield (
                [n],
                {
                    "cpu": lambda a=a: day05.serial_batch(a, 1),
                    "parallel": lambda a=a: day05.parallel_batch(a, 1),
                    "old": lambda a=a: int(day05.triples(a, indexed)[1].sum()),
                    "candidate": lambda a=a: int(day05.triples(a, packed)[1].sum()),
                    "ignore_index": lambda a=a: int(
                        day05.triples(a, day05.cudf_pairs)[1].sum()
                    ),
                },
            )


def run(day):
    import cupy as cp
    import numba

    numba.set_num_threads(4)
    report = {
        "day": day,
        "environment": day11.environment(True),
        "pool": gpu_pool.setup(),
        "results": [],
    }
    for shape, funcs in cases(day):
        expected = int(funcs["cpu"]())
        samples = {name: [] for name in funcs}
        for i in range(14):
            for name in list(funcs)[:: 1 if i % 2 else -1]:
                fn = funcs[name]
                start = perf_counter_ns()
                answer = fn()
                elapsed = perf_counter_ns() - start
                if answer != expected:
                    raise AssertionError((shape, name, answer, expected))
                if i >= 3:
                    samples[name].append(elapsed)
        cp.cuda.get_current_stream().synchronize()
        us = {k: median(v) / 1000 for k, v in samples.items()}
        print(shape, us, flush=True)
        report["results"].append(
            {"shape": shape, "answer": expected, "median_us": us, "samples_ns": samples}
        )
        Path(f"cudf{day}.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    run(int(sys.argv[1]))
