# /// script
# requires-python = ">=3.12"
# dependencies = [
#   "numpy>=2,<3",
#   "pandas>=3,<4",
# ]
# ///
"""Advent of Code 2026, Day 1, Part 1. See README.md for cuDF and CuPy setup."""

import argparse
import json
import platform
from collections import Counter
from math import prod
from pathlib import Path
from statistics import median
from time import perf_counter_ns

import numpy as np
import pandas as pd

DEFAULT_SIZES = [
    1_000, 10_000, 100_000, 1_000_000, 3_000_000, 10_000_000, 30_000_000, 100_000_000
]


def top_three(series):
    """Use the same operation on a native pandas or cuDF Series."""
    return series.value_counts().index[:3].to_numpy().tolist()


def dense_top_three(ids, xp=np):
    """Use the same histogram and top-three selection with NumPy and CuPy."""
    counts = xp.bincount(ids)
    return xp.argpartition(counts, -3)[-3:].tolist()


def sparse_top_three(ids, xp=np):
    values, counts = xp.unique(ids, return_counts=True)
    return values[xp.argpartition(counts, -3)[-3:]].tolist()


def reference(ids):
    common = Counter(map(int, ids)).most_common(4)
    if len(common) < 3 or (len(common) == 4 and common[2][1] == common[3][1]):
        raise ValueError(
            "The input must have an unambiguous set of three most frequent IDs."
        )
    return sorted(key for key, _ in common[:3])


def workloads(args):
    # The public example's frequency table, independent of input order.
    yield (
        "example",
        np.repeat(
            np.array([57, 43, 76, 78, 45, 55], dtype=np.int64), [6, 5, 4, 3, 2, 1]
        ),
    )
    if args.input:
        data = np.loadtxt(args.input, dtype=np.int64, ndmin=2)
        if data.shape[1] != 1:
            raise ValueError("Expected one integer ID per line.")
        yield "input", data[:, 0]
    for n in args.sizes:
        rng = np.random.default_rng(args.seed)
        ids = rng.integers(4, 101, size=n, dtype=np.int64)
        ids[: n // 10] = 1
        ids[n // 10 : n * 18 // 100] = 2
        ids[n * 18 // 100 : n * 24 // 100] = 3
        rng.shuffle(ids)
        yield "synthetic", ids


def measure(solve, expected, repeats, sync=None):
    times = []
    for trial in range(repeats + 1):
        if sync:
            sync()
        start = perf_counter_ns()
        winners = solve()
        answer = prod(winners)
        if sync:
            sync()
        elapsed = perf_counter_ns() - start
        if sorted(winners) != expected or answer != prod(expected):
            raise AssertionError(f"Expected {expected}, got {winners}")
        if trial:  # Exclude the warm-up.
            times.append(elapsed)
    return times


def benchmark(ids, expected, repeats, gpu, array_solver):
    timings = {
        "pandas": measure(
            lambda: top_three(pd.Series(ids, copy=False)), expected, repeats
        ),
        "numpy": measure(lambda: array_solver(ids), expected, repeats),
    }
    if gpu:
        import cudf
        import cupy as cp

        sync = cp.cuda.Device().synchronize
        timings["cudf"] = measure(
            lambda: top_three(cudf.Series(ids)), expected, repeats, sync
        )
        gpu_series = cudf.Series(ids)
        timings["cudf_resident"] = measure(
            lambda: top_three(gpu_series), expected, repeats, sync
        )
        timings["cupy"] = measure(
            lambda: array_solver(cp.asarray(ids), cp), expected, repeats, sync
        )
        gpu_array = cp.asarray(ids)
        timings["cupy_resident"] = measure(
            lambda: array_solver(gpu_array, cp), expected, repeats, sync
        )
        # Count the CPU conversion as well as the smaller host-to-device copy.
        # The ID range is checked once, like the choice of histogram vs. unique.
        if ids.min() >= 0 and ids.max() <= 255:
            timings["cupy_packed"] = measure(
                lambda: dense_top_three(cp.asarray(ids.astype(np.uint8)), cp),
                expected,
                repeats,
                sync,
            )
    return timings


def cpu_model():
    if platform.system() == "Linux":
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                return line.partition(":")[2].strip()
    return platform.processor() or platform.machine()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input", type=Path, help="Optional private file with one ID per line"
    )
    parser.add_argument(
        "--sizes",
        type=int,
        nargs="*",
        default=DEFAULT_SIZES,
        help="Synthetic row counts (at least 1000). Pass no values to skip.",
    )
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--repeats", type=int, default=11)
    parser.add_argument(
        "--gpu", action="store_true", help="Also run native cuDF and CuPy on CUDA"
    )
    parser.add_argument(
        "--output", type=Path, help="Write metadata and raw timings as JSON"
    )
    args = parser.parse_args()
    if args.repeats < 1 or any(n < 1000 for n in args.sizes):
        parser.error(
            "Use at least one repeat and at least 1000 rows per synthetic case."
        )

    env = {
        "platform": platform.platform(),
        "cpu": cpu_model(),
        "python": platform.python_version(),
        "numpy": np.__version__,
        "pandas": pd.__version__,
    }
    if args.gpu:
        import cudf
        import cupy as cp

        device = cp.cuda.runtime.getDeviceProperties(cp.cuda.Device().id)
        env.update(
            gpu=device["name"].decode(),
            cudf=cudf.__version__,
            cupy=cp.__version__,
            cuda_driver=cp.cuda.runtime.driverGetVersion(),
            cuda_runtime=cp.cuda.runtime.runtimeGetVersion(),
        )
    print(env)
    results = []
    for label, ids in workloads(args):
        try:
            expected = reference(ids)
        except ValueError as exc:
            parser.error(str(exc))
        # Avoid allocating a huge dense histogram for sparse personal inputs.
        dense = ids.min() >= 0 and ids.max() < max(1024, ids.size)
        array_solver = dense_top_three if dense else sparse_top_three
        if label == "example" and prod(expected) != 186276:
            raise AssertionError("Incorrect example answer")
        times = benchmark(ids, expected, args.repeats, args.gpu, array_solver)
        medians = {key: median(values) / 1e6 for key, values in times.items()}
        print(f"{label:9} {ids.size:>12,} rows  answer={prod(expected)}")
        print("  " + "  ".join(f"{key}={ms:.6f} ms" for key, ms in medians.items()))
        if args.gpu:
            print(
                f"  Speedup including upload: cuDF vs pandas {medians['pandas'] / medians['cudf']:.3f}x, "
                f"cuDF vs NumPy {medians['numpy'] / medians['cudf']:.3f}x, "
                f"CuPy vs NumPy {medians['numpy'] / medians['cupy']:.3f}x"
            )
            if "cupy_packed" in medians:
                ratio = medians["numpy"] / medians["cupy_packed"]
                print(
                    f"  CuPy vs NumPy including uint8 conversion and upload: {ratio:.3f}x"
                )
        results.append(
            {
                "case": label,
                "rows": ids.size,
                "answer": prod(expected),
                "array_method": "bincount" if dense else "unique",
                "median_ms": medians,
                "samples_ns": times,
            }
        )
    if args.output:
        report = {
            "environment": env,
            "seed": args.seed,
            "repeats": args.repeats,
            "results": results,
        }
        args.output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
