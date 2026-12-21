# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = [
#   "numpy==2.4.6", "numba==0.64.0", "pandas==3.0.6",
#   "cudf-cu13==26.12.0", "cupy-cuda13x[ctk]==14.3.0",
#   "cuvs-cu13==26.12.0", "libcuvs-cu13==26.12.0", "cuda-toolkit==13.4.3",
# ]
# ///
"""Run uv run cuvs_sweep.py 1, 2 (Day 1 parts), or 4 (barcode periods)."""

import json
import sys
from importlib.metadata import version
from math import prod
from pathlib import Path
from statistics import median
from time import perf_counter_ns
from types import SimpleNamespace

import numpy as np
from numba import njit

import day01_selection as sel
import day04
import gpu_pool


def rare_ids(keys):
    # Three rare leaders, with 10 observations for every other key.
    rng = np.random.default_rng(2026)
    labels = rng.permutation(np.arange(1, keys + 1, dtype=np.int64))
    counts = np.full(keys, 10)
    counts[:3] = [1, 2, 3]
    ids = np.repeat(labels, counts)
    rng.shuffle(ids)
    return ids, sorted(labels[:3].tolist())


def trials(fn, expected, results):
    samples = {k: [] for k in fn}
    order = list(fn)
    for i in range(14):
        for name in order:
            solve = fn[name]
            t = perf_counter_ns()
            value = solve()
            elapsed = perf_counter_ns() - t
            if value != expected:
                raise AssertionError((name, value, expected))
            if i >= 3:
                samples[name].append(elapsed)
        order = order[1:] + order[:1]
    results["samples_ns"] = samples
    results["median_us"] = {k: median(v) / 1000 for k, v in samples.items()}
    print(results["size"], results["median_us"], flush=True)


@njit
def cpu_top(a, bins, rare):
    counts = np.zeros(bins, np.int32)
    for v in a:
        counts[v] += 1
    top = np.full(3, -1, np.int64)
    scores = np.full(3, -len(a) - 1, np.int64)
    for k, c in enumerate(counts):
        if not c:
            continue
        score = -c if rare else c
        if score > scores[2]:
            j = 2
            while j and score > scores[j - 1]:
                scores[j] = scores[j - 1]
                top[j] = top[j - 1]
                j -= 1
            scores[j] = score
            top[j] = k
    return top


def ids_case(a, rare, expected):
    import cupy as cp

    # Both processors start with validated IDs and the domain size.
    bins = int(a.max()) + 1
    if len(a) > 2**24 or a.min() < 0 or bins > 2000000:
        raise ValueError("Expected a small dense domain and exact float32 counts")
    counts = cp.empty(bins, cp.int32)
    scores = cp.empty(bins, cp.float32)
    selector = sel.CuvsMinThree(scores)
    device = cp.asarray(a)
    compact = a.astype(np.int32)

    def answer(keys):
        return sorted(keys), prod(keys)

    def cpu():
        freq = np.bincount(a, minlength=bins)
        if rare:
            freq[freq == 0] = len(a) + 1
            return answer(np.argpartition(freq, 2)[:3].tolist())
        return answer(np.argpartition(freq, -3)[-3:].tolist())

    def solve(method, resident, host=a):
        x = device if resident else cp.asarray(host)
        if method == "original":
            freq = cp.bincount(x, minlength=bins)
            if rare:
                return answer(
                    cp.argpartition(cp.where(freq == 0, len(a) + 1, freq), 2)[
                        :3
                    ].tolist()
                )
            return answer(cp.argpartition(freq, -3)[-3:].tolist())
        counts.fill(0)
        cp.add.at(counts, x, 1)
        if rare:
            scores[:] = cp.where(
                counts == 0, cp.float32(cp.inf), counts.astype(cp.float32)
            )
        else:
            cp.negative(counts, out=scores)
        if method == "cuvs":
            keys = selector.positions()
        elif method == "min":
            keys = cp.empty(3, cp.int64)
            for i in range(3):
                k = scores.argmin()
                keys[i] = k
                scores[k] = cp.inf
        else:
            keys = cp.argpartition(scores, 2)[:3]
        return answer(keys.tolist())

    methods = {"numpy": cpu, "numba": lambda: answer(cpu_top(a, bins, rare).tolist())}
    for method in ["original", "partition", "min", "cuvs"]:
        for resident in (False, True):
            methods[method + ("_resident" if resident else "")] = (
                lambda method=method, resident=resident: solve(method, resident)
            )
    methods["numba32"] = lambda: answer(cpu_top(compact, bins, rare).tolist())
    for key in ("cuvs", "min", "partition"):
        methods[key + "32"] = lambda key=key: solve(key, False, compact)
    row = {"size": len(a), "bins": bins, "ids": expected}
    trials(methods, answer(expected), row)
    return row


def barcode_case(a, b, expected):
    import cupy as cp

    width = int(np.diff(b).max())
    scores = cp.empty((len(b) - 1, width), cp.float32)
    selector = sel.CuvsMinK(scores, 1)
    periods = cp.arange(1, width + 1, dtype=cp.float32)

    def select(valid):
        scores[:] = cp.where(valid, periods, cp.float32(width + 1))
        return len(scores) + int(selector.positions().sum())

    row = {"size": len(a), "rows": len(b) - 1, "width": width}
    try:
        select(cp.ones_like(scores, dtype=cp.bool_))
    except RuntimeError as exc:
        if "only supports a single row" not in str(exc):
            raise
        row["batch_error"] = exc.args[0].decode().splitlines()[0]
        selectors = [sel.CuvsMinK(scores[i : i + 1], 1) for i in range(len(scores))]

        def select(valid):
            scores[:] = cp.where(valid, periods, cp.float32(width + 1))
            return len(scores) + int(
                cp.concatenate([item.positions() for item in selectors]).sum()
            )

    trials(
        {
            "cpu": lambda: day04.cpu_solve(a, b, 1),
            "parallel": lambda: day04.cpu_solve(a, b, 1, parallel=True),
            "cupy": lambda: day04.conflict_solve(a, b, use_cudf=False),
            "cuvs": lambda: day04.conflict_solve(a, b, use_cudf=False, select=select),
        },
        expected,
        row,
    )
    return row


def run(case):
    import cupy as cp
    import numba

    numba.set_num_threads(4)
    report = {
        "case": case,
        "gpu": cp.cuda.runtime.getDeviceProperties(0)["name"].decode(),
        "cupy": cp.__version__,
        "cuvs": version("cuvs-cu13"),
        "pool": gpu_pool.setup(),
        "results": [],
    }
    with cp.cuda.Stream(non_blocking=True):
        if case == 4:
            args = SimpleNamespace(
                input=Path("inputs/day04.txt"),
                sizes=[],
                seed=2026,
            )
            for _, a, b, expected in day04.workloads(args, 1):
                report["results"].append(barcode_case(a, b, expected))
        else:
            a = np.loadtxt("inputs/day01.txt", dtype=np.int64)
            report["results"].append(
                ids_case(a, case == 2, sel.rarest(a) if case == 2 else sel.reference(a))
            )
            for k in [1000, 10000, 50000, 100000, 250000, 500000, 1000000]:
                a, expected = (
                    rare_ids(k)
                    if case == 2
                    else (sel.frequency_ids(10 * k, k), [1, 2, 3])
                )
                report["results"].append(ids_case(a, case == 2, expected))
    Path(f"vs{case}.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    run(int(sys.argv[1]))
