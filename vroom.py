# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = [
#   "numpy==2.4.6", "numba==0.64.0", "scipy==1.18.1",
#   "cupy-cuda13x[ctk]==14.3.0", "cudf-cu13==26.12.0",
#   "pylibcugraph-cu13==26.12.0", "cuda-toolkit==13.4.3",
# ]
# ///
"""Compare library solvers against a saved checkout on the same GPU.

Example: uv run vroom.py --baseline /path/to/original --day 11 --output report.json
Uploads and result downloads are timed. Construction and compilation are warmed
up first. Baseline and candidate alternate order, and every answer is checked.
"""

import argparse
import importlib.util
import json
import sys
from functools import partial
from importlib.metadata import version
from pathlib import Path
from statistics import median
from time import perf_counter_ns

import numpy as np

import day09
import day11
import gpu_pool


def load(folder, day):
    name = f"baseline_day{day:02d}"
    spec = importlib.util.spec_from_file_location(name, folder / f"day{day:02d}.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def measure(methods, expected, repeats, sync):
    samples = {name: [] for name in methods}
    names = list(methods)
    for trial in range(3 + repeats):
        for name in names:
            sync()
            start = perf_counter_ns()
            result = methods[name]()
            sync()
            elapsed = perf_counter_ns() - start
            np.testing.assert_array_equal(result, expected, err_msg=name)
            if trial >= 3:
                samples[name].append(elapsed)
        names.reverse()
    times = {name: median(ns) / 1000 for name, ns in samples.items()}
    return {
        "median_us": times,
        "speedup": times["baseline"] / times["candidate"],
        "samples_ns": samples,
    }


def cases(day):
    root = Path(__file__).resolve().parent
    path = root / "inputs" / f"day{day:02d}.txt"
    if day == 11:
        yield "example", day11.parse(day11.EXAMPLE)[None]
        if path.exists():
            yield "input", day11.parse(path.read_text())[None]
        for size in (512, 32768):
            yield f"synthetic_{size}", day11.synthetic(size, 2026)
    else:
        yield "example", day09.parse(day09.EXAMPLE)
        if path.exists():
            yield "input", day09.parse(path.read_text())
        for size in (192, 768, 1536):
            board, _, _ = day09.synthetic(size, np.random.default_rng(2026))
            yield f"synthetic_{size}", board


def run(args):
    import cupy as cp

    baseline = load(args.baseline, args.day)
    pool = gpu_pool.setup()
    report = {
        "environment": {
            **day11.environment(True),
            **pool,
            "rmm": version("rmm-cu13"),
        },
        "day": args.day,
        "baseline_path": str(args.baseline),
        "warmups": 3,
        "repeats": args.repeats,
        "timing": "host input to host answer, construction excluded",
        "results": [],
    }
    sync = cp.cuda.runtime.deviceSynchronize
    for case, batch in cases(args.day):
        if args.day == 11:
            before, after = baseline.Gpu(batch), day11.Gpu(batch)
            parts = (1, 2)
        else:
            before, after = baseline.Library(batch.shape), day09.Library(batch.shape)
            parts = (1, 2)
        for part in parts:
            if args.day == 11:
                expected = day11.cpu(batch, part)
                methods = {
                    "baseline": partial(before.solve, batch, part, columns="cupy"),
                    "candidate": partial(after.solve, batch, part, columns="cupy"),
                }
            else:
                expected = day09.solve(batch, part)
                methods = {
                    "baseline": partial(before.solve, batch, part),
                    "candidate": partial(after.solve, batch, part),
                }
            row = {
                "case": case,
                "shape": list(batch.shape),
                "part": part,
                **measure(methods, expected, args.repeats, sync),
            }
            report["results"].append(row)
            print(case, part, row["median_us"], row["speedup"], flush=True)
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", required=True, type=Path)
    parser.add_argument("--day", required=True, type=int, choices=(9, 11))
    parser.add_argument("--repeats", type=int, default=21)
    parser.add_argument("--output", required=True, type=Path)
    arguments = parser.parse_args()
    if arguments.repeats < 1:
        parser.error("repeats must be positive")
    run(arguments)
