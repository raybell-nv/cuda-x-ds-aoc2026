# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = [
#   "numpy==2.4.6",
#   "scipy==1.18.1",
#   "pandas==3.0.6",
#   "cupy-cuda13x[ctk]==14.3.0",
#   "cudf-cu13==26.12.0",
#   "pylibcugraph-cu13==26.12.0",
#   "numba==0.64.0",
#   "cuda-toolkit==13.4.3",
#   "polars==2.1.0",
#   "cudf-polars-cu13==26.12.0",
#   "duckdb==2.0.1",
#   "pyarrow==26.0.1",
# ]
# ///
"""Run all days in one CUDA 13 environment with uv run benchmarks.py."""

import argparse
import json
import subprocess
import sys
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parent


def measure(folder, script, *args, pool=True):
    # Start each benchmark in a fresh process without changing Python packages.
    # cuDF and cuGraph in the solvers use an RMM device pool (see gpu_pool.py).
    # The query engines manage their own device memory, so they start without it.
    path = folder / f"{script}.json"
    launcher = [ROOT / "gpu_pool.py"] if pool else []
    subprocess.run(
        [sys.executable, *launcher, ROOT / f"{script}.py", *args, "--output", path],
        cwd=ROOT,
        check=True,
    )
    report = json.loads(path.read_text())
    if pool and "environment" in report:
        report["environment"]["rmm_memory_resource"] = "PoolMemoryResource"
    return report


def run_day1(folder):
    ids = ROOT / "inputs/day01.txt"
    day1 = measure(folder, "day01", "--gpu", "--input", ids)
    rarest = measure(folder, "day01_part2", ids)
    loading = measure(folder, "day01_io", ids, pool=False)
    polars = measure(folder, "day01_engines", "polars", pool=False)
    subprocess.run(
        [
            sys.executable,
            "-c",
            (
                'import duckdb; duckdb.sql("INSTALL httpfs; LOAD httpfs; SET http_timeout=900; '
                'INSTALL sirius; LOAD sirius; FROM sirius_status()").fetchall()'
            ),
        ],
        check=True,
    )
    duckdb = measure(folder, "day01_engines", "duckdb", pool=False)

    # Keep the original input separate from the public example and synthetic data.
    (actual,) = (row for row in day1["results"] if row["case"] == "input")
    day1["results"].remove(actual)
    if not actual["rows"] == rarest["rows"] == loading["rows"]:
        raise ValueError("Inconsistent Day 1 input lengths")
    for base, pl, sql in zip(
        day1["results"], polars["results"], duckdb["results"], strict=True
    ):
        if pl["parquet_sha256"] != sql["parquet_sha256"]:
            raise ValueError("Query engines read different Parquet files")
        for field in ("case", "rows", "answer"):
            if not base[field] == pl[field] == sql[field]:
                raise ValueError(f"Day 1 benchmarks disagree on {field}")

    timing = ("repeats", "median_us", "samples_ns")
    samples = actual["samples_ns"]
    puzzle = {
        "environment": day1["environment"],
        "rows": actual["rows"],
        "part1": {
            "repeats": day1["repeats"],
            "median_us": {
                name: median(times) / 1000 for name, times in samples.items()
            },
            "samples_ns": samples,
        },
        "part2": {k: rarest[k] for k in timing},
        "loading": {
            k: loading[k]
            for k in ("pyarrow", "file_bytes", "initial_write_ns", *timing)
        },
    }
    return {
        "day01-l4": day1,
        "day01-puzzle": puzzle,
        "day01-polars": polars,
        "day01-duckdb": duckdb,
    }


def run(folder, day=None):
    reports = run_day1(folder) if day in (None, 1) else {}
    for number in range(2, 13):
        if day is None or day == number:
            script = f"day{number:02d}"
            path = ROOT / "inputs" / f"{script}.txt"
            optional = ["--input", path] if path.is_file() else []
            # Day 2 captures CUDA graphs that allocate, which an RMM pool rejects.
            pool = number != 2
            reports[f"{script}-l4"] = measure(
                folder, script, "--gpu", *optional, pool=pool
            )
    return reports


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--day", type=int, choices=range(1, 13), help="Run one day only"
    )
    parser.add_argument("--output", type=Path, default=ROOT / "inputs/recheck")
    args = parser.parse_args()
    with TemporaryDirectory() as tmp:
        reports = run(Path(tmp), args.day)
    args.output.mkdir(parents=True, exist_ok=True)
    for name, report in reports.items():
        (args.output / f"{name}.json").write_text(json.dumps(report, indent=2) + "\n")
    print(f"Saved {len(reports)} reports in {args.output}")
