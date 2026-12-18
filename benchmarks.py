# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = [
#   "numpy==2.4.6",
#   "pandas==3.0.6",
#   "cupy-cuda13x[ctk]==14.3.0",
#   "cudf-cu13==26.12.0",
#   "numba==0.64.0",
#   "cuda-toolkit==13.4.3",
#   "polars==2.1.0",
#   "cudf-polars-cu13==26.12.0",
#   "duckdb==2.0.1",
#   "pyarrow==26.0.1",
# ]
# ///
"""Run both days in one CUDA 13 environment with uv run benchmarks.py."""

import argparse
import json
import subprocess
import sys
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parent


def measure(folder, script, *args):
    # Start each benchmark in a fresh process without changing Python packages.
    path = folder / f"{script}.json"
    subprocess.run(
        [sys.executable, ROOT / f"{script}.py", *args, "--output", path],
        cwd=ROOT,
        check=True,
    )
    return json.loads(path.read_text())


def run(folder):
    ids = ROOT / "inputs/day01.txt"
    day1 = measure(folder, "day01", "--gpu", "--input", ids)
    rarest = measure(folder, "day01_part2", ids)
    loading = measure(folder, "day01_io", ids)
    waypoints = ROOT / "inputs/day02.txt"
    optional = ["--input", waypoints] if waypoints.is_file() else []
    day2 = measure(folder, "day02", "--gpu", *optional)

    polars = measure(folder, "day01_engines", "polars")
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
    duckdb = measure(folder, "day01_engines", "duckdb")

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
        "day02-l4": day2,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "inputs/recheck")
    args = parser.parse_args()
    with TemporaryDirectory() as tmp:
        reports = run(Path(tmp))
    args.output.mkdir(parents=True, exist_ok=True)
    for name, report in reports.items():
        (args.output / f"{name}.json").write_text(json.dumps(report, indent=2) + "\n")
    print(f"Saved {len(reports)} reports in {args.output}")
