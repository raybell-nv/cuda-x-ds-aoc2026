# /// script
# requires-python = ">=3.12"
# dependencies = [
#   "numpy>=2,<3",
#   "pandas>=3,<4",
#   "pyarrow>=20",
#   "polars==2.1.0",
#   "cudf-polars-cu13==26.12.*",
#   "duckdb==2.0.1",
# ]
# ///
"""Run one Day 1 CPU/GPU pair per process on a CUDA 13 Linux host."""

import argparse
import hashlib
import json
import platform
import subprocess
from importlib.metadata import version
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory

import pyarrow as pa
import pyarrow.parquet as pq

from day01 import DEFAULT_SIZES, cpu_model, measure, reference, workloads


def polars_runner(env):
    import polars as pl

    gpu = pl.GPUEngine(raise_on_fail=True)
    env.update(
        polars=pl.__version__,
        cudf_polars=version("cudf-polars-cu13"),
        threads=pl.thread_pool_size(),
        raise_on_fail=True,
    )

    def solve(frame, engine):
        return (
            frame.group_by("id")
            .agg(pl.len().alias("n"))
            .sort("n", descending=True)
            .head(3)
            .collect(engine=engine)
            .get_column("id")
            .to_list()
        )

    def run(path, ids, expected, repeats):
        def scan(engine):
            return solve(pl.scan_parquet(path), engine)

        def memory(engine):
            return solve(pl.LazyFrame({"id": ids}), engine)

        return {
            "polars_cpu": measure(lambda: scan("in-memory"), expected, repeats),
            "polars_gpu": measure(lambda: scan(gpu), expected, repeats),
            "polars_memory_cpu": measure(
                lambda: memory("in-memory"), expected, repeats
            ),
            "polars_memory_gpu": measure(lambda: memory(gpu), expected, repeats),
        }, {"gpu_engine": "strict"}

    return run


def duckdb_connections(env):
    import duckdb

    # Use a separate database for the CPU baseline so it never loads Sirius.
    cpu = duckdb.connect()
    gpu = duckdb.connect()
    gpu.execute("LOAD sirius")
    status = gpu.execute("FROM sirius_status()")
    fields = [col[0] for col in status.description]
    info = dict(zip(fields, status.fetchone(), strict=True))
    if not (info["backend_loaded"] and info["gpu_execution"]):
        raise RuntimeError(f"Sirius GPU unavailable: {info}")
    gpu.execute("SET gpu_execution = false")
    gpu.execute("SET enable_duckdb_fallback = false")
    if gpu.execute("SELECT current_setting('enable_duckdb_fallback')").fetchone()[0]:
        raise RuntimeError("Sirius CPU fallback is enabled")
    versions = dict(
        gpu.execute(
            "SELECT extension_name, extension_version FROM duckdb_extensions() "
            "WHERE loaded AND extension_name LIKE 'sirius%'"
        ).fetchall()
    )
    env.update(
        duckdb=duckdb.__version__,
        threads=cpu.execute("SELECT current_setting('threads')").fetchone()[0],
        sirius_backend=info["backend"],
        sirius_version=versions[info["backend"]],
        sirius_loader=versions["sirius"],
        sirius_status=info,
        enable_duckdb_fallback=False,
    )

    return cpu, gpu


def verify_sirius(gpu, solve, expected):
    # Confirm a fresh completion for this exact query, outside the timer.
    # The log also contains the text of this SELECT. Match only the event.
    count_completions = (
        "SELECT count(*) FROM duckdb_logs WHERE type = 'Sirius' "
        "AND ends_with(message, 'Transparent GPU execution: query completed')"
    )
    gpu.execute("SET gpu_execution = false")
    gpu.execute("SET enable_logging = true")
    gpu.execute("SET logging_level = 'INFO'")
    before = gpu.execute(count_completions).fetchone()[0]
    gpu.execute("SET gpu_execution = true")
    probe = solve()
    if isinstance(probe, list):
        probe = sorted(probe)
    gpu.execute("SET gpu_execution = false")
    completions = gpu.execute(count_completions).fetchone()[0] - before
    gpu.execute("SET enable_logging = false")
    if completions != 1 or probe != expected:
        raise RuntimeError(f"Unverified Sirius execution: {completions=}, {probe=}")
    gpu.execute("SET gpu_execution = true")
    return completions


def duckdb_runner(env):
    cpu, gpu = duckdb_connections(env)

    def run(path, ids, expected, repeats):
        filename = str(path).replace("'", "''")
        sql = (
            f"SELECT id, count(*) AS n FROM read_parquet('{filename}') "
            "GROUP BY id ORDER BY n DESC LIMIT 3"
        )

        def solve(connection):
            return [row[0] for row in connection.execute(sql).fetchall()]

        completions = verify_sirius(gpu, lambda: solve(gpu), expected)
        return {
            "duckdb_cpu": measure(lambda: solve(cpu), expected, repeats),
            "sirius_gpu": measure(lambda: solve(gpu), expected, repeats),
        }, {"sirius_gpu_probe_completions": completions}

    return run


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("engine", choices=["polars", "duckdb"])
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--sizes", type=int, nargs="*", default=DEFAULT_SIZES)
    parser.add_argument("--input", type=Path)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--repeats", type=int, default=11)
    args = parser.parse_args()
    if args.repeats < 1 or any(size < 1000 for size in args.sizes):
        parser.error("Use at least one repeat and at least 1000 synthetic IDs.")

    env = {
        "cpu": cpu_model(),
        "gpu": subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"], text=True
        ).strip(),
        "python": platform.python_version(),
        "pyarrow": pa.__version__,
        "numpy": version("numpy"),
    }
    run = polars_runner(env) if args.engine == "polars" else duckdb_runner(env)
    print(env, flush=True)
    results = []
    with TemporaryDirectory() as tmp:
        for i, (case, ids) in enumerate(workloads(args)):
            expected = reference(ids)
            path = Path(tmp) / f"ids-{i}.parquet"
            pq.write_table(
                pa.table({"id": ids}), path, compression="NONE", use_dictionary=False
            )
            # Both collectors materialize all three winning IDs on the host.
            samples, check = run(path, ids, expected, args.repeats)
            medians = {k: median(v) / 1e6 for k, v in samples.items()}
            print(case, ids.size, medians, check, flush=True)
            results.append(
                {
                    "case": case,
                    "rows": ids.size,
                    "answer": expected[0] * expected[1] * expected[2],
                    "parquet_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                    "verification": check,
                    "median_ms": medians,
                    "samples_ns": samples,
                }
            )
    report = {
        "environment": env,
        "seed": args.seed,
        "repeats": args.repeats,
        "results": results,
    }
    args.output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
