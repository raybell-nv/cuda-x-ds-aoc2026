# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = [
#   "numpy==2.4.6", "numba==0.64.0", "pandas==3.0.6", "pyarrow==26.0.1",
#   "cudf-cu13==26.12.0", "cuda-toolkit==13.4.3",
#   "polars==2.1.0", "cudf-polars-cu13==26.12.0", "duckdb==2.0.1",
# ]
# ///
"""Compare CPU and GPU queries on the same existing Parquet files."""

import argparse
import hashlib
import json
import math
import os
import platform
import subprocess
import sys
from functools import partial
from importlib.metadata import version
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
from time import perf_counter_ns
from types import SimpleNamespace

import numpy as np
from numba import njit

import barcode_query
import day05

ROOT = Path(__file__).resolve().parent
ENGINES = (
    "pandas",
    "cudf",
    "cudf_pandas",
    "polars_cpu",
    "polars_gpu",
    "duckdb",
    "sirius",
)
ALLOCATOR_CHECKS = ("cudf_pool", "cudf_pandas_cuda", "cudf_pandas_pool")
SEED = 2026
WARMUPS = 2


def frequency_ids(rows, keys):
    """Keep the three leaders and their positions fixed while varying cardinality."""
    tail = rows * 24 // 100
    if keys < 100 or keys - 3 > rows - tail:
        raise ValueError("Too few rows for the requested number of keys")
    ids = np.arange(rows, dtype=np.int64)
    ids[tail:] = ids[tail:] % (keys - 3) + 4
    ids[: rows // 10] = 1
    ids[rows // 10 : rows * 18 // 100] = 2
    ids[rows * 18 // 100 : tail] = 3
    np.random.default_rng(SEED).shuffle(ids)
    return ids


@njit
def enumerate_values(rows):
    base = rows.shape[1] + 1
    stride = base**3
    values = np.empty(len(rows) * stride, dtype=np.int64)
    for k, buttons in enumerate(rows):
        for code in range(stride):
            x = 0
            digits = code
            for _ in range(3):
                key = digits % base
                if key:
                    x = day05.press(x, buttons[key - 1])
                digits //= base
            values[k * stride + code] = x
    return values


def display_table(batch):
    """Materialize all zero-to-three-press outcomes, including duplicates."""
    values = enumerate_values(batch)
    keypad = np.repeat(np.arange(len(batch), dtype=np.int32), len(values) // len(batch))
    return {"displays": {"keypad": keypad, "val": values}}


def cases(quick):
    import day01
    import day04

    ids = np.loadtxt(ROOT / "inputs/day01.txt", dtype=np.int64)
    yield (
        1,
        "input",
        {"ids": {"id": ids}},
        day01.reference(ids),
        {"keys": len(set(ids))},
    )
    # Two series: few distinct IDs, and many (a tenth of the rows, at most 1M).
    sweep = [(n, 100) for n in (100_000, 1_000_000, 10_000_000, 100_000_000)]
    sweep += [(n, min(n // 10, 1_000_000)) for n in (1_000_000, 10_000_000, 100_000_000)]
    for n, keys in sweep:
        if not quick or n == 100_000:
            ids = frequency_ids(n, keys)
            yield (
                1,
                "synthetic",
                {"ids": {"id": ids}},
                day01.reference(ids),
                {"keys": keys},
            )

    path = ROOT / "inputs/day04.txt"
    args = SimpleNamespace(
        seed=SEED,
        input=path if path.is_file() else None,
        # Reproduce the same sequence of random draws as the Day 4 solver.
        sizes=[
            n
            for n in (*day04.DEFAULT_SIZES, 2_000_000, 5_000_000)
            if not quick or n <= 100_000
        ],
    )
    for case, symbols, offsets, answer in day04.workloads(args, 1):
        if case == "synthetic" and len(symbols) < 10_000:
            continue
        data = barcode_query.tables(symbols, offsets)
        yield (
            4,
            case,
            data,
            int(answer),
            {"joined_rows": int(data["symbols"]["width"].sum())},
        )

    path = ROOT / "inputs/day05.txt"
    pads = [("example", day05.parse(day05.EXAMPLE)[None])]
    if path.is_file():
        pads.append(("input", day05.parse(path.read_text())[None]))
    for n in [100] if quick else [10, 100, 1024, 10240, 40960]:
        pads.append(("synthetic", day05.synthetic(n, SEED)))
    for case, batch in pads:
        yield (
            5,
            case,
            display_table(batch),
            int(day05.serial_batch(batch, 1)),
            {"keypads": len(batch)},
        )


def prepare(folder, quick):
    import pyarrow as pa
    import pyarrow.parquet as pq

    manifest = []
    for day, case, tables, answer, stats in cases(quick):
        hashes = {}
        for name, columns in tables.items():
            path = folder / f"{len(manifest)}-{name}.parquet"
            pq.write_table(
                pa.table(columns), path, compression="NONE", use_dictionary=False
            )
            with path.open("rb") as stream:
                hashes[name] = hashlib.file_digest(stream, "sha256").hexdigest()
        primary = {1: "ids", 4: "symbols", 5: "displays"}[day]
        rows = len(next(iter(tables[primary].values())))
        manifest.append(
            dict(
                day=day,
                case=case,
                rows=rows,
                **stats,
                expected=answer,
                parquet_sha256=hashes,
            )
        )
    return manifest


def dataframe(day, read, *, topk=False):
    if day == 1:
        ids = read("ids")["id"]
        counts = (
            ids.value_counts(sort=False).nlargest(3) if topk else ids.value_counts()
        )
        return counts.index[:3].to_numpy().tolist()
    if day == 4:
        return barcode_query.dataframe(read)
    return int(read("displays").drop_duplicates()["val"].sum())


def polars(day, scan, engine):
    import polars as pl

    if day == 1:
        query = (
            scan("ids")
            .group_by("id")
            .agg(pl.len().alias("n"))
            .sort("n", descending=True)
            .head(3)
        )
        return query.collect(engine=engine).get_column("id").to_list()
    if day == 4:
        query = barcode_query.polars(scan)
    else:
        query = scan("displays").unique().select(pl.col("val").sum())
    return query.collect(engine=engine).item()


def sql(day, files, con):
    if day == 1:
        query = f"SELECT id, count(*) AS n FROM {files['ids']} GROUP BY id ORDER BY n DESC LIMIT 3"
        return [row[0] for row in con.execute(query).fetchall()]
    if day == 4:
        query = barcode_query.sql(files)
    else:
        query = f"SELECT sum(val) FROM (SELECT DISTINCT keypad, val FROM {files['displays']})"
    return int(con.execute(query).fetchone()[0])


def runner(engine, env):
    """Configure strict execution once per process, before warm-up."""
    if engine.startswith("polars"):
        import polars as pl

        gpu = engine == "polars_gpu"
        mode = pl.GPUEngine(raise_on_fail=True) if gpu else "in-memory"
        env.update(threads=pl.thread_pool_size(), raise_on_fail=gpu)

        def run(day, paths):
            return polars(day, lambda name: pl.scan_parquet(paths[name]), mode)

    elif engine in ("duckdb", "sirius"):
        import duckdb

        if engine == "sirius":
            from day01_engines import duckdb_connections

            _, con = duckdb_connections(env)
        else:
            con = duckdb.connect()
            env["threads"] = con.execute(
                "SELECT current_setting('threads')"
            ).fetchone()[0]

        def run(day, paths):
            files = {
                name: "read_parquet('" + str(path).replace("'", "''") + "')"
                for name, path in paths.items()
            }
            return sql(day, files, con)

        if engine == "sirius":
            return run, con
    else:
        if engine in ("cudf", "cudf_pool"):
            if engine == "cudf_pool":
                from rmm import mr

                # Match the device pool size in cudf.pandas 26.12.
                free, _ = mr.available_device_memory()
                size = round(free * 0.80 / 256) * 256
                mr.set_current_device_resource(
                    mr.PoolMemoryResource(
                        mr.get_current_device_resource(), initial_pool_size=size
                    )
                )
            import cudf as frame
        else:
            if engine.startswith("cudf_pandas"):
                if engine in ALLOCATOR_CHECKS:
                    os.environ["CUDF_PANDAS_RMM_MODE"] = engine.split("_")[-1]
                env["rmm_mode"] = os.getenv("CUDF_PANDAS_RMM_MODE", "default")
                import cudf.pandas

                cudf.pandas.install()
                os.environ["CUDF_PANDAS_FAIL_ON_FALLBACK"] = "1"
                if not cudf.pandas.LOADED:
                    raise RuntimeError("cudf.pandas did not activate")
                env.update(accelerator_loaded=True, fail_on_fallback=True)
            import pandas as frame
        if engine.startswith("cudf"):
            from rmm import mr

            env["memory_resource"] = type(mr.get_current_device_resource()).__name__

        def run(day, paths, *, topk=False):
            return dataframe(
                day, lambda name: frame.read_parquet(paths[name]), topk=topk
            )

    return run, None


def measure(solve, expected, repeats):
    samples = []
    for trial in range(WARMUPS + repeats):
        start = perf_counter_ns()
        result = solve()
        answer = math.prod(result) if isinstance(result, list) else result
        elapsed = perf_counter_ns() - start
        # Every query returns the scalar or all three IDs to the host.
        if isinstance(expected, list):
            if sorted(result) != expected:
                raise AssertionError(f"Wrong IDs: {result} != {expected}")
            result = answer
        if result != (math.prod(expected) if isinstance(expected, list) else expected):
            raise AssertionError(f"Wrong result: {result} != {expected}")
        if trial >= WARMUPS:
            samples.append(elapsed)
    return samples


def worker(folder, engine, repeats):
    env = {}
    run, con = runner(engine, env)
    samples = []
    for i, row in enumerate(json.loads((folder / "manifest.json").read_text())):
        paths = {key: folder / f"{i}-{key}.parquet" for key in row["parquet_sha256"]}
        day, expected = row["day"], row["expected"]
        solve = partial(run, day, paths)
        if con is not None:
            from day01_engines import verify_sirius

            verify_sirius(con, solve, expected)
            env["verified_queries"] = i + 1
        times = measure(solve, expected, repeats)
        row_samples = {engine: times}
        if day == 1 and (engine == "pandas" or engine.startswith("cudf")):
            row_samples[engine + "_nlargest"] = measure(
                partial(solve, topk=True), expected, repeats
            )
        print(
            f"{engine} day {day} {row['rows']:,} {row['case']} {median(times) / 1e6:.3f} ms",
            flush=True,
        )
        samples.append(row_samples)
    (folder / f"{engine}.json").write_text(
        json.dumps({"settings": env, "samples": samples})
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repeats", type=int, default=11)
    parser.add_argument(
        "--quick", action="store_true", help="Limit synthetic inputs to 100,000 rows"
    )
    parser.add_argument(
        "--engines", nargs="+", choices=ENGINES + ALLOCATOR_CHECKS, default=ENGINES
    )
    parser.add_argument(
        "--output", type=Path, default=ROOT / "inputs/recheck/data-processing-l4.json"
    )
    parser.add_argument("--worker", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("Expected at least one timed trial")
    if args.worker:
        worker(args.worker, args.engines[0], args.repeats)
        return

    from day01 import cpu_model

    env = {
        "cpu": cpu_model(),
        "python": platform.python_version(),
        **{
            name: version(name)
            for name in ("numpy", "pyarrow", "pandas", "polars", "duckdb")
        },
    }
    if set(args.engines) - {"pandas", "polars_cpu", "duckdb"}:
        env["gpu"] = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader"],
            text=True,
        ).strip()
        env.update(
            cudf=version("cudf-cu13"),
            cudf_polars=version("cudf-polars-cu13"),
            rmm=version("rmm-cu13"),
        )
    if "sirius" in args.engines:
        import duckdb

        duckdb.sql("INSTALL httpfs; LOAD httpfs; SET http_timeout=900; INSTALL sirius")
    settings = {}
    with TemporaryDirectory() as tmp:
        folder = Path(tmp)
        rows = prepare(folder, args.quick)
        (folder / "manifest.json").write_text(json.dumps(rows))
        # Isolate the pandas accelerator, CUDA contexts and SQL extension.
        for engine in args.engines:
            subprocess.run(
                [
                    sys.executable,
                    __file__,
                    "--worker",
                    folder,
                    "--engines",
                    engine,
                    "--repeats",
                    str(args.repeats),
                ],
                check=True,
            )
            result = json.loads((folder / f"{engine}.json").read_text())
            settings[engine] = result["settings"]
            for row, methods in zip(rows, result["samples"], strict=True):
                for name, times in methods.items():
                    row.setdefault("samples_ns", {})[name] = times
                    row.setdefault("median_ms", {})[name] = median(times) / 1e6
    report = {
        "environment": env,
        "settings": settings,
        "seed": SEED,
        "repeats": args.repeats,
        "warmups": WARMUPS,
        "results": rows,
    }
    args.output.parent.mkdir(exist_ok=True, parents=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
