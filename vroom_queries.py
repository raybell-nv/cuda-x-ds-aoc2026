# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = [
#   "numpy==2.4.6", "numba==0.64.0", "pandas==3.0.6", "pyarrow==26.0.1",
#   "cupy-cuda13x[ctk]==14.3.0", "cudf-cu13==26.12.0",
#   "cuda-toolkit==13.4.3", "scipy==1.18.1", "pylibcugraph-cu13==26.12.0",
# ]
# ///
"""Compare dense and known-color-only barcode joins on identical Parquet files."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np

import barcode_query
import day04
import day11
import gpu_pool
from vroom import measure


def run(args):
    import cudf
    import cupy as cp
    import pandas as pd
    import pyarrow as pa
    import pyarrow.parquet as pq

    pool = gpu_pool.setup()
    report = {
        "environment": {**day11.environment(True), **pool},
        "warmups": 3,
        "repeats": args.repeats,
        "timing": "Parquet read, query and host scalar; file caches may be warm",
        "results": [],
    }
    workloads = SimpleNamespace(
        seed=2026,
        input=Path("inputs/day04.txt"),
        sizes=[50_000, 500_000, 2_000_000, 5_000_000],
    )
    with TemporaryDirectory() as temp:
        folder = Path(temp)
        for case, symbols, offsets, expected in day04.workloads(workloads, 1):
            tables = barcode_query.tables(symbols, offsets)
            for name, columns in tables.items():
                pq.write_table(
                    pa.table(columns),
                    folder / f"{name}.parquet",
                    compression="NONE",
                    use_dictionary=False,
                )
            for engine, library in (("cudf", cudf), ("pandas", pd)):

                def read(name, library=library):
                    return library.read_parquet(folder / f"{name}.parquet")

                methods = {
                    "baseline": lambda: barcode_query.dataframe(read, known_only=False),
                    "candidate": lambda: barcode_query.dataframe(read, known_only=True),
                }
                repeats = args.repeats if engine == "cudf" else min(args.repeats, 5)
                row = {
                    "case": case,
                    "symbols": len(symbols),
                    "engine": engine,
                    "known_fraction": float(np.mean(symbols != day04.UNKNOWN)),
                    "repeats": repeats,
                    **measure(
                        methods,
                        expected,
                        repeats,
                        cp.cuda.runtime.deviceSynchronize
                        if engine == "cudf"
                        else lambda: None,
                    ),
                }
                print(
                    case,
                    len(symbols),
                    engine,
                    row["median_us"],
                    row["speedup"],
                    flush=True,
                )
                report["results"].append(row)
                args.output.parent.mkdir(parents=True, exist_ok=True)
                args.output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repeats", type=int, default=11)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("repeats must be positive")
    run(args)
