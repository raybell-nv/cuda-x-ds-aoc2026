# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = [
#   "numpy==2.4.6", "numba==0.64.0", "pyarrow==26.0.1",
#   "dask-cudf-cu13==26.12.0", "cuda-toolkit==13.4.3",
#   "ray[data]==2.61.0", "pyspark==3.5.7", "jdk4py==17.0.9.2",
# ]
# ///
"""Day 1 Parquet top three on one four-core L4 host. Run one engine per process."""

import argparse
import hashlib
import json
import os
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
from time import perf_counter_ns

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from data_processing import ROOT, frequency_ids


class Worker:
    def query(self, path, gpu):
        if gpu:
            import cudf as frame
        else:
            import pandas as frame
        counts = frame.read_parquet(path)["id"].value_counts()
        return counts.index[:3].to_numpy().tolist()


def setup(engine, gpu, metadata):
    if engine == "ray":
        import ray

        ray.init(include_dashboard=False)
        actor = ray.remote(num_gpus=int(gpu), num_cpus=4)(Worker).remote()
        return lambda path: ray.get(actor.query.remote(path, gpu))
    if engine == "dask":
        import dask.dataframe as dd

        if gpu:
            import dask_cudf as dd

        def query(path):
            counts = dd.read_parquet(path)["id"].value_counts(split_out=1).compute()
            if gpu:
                import cudf

                assert isinstance(counts, cudf.Series)
            return counts.nlargest(3).index.to_numpy().tolist()

        return query

    import jdk4py
    from pyspark.sql import SparkSession

    os.environ["JAVA_HOME"] = str(jdk4py.JAVA_HOME)
    builder = (
        SparkSession.builder.master("local[4]")
        .config("spark.sql.adaptive.enabled", "false")
        .config("spark.sql.shuffle.partitions", "4")
        .config("spark.ui.enabled", "false")
    )
    if gpu:
        builder = (
            builder.config("spark.jars", str(Path(os.environ["RAPIDS_JAR"]).resolve()))
            .config("spark.plugins", "com.nvidia.spark.SQLPlugin")
            .config("spark.rapids.sql.enabled", "true")
        )
    plans = set()
    spark = builder.getOrCreate()
    spark.sparkContext.setLogLevel("ERROR")

    def query(path):
        result = (
            spark.read.parquet(path)
            .groupBy("id")
            .count()
            .orderBy("count", ascending=False)
            .limit(3)
        )
        rows = result.collect()
        if path not in plans:
            plan = result._jdf.queryExecution().executedPlan().toString()
            plans.add(path)
            metadata.setdefault("plans", []).append(plan.replace(path, "ids.parquet"))
            if gpu and "GpuHashAggregate" not in plan:
                raise RuntimeError(plan)
        return [r.id for r in rows]

    return query


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("engine", choices=("spark", "ray", "dask"))
    parser.add_argument("--gpu", action="store_true")
    args = parser.parse_args()
    report = {**vars(args), "samples_ms": []}
    query = setup(args.engine, args.gpu, report)
    with TemporaryDirectory() as tmp:
        for n in (0, 100_000, 1_000_000, 10_000_000):
            path = str(Path(tmp) / f"{n}.parquet")
            ids = (
                frequency_ids(n, 100)
                if n
                else np.loadtxt(ROOT / "inputs/day01.txt", dtype=np.int64)
            )
            pq.write_table(
                pa.table({"id": ids}), path, compression="NONE", use_dictionary=False
            )
            with open(path, "rb") as f:
                digest = hashlib.file_digest(f, "sha256").hexdigest()
            keys, counts = np.unique(ids, return_counts=True)
            expected = sorted(keys[counts.argsort()[-3:]].tolist())
            samples = []
            for i in range(7):
                start = perf_counter_ns()
                answer = query(path)
                elapsed = (perf_counter_ns() - start) / 1e6
                assert sorted(answer) == expected, (answer, expected)
                if i >= 2:
                    samples.append(elapsed)
            report["samples_ms"].append(
                {
                    "rows": len(ids),
                    "sha256": digest,
                    "answer": expected,
                    "median": median(samples),
                    "runs": samples,
                }
            )
    print(json.dumps(report))


if __name__ == "__main__":
    main()
