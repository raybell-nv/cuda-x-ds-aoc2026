# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["numba==0.64.0", "numpy==2.4.6", "pyarrow==26.0.1"]
# ///
"""Run the Day 4 query on a local Presto Native worker sharing /bench."""

import argparse
import hashlib
import json
from pathlib import Path
from statistics import median
from time import perf_counter_ns
from types import SimpleNamespace
from urllib.request import Request, urlopen

import pyarrow as pa
import pyarrow.parquet as pq

import barcode_query
import day04

ROOT = Path("native/data")
SERVER = "http://127.0.0.1:18080"


def query(sql, single=False):
    session = "optimize_hash_generation=false,partial_aggregation_strategy=NEVER"
    if single:
        session += ",single_node_execution_enabled=true"
    request = Request(
        SERVER + "/v1/statement",
        data=sql.encode(),
        headers={"X-Presto-User": "aoc", "X-Presto-Session": session},
    )
    rows = []
    while True:
        with urlopen(request, timeout=90) as response:
            page = json.load(response)
        if "error" in page:
            raise RuntimeError(page["error"]["message"])
        rows.extend(page.get("data", []))
        if "nextUri" not in page:
            return rows, page["id"]
        request = SERVER + "/v1/" + page["nextUri"].split("/v1/", 1)[1]


def prepare():
    args = SimpleNamespace(
        seed=2026, input=Path("inputs/day04.txt"), sizes=[*day04.DEFAULT_SIZES, 2000000]
    )
    manifest = []
    for case, symbols, offsets, answer in day04.workloads(args, 1):
        n = len(symbols)
        if n not in (20000, 100000, 500000, 2000000):
            continue
        tables = {}
        hashes = {}
        for name, cols in barcode_query.tables(symbols, offsets).items():
            folder = ROOT / f"{name}{n}"
            folder.mkdir(parents=True, exist_ok=True)
            path = folder / "data.parquet"
            pq.write_table(
                pa.table(cols), path, compression="NONE", use_dictionary=False
            )
            with path.open("rb") as stream:
                hashes[name] = hashlib.file_digest(stream, "sha256").hexdigest()
            tables[name] = f"hive.default.{folder.name}"
            fields = ", ".join(f"{col} integer" for col in cols)
            query(
                f"CREATE TABLE IF NOT EXISTS {tables[name]} ({fields}) WITH (format='PARQUET', external_location='file:///bench/{folder.name}/')"
            )
        manifest.append(
            {
                "rows": n,
                "expected": int(answer),
                "tables": tables,
                "parquet_sha256": hashes,
            }
        )
    Path("native/manifest.json").write_text(json.dumps(manifest))


def run(single, gpu):
    for case in json.loads(Path("native/manifest.json").read_text()):
        sql = barcode_query.sql(case["tables"])
        times = []
        for i in range(7):
            start = perf_counter_ns()
            rows, qid = query(sql, single)
            elapsed = (perf_counter_ns() - start) / 1e6
            if rows != [[case["expected"]]]:
                raise ValueError(rows)
            if i >= 2:
                times.append(elapsed)
        with urlopen(SERVER + "/v1/query/" + qid) as response:
            stats = json.load(response)["queryStats"]["operatorSummaries"]
        types = [op["operatorType"] for op in stats]
        if gpu:
            required = {"CudfHashJoinBuild", "CudfHashJoinProbe", "CudfReduceSINGLE"}
            if not required.issubset(types) or types.count("CudfGroupbySINGLE") < 3:
                raise RuntimeError(f"Missing GPU operators: {types}")
        elif any(name.startswith("Cudf") for name in types):
            raise RuntimeError(f"Unexpected GPU operators: {types}")
        print(
            json.dumps(
                {
                    **case,
                    "runs_ms": times,
                    "median_ms": median(times),
                    "operators": [
                        [
                            op["operatorType"],
                            op["inputPositions"],
                            op["outputPositions"],
                        ]
                        for op in stats
                    ],
                }
            ),
            flush=True,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("prepare", "run"))
    parser.add_argument("--single", action="store_true")
    parser.add_argument("--gpu", action="store_true")
    args = parser.parse_args()
    if args.action == "prepare":
        prepare()
    else:
        run(args.single, args.gpu)
