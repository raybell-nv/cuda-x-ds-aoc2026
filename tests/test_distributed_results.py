"""Check the published Day 1 comparisons without requiring a GPU."""

import json
import unittest
from pathlib import Path
from statistics import median

RESULTS = Path(__file__).resolve().parents[1] / "results"


class DistributedResults(unittest.TestCase):
    def test_day_one(self):
        previous = json.loads((RESULTS / "data-processing-l4.json").read_text())
        digests = {
            row["rows"]: row["parquet_sha256"]["ids"]
            for row in previous["results"]
            if row["day"] == 1 and row["keys"] in (100, 500)
        }
        runs = json.loads((RESULTS / "distributed-l4.json").read_text())
        self.assertCountEqual(
            [(run["engine"], run["gpu"]) for run in runs],
            [(name, gpu) for name in ("spark", "dask", "ray") for gpu in (False, True)],
        )
        for run in runs:
            samples = run["samples_ms"]
            self.assertEqual(
                [s["rows"] for s in samples], [1993, 100000, 1000000, 10000000]
            )
            if run["engine"] == "spark":
                self.assertEqual(len(run["plans"]), len(samples))
                for plan in run["plans"]:
                    self.assertEqual("GpuHashAggregate" in plan, run["gpu"])
            for sample in samples:
                rows = sample["rows"]
                self.assertEqual(
                    sample["answer"], [203, 764, 818] if rows == 1993 else [1, 2, 3]
                )
                self.assertEqual(len(sample["runs"]), 5)
                self.assertEqual(sample["median"], median(sample["runs"]))
                self.assertEqual(
                    sample["sha256"], digests.setdefault(rows, sample["sha256"])
                )
