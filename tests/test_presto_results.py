"""Verify the Day 4 plan comparisons against the original Parquet benchmarks."""

import json
import unittest
from pathlib import Path
from statistics import median

RESULTS = Path(__file__).resolve().parents[1] / "results"


class PrestoResults(unittest.TestCase):
    def test_day_four(self):
        previous = json.loads((RESULTS / "data-processing-l4.json").read_text())
        reference = {row["rows"]: row for row in previous["results"] if row["day"] == 4}
        measurements = json.loads((RESULTS / "presto-day04.json").read_text())
        self.assertEqual(
            set(measurements),
            {"single_cpu", "single_gpu", "distributed_cpu", "distributed_gpu"},
        )
        for mode, records in measurements.items():
            self.assertEqual(
                [r["rows"] for r in records], [20000, 100000, 500000, 2000000]
            )
            for row in records:
                original = reference[row["rows"]]
                for key in ("expected", "parquet_sha256"):
                    self.assertEqual(row[key], original[key])
                self.assertEqual(len(row["runs_ms"]), 5)
                self.assertEqual(median(row["runs_ms"]), row["median_ms"])
                names = [op[0] for op in row["operators"]]
                self.assertEqual(
                    "ExchangeOperator" in names, mode.startswith("distributed")
                )
                if mode.endswith("gpu"):
                    self.assertIn("CudfHashJoinBuild", names)
                    self.assertIn("CudfHashJoinProbe", names)
                    self.assertEqual(names.count("CudfGroupbySINGLE"), 3)
                    self.assertIn("CudfReduceSINGLE", names)
                else:
                    self.assertFalse(any(name.startswith("Cudf") for name in names))
