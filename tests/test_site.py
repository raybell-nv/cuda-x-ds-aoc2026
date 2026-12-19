"""Offline checks for the downloadable report and its previous URLs."""

import json
import re
import unittest
from html.parser import HTMLParser
from math import prod
from pathlib import Path
from statistics import median

DOCS = Path(__file__).resolve().parents[1] / "docs"


class Page(HTMLParser):
    def __init__(self, filename):
        super().__init__()
        self.html = (DOCS / filename).read_text(encoding="utf-8")
        self.tags = []
        self.feed(self.html)
        self.close()

    def handle_starttag(self, tag, attrs):
        self.tags.append((tag, dict(attrs)))


class TestSite(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.page = Page("index.html")
        cls.ids = [a["id"] for _, a in cls.page.tags if "id" in a]

    def test_unique_ids_and_fragment_targets(self):
        self.assertCountEqual(self.ids, set(self.ids))
        for tag, attrs in self.page.tags:
            if tag == "a" and "download" not in attrs:
                # A saved copy has no sibling report pages.
                self.assertRegex(attrs["href"], r"^(#|https?://)")
            for name in ("href", "xlink:href"):
                link = attrs.get(name, "")
                if link.startswith("#"):
                    self.assertIn(link[1:], self.ids)
            for name in ("aria-labelledby", "aria-describedby", "aria-controls"):
                for target in attrs.get(name, "").split():
                    self.assertIn(target, self.ids)

    def test_embedded_charts_and_assets(self):
        # Outbound links are fine. Rendering must work with only index.html.
        self.assertGreaterEqual(sum(t == "svg" for t, _ in self.page.tags), 3)
        for tag, attrs in self.page.tags:
            if tag == "a":
                continue
            for name in ("src", "srcset", "poster", "href", "xlink:href", "data"):
                if name in attrs:
                    self.assertTrue(attrs[name].startswith(("#", "data:")), attrs[name])
        self.assertNotIn("@import", self.page.html)
        for ref in re.findall(r"url\(([^)]+)\)", self.page.html):
            ref = ref.strip(" '\"")
            if not ref.startswith("data:"):
                self.assertTrue(ref.startswith("#"), ref)
                self.assertIn(ref[1:], self.ids)

    def test_day04_timings(self):
        self.check_timings(4, (16, 16))

    def test_day05_timings(self):
        self.check_timings(5, (4268, 35332647))

    def test_day06_timings(self):
        self.check_timings(6, (6, [12, 22]))

    def test_day07_timings(self):
        self.check_timings(7, ([10185, 13797], [12, 24]))

    def test_day08_timings(self):
        self.check_timings(8, ("dceacbed", "edebcaac"))

    def test_day09_timings(self):
        self.check_timings(9, (290521, 662985))

    def test_day10_cuopt_feedback(self):
        page = self.page.html
        feedback = page.split('<h4 id="day-10-cuopt">')[1].split("</article>")[0]
        intro, details = feedback.split("<details>")
        self.assertIn("60-second limit", intro)
        self.assertIn("<summary>", details)
        self.assertIn("uv run day10_cuopt.py", details.split("</details>")[0])
        self.assertEqual(page.count("uv run day10_cuopt.py"), 1)

    def test_day10_timings(self):
        self.check_timings(10, (48384, 11424))
        report = json.loads((DOCS.parent / "results/day10-l4.json").read_text())
        self.assertCountEqual(
            [
                (r["vertices_per_path"], r["source_offset"])
                for r in report["graph_paths"]
            ],
            [(w, offset) for w in (16, 64, 256, 512, 1024) for offset in (0, w // 2)],
        )
        for row in report["graph_paths"]:
            self.assertEqual(row["paths"] * row["vertices_per_path"], 3072)
            self.assertEqual(len(row["samples_ns"]), report["repeats"])
            self.assertEqual(median(row["samples_ns"]) / 1000, row["median_us"])
        for row in report["results"]:
            if row["case"] != "synthetic":
                self.assertEqual(len(row["counts"]), row["regions"])
                self.assertEqual(prod(row["counts"]), row["answer"])

    def test_day11_timings(self):
        self.check_timings(11, (3545, 40))

    def test_day12_timings(self):
        self.check_timings(12, (19472200,))
        report = json.loads((DOCS.parent / "results/day12-l4.json").read_text())
        section = self.page.html.split('<section id="day-12"')[1].split("</section>")[0]
        self.assertEqual(report["levels"], 9)
        self.assertNotIn("Not benchmarked", section)
        for row in report["results"]:
            self.assertEqual(row["part"], 1)
            if row["case"] == "synthetic":
                continue
            self.assertEqual(row["answer"], row["graph"]["answer"])
            self.assertEqual(row["graph"]["searches"], 3 * report["levels"])
            for name, samples in row["graph"]["profile"]["samples_ns"].items():
                self.assertEqual(len(samples), report["repeats"])
                self.assertEqual(
                    median(samples) / 1000, row["graph"]["profile"]["median_us"][name]
                )
            for stage in ("floor", "preparation", "complete", "graph"):
                for method, samples in row[stage]["samples_ns"].items():
                    self.assertEqual(len(samples), report["repeats"])
                    value = median(samples) / 1000
                    self.assertEqual(value, row[stage]["median_us"][method])
                    if row["case"] == "input":
                        self.assertIn(f">{value:,.3f}<", section)

    def check_timings(self, day, examples):
        report = json.loads((DOCS.parent / f"results/day{day:02d}-l4.json").read_text())
        chart = self.page.html.split(f"<!-- Begin day {day} -->")[1].split(
            f"<!-- End day {day} -->"
        )[0]
        section = self.page.html.split(f'<section id="day-{day:02d}"')[1].split(
            "</section>"
        )[0]
        for row in report["results"]:
            times = row["median_us"]
            for method, samples in row["samples_ns"].items():
                self.assertEqual(len(samples), report["repeats"])
                self.assertEqual(median(samples) / 1000, times[method])
            if row["case"] == "example":
                self.assertEqual(row["answer"], examples[row["part"] - 1])
                continue
            cpu = min(
                v
                for k, v in times.items()
                if k.startswith(("numpy", "numba", "python", "scipy"))
            )
            gpu = min(
                v
                for k, v in times.items()
                if k
                in ("cupy", "cupy_fft", "cupy_bfs", "cupy_columns", "cudf", "cugraph")
            )
            self.assertIn(f"CPU {cpu:,.3f} µs · GPU {gpu:,.3f} µs", chart)
            self.assertIn(f"<b>{cpu / gpu:.2f}×</b>", chart)
            if row["case"] == "input":
                if day == 7:
                    prep = row["preparation"]
                    for method, samples in prep["samples_ns"].items():
                        self.assertEqual(len(samples), report["repeats"])
                        value = median(samples) / 1000
                        self.assertEqual(value, prep["median_us"][method])
                        self.assertIn(f">{value:,.3f}<", section)
                answer = row["answer"]
                if isinstance(answer, list):
                    label = str(tuple(answer))
                elif isinstance(answer, str):
                    label = answer
                else:
                    label = f"{answer:,}"
                self.assertIn(label, section)
                for value in times.values():
                    self.assertIn(f">{value:,.3f}<", section)

    def test_previous_urls(self):
        for filename, target in (
            ("day-01.html", "day-01-arrays"),
            ("day-01-engines.html", "day-01-engines"),
            ("day-02.html", "day-02"),
        ):
            with self.subTest(filename=filename):
                self.assertIn(target, self.ids)
                old = Page(filename)
                url = f"./index.html#{target}"
                self.assertIn(url, [a["href"] for t, a in old.tags if t == "a"])
                refresh = [
                    a["content"]
                    for _, a in old.tags
                    if a.get("http-equiv") == "refresh"
                ]
                self.assertEqual(refresh, [f"0; url={url}"])
        self.assertIn("speedup", self.ids)
        self.assertIn("#speedup", Page("day-02.html").html)
