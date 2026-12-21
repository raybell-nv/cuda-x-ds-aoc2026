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

    def test_calendar_uses_original_host_timings(self):
        chart = self.page.html.split("<!-- Begin calendar -->")[1].split(
            "<!-- End calendar -->"
        )[0]
        self.assertEqual(chart.count('class="finale"'), 1)
        links = re.findall(
            r'<a href="([^"]+)"[^>]*title="([^"]+)"[^>]*>(.*?)</a>', chart
        )
        self.assertEqual(len(links), 23)
        root = DOCS.parent / "results"
        first = json.loads((root / "day01-puzzle.json").read_text())
        parts = {(1, part): first[f"part{part}"] for part in (1, 2)}
        for day in range(2, 13):
            report = json.loads((root / f"day{day:02d}-l4.json").read_text())
            for row in report["results"]:
                if row["case"] == "input":
                    parts[day, row["part"]] = row.get("complete", row)

        cells = re.findall(
            r'<td data-label="GPU · Part (\d)"><a href="#day-(\d+)[^"]*">[^<]+</a>'
            r'<span class="time">([0-9,.]+) µs</span></td>',
            self.page.html,
        )
        gpu_times = {(int(day), int(part)): time for part, day, time in cells}
        self.assertEqual(len(cells), len(parts))
        self.assertEqual(set(gpu_times), set(parts))
        cpu_methods = ("python", "numba", "numpy", "scipy", "pandas", "bytes")
        for (day, part), (href, title, body) in zip(sorted(parts), links, strict=True):
            with self.subTest(day=day, part=part):
                times = parts[day, part]["median_us"]
                cpu = min(
                    v
                    for k, v in times.items()
                    if k.startswith(cpu_methods) and "pinned" not in k
                )
                gpu = min(
                    v
                    for k, v in times.items()
                    if k.startswith(("cu", "fused"))
                    and "resident" not in k
                    and "pinned" not in k
                )
                self.assertEqual(gpu_times[day, part], f"{gpu:,.3f}")
                target = f"#day-{day:02d}-times"
                if day == 1:
                    target = "#day-01-arrays" if part == 1 else "#day-01-part-2"
                self.assertEqual(href, target)
                self.assertEqual(
                    title,
                    f"Day {day}, Part {part} · CPU {cpu:,.3f} µs · GPU {gpu:,.3f} µs",
                )
                winner = "CPU" if cpu < gpu else "GPU"
                ratio = max(cpu, gpu) / min(cpu, gpu)
                gap = abs(cpu - gpu)
                saved = f"{gap / 1000:.2f} ms" if gap >= 1000 else f"{gap:.1f} µs"
                self.assertEqual(
                    re.sub(r"<[^>]+>", "", body), f"{winner}{ratio:.2f}×{saved}"
                )
        self.assertEqual(chart.count('class="cpu"'), 14)
        self.assertEqual(chart.count('class="gpu"'), 9)

    def test_data_processing_pairs(self):
        report = json.loads(
            (DOCS.parent / "results/data-processing-l4.json").read_text()
        )
        rows = report["results"]
        self.assertEqual({row["day"] for row in rows}, {1, 4, 5})
        self.assertTrue(report["settings"]["cudf_pandas"]["accelerator_loaded"])
        self.assertTrue(report["settings"]["cudf_pandas"]["fail_on_fallback"])
        self.assertTrue(report["settings"]["polars_gpu"]["raise_on_fail"])
        self.assertFalse(report["settings"]["sirius"]["enable_duckdb_fallback"])
        self.assertEqual(report["settings"]["sirius"]["verified_queries"], len(rows))
        table = self.page.html.split("<!-- Begin Parquet -->")[1].split(
            "<!-- End Parquet -->"
        )[0]
        published = re.findall(
            r'<td data-label="[^"]+"[^>]*><b>([^<]+)</b><span>([^<]+)</span>', table
        )
        expected = []
        for row in rows:
            self.assertEqual(len(row["parquet_sha256"]), 2 if row["day"] == 4 else 1)
            times = row["median_ms"]
            for method, samples in row["samples_ns"].items():
                self.assertEqual(len(samples), report["repeats"])
                self.assertEqual(times[method], median(samples) / 1e6)
            for cpu, gpu in (
                ("pandas", "cudf"),
                ("pandas", "cudf_pandas"),
                ("polars_cpu", "polars_gpu"),
                ("duckdb", "sirius"),
            ):
                expected.append(
                    (
                        f"{times[cpu] / times[gpu]:.2f}×",
                        f"{times[cpu]:,.2f} → {times[gpu]:,.2f}",
                    )
                )
        self.assertEqual(published, expected)

    def test_crossover_tables(self):
        import sys

        sys.path.insert(0, str(DOCS.parent))
        import crossover

        folder = DOCS.parent / "results/crossover"
        tables = {
            "solvers": crossover.analyse(folder),
            "queries": crossover.pipeline(folder),
        }
        saved = json.loads((DOCS.parent / "results/crossover.json").read_text())
        for key, rows in tables.items():
            with self.subTest(table=key):
                self.assertEqual(saved[key], json.loads(json.dumps(rows)))
                section = self.page.html.split(f"<!-- Begin crossover {key} -->")[1]
                section = section.split(f"<!-- End crossover {key} -->")[0]
                self.assertEqual(section.strip(), crossover.html(rows, key))

    def test_allocator_controls(self):
        root = DOCS.parent / "results"
        main = json.loads((root / "data-processing-l4.json").read_text())
        control = json.loads((root / "allocator-l4.json").read_text())
        settings = control["settings"]
        for suffix, resource in (
            ("cuda", "CudaMemoryResource"),
            ("pool", "PoolMemoryResource"),
        ):
            native = "cudf" if suffix == "cuda" else "cudf_pool"
            self.assertEqual(settings[native]["memory_resource"], resource)
            accel = settings["cudf_pandas_" + suffix]
            self.assertEqual(accel["memory_resource"], resource)
            self.assertTrue(accel["accelerator_loaded"] and accel["fail_on_fallback"])
        for row, other in zip(main["results"], control["results"], strict=True):
            for field in ("case", "day", "rows", "parquet_sha256", "expected"):
                self.assertEqual(row[field], other[field])
            for name, samples in other["samples_ns"].items():
                self.assertEqual(len(samples), control["repeats"])
                self.assertEqual(median(samples) / 1e6, other["median_ms"][name])

    def test_day01_selection(self):
        report = json.loads(
            (DOCS.parent / "results/day01-selection-l4.json").read_text()
        )
        section = self.page.html.split('<article id="day-01-selection"')[1].split(
            "</article>"
        )[0]
        full, section = section.split("<p><strong>Selection alone</strong></p>")
        expected = []
        for part, size in ((1, 1_000_000), (2, 999_976)):
            sweep = json.loads((DOCS.parent / f"results/cuvs-{part}.json").read_text())
            row, = [r for r in sweep["results"] if r["size"] == size]
            times = {k: median(v) / 1e6 for k, v in row["samples_ns"].items()}
            best = min(times["min32"], times["partition32"])
            expected.extend(f"{v:.3f}" for v in (times["numba32"], best, times["cuvs32"]))
        self.assertEqual(re.findall(r"<td>([\d.]+)</td>", full), expected)
        rows = report["results"]
        self.assertCountEqual(
            [(row["part"], row["keys"]) for row in rows],
            [(1, 100), (1, 500), (2, 500), (1, 1_000_000)],
        )
        for row in rows:
            self.assertIn("cuvs", row["median_us"])
            measurements = [row]
            if row["keys"] == 1_000_000:
                measurements.append(row["count_and_select"])
                combined = row["count_and_select"]["median_us"]
                for name in ("cudf_nlargest", "cudf_cuvs"):
                    self.assertIn(f"{combined[name] / 1000:.2f} ms", section)
            for measurement in measurements:
                for name, samples in measurement["samples_ns"].items():
                    self.assertEqual(len(samples), report["repeats"])
                    self.assertGreater(min(samples), 0)
                    self.assertEqual(
                        median(samples) / 1000, measurement["median_us"][name]
                    )
        published = re.findall(r"<td>(?:<strong>)?([\d,.]+)", section)
        times = {row["keys"]: row["median_us"] for row in rows if row["part"] == 1}
        self.assertEqual(
            published,
            [
                f"{times[size][name]:,.2f}"
                for name in (
                    "numpy",
                    "pandas",
                    "numba",
                    "cudf",
                    "cupy",
                    "cupy_negated",
                    "cuvs",
                )
                for size in (100, 500, 1_000_000)
            ],
        )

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

    def test_daily_explanations_and_maintainer_topics(self):
        for day in range(1, 13):
            section = self.page.html.split(f'<section id="day-{day:02}"')[1].split("</section>")[0]
            with self.subTest(day=day):
                self.assertIn("<h3>How we solved it</h3>", section)
                self.assertIn("<h3>When was the GPU faster?</h3>", section)
                self.assertIn("<details>", section)
        topics = re.findall(r'<details class="topic">\s*<summary><h3 id="([^"]+)">', self.page.html)
        self.assertEqual(len(topics), 13)
        notes = (DOCS.parent / "feedback.md").read_text()
        for anchor in topics:
            self.assertIn(f'<a name="{anchor}"></a>', notes)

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
