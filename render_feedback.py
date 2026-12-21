# /// script
# requires-python = ">=3.10"
# dependencies = ["markdown-it-py==4.2.0"]
# ///
"""Refresh the charts, library guide and feedback in the single-page report."""

import json
import math
import re
from pathlib import Path
from urllib.parse import urljoin

from markdown_it import MarkdownIt

ROOT = Path(__file__).resolve().parent
REPO = "https://github.com/raybell-nv/cuda-x-ds-aoc2026/blob/main/"
SITE = "https://raybell-nv.github.io/cuda-x-ds-aoc2026/"
START = "          <!-- Generated from feedback.md by render_feedback.py -->"
END = "          <!-- End feedback -->"


def render(markdown, *, guide=False):
    parser = MarkdownIt("commonmark").disable("html_inline").enable("table")
    # GitHub uses named anchors for old links. The report assigns those IDs below.
    markdown = re.sub(r'^<a name="[a-z0-9-]+"></a>$', "", markdown, flags=re.M)
    tokens = parser.parse(markdown)
    # Keep topic links stable when a heading is reworded.
    ids = (
        ("summary-title", "measured-days", "library-guides")
        if guide
        else (
            "feedback-title",
            "data-processing-feedback",
            "day-1",
            "cudf",
            "cupy",
            "transfers",
            "polars",
            "sirius",
            "cuvs",
            "reproduce",
            "day-2",
            "day-2-pinned",
            "day-2-graphs",
            "day-2-cudf",
            "day-2-search",
            "day-2-reproduce",
            "day-3",
            "day-3-packing",
            "day-3-buffers",
            "day-4",
            "day-4-cudf",
            "day-4-cupy",
            "day-5",
            "day-5-cudf",
            "day-5-cugraph",
            "day-6",
            "day-6-cugraph",
            "day-6-cupy",
            "day-7",
            "day-7-cudf",
            "day-7-cupy",
            "day-8",
            "day-8-cupy",
            "day-8-cudf",
            "day-9",
            "day-9-cupy",
            "day-9-cugraph",
            "day-10-feedback",
            "day-10-cupy",
            "day-10-cugraph",
            "day-10-cuopt",
            "day-11-feedback",
            "day-11-cupy",
            "day-11-cudf",
            "day-12-feedback",
            "day-12-cugraph",
            "day-12-cupy",
        )
    )
    headings = [token for token in tokens if token.type == "heading_open"]
    for heading, anchor in zip(headings, ids, strict=True):
        heading.attrSet("id", anchor)

    for token in tokens:
        # Support GitHub's collapsible sections without accepting arbitrary HTML.
        if token.type == "html_block" and not re.fullmatch(
            r"<details>\s*<summary>[^<>\n]+</summary>|</details>", token.content.strip()
        ):
            raise ValueError("Only plain details and summary tags are supported")
        if token.type in ("heading_open", "heading_close"):
            token.tag = {"h1": "h2", "h2": "h3", "h3": "h4"}[token.tag]
        elif token.type == "th_open":
            token.attrSet("scope", "col")
        for child in token.children or []:
            if child.type == "link_open":
                # Only docs/ is served by Pages. Link to files in the public repo.
                href = child.attrs["href"]
                if href.startswith(SITE + "#"):
                    child.attrSet("href", href[len(SITE) :])
                elif not href.startswith("#"):
                    child.attrSet("href", urljoin(REPO, href))
    html = parser.renderer.render(tokens, parser.options, {})
    if guide:
        return html

    # Group each day's maintainer notes while preserving existing heading links.
    intro, *topics = re.split(r"(?=<h3 )", html)
    sections = [intro]
    for topic in topics:
        heading, body = topic.split("\n", 1)
        sections.append(
            f'<details class="topic">\n<summary>{heading}</summary>\n{body}</details>\n'
        )
    return "".join(sections)


def inline_svg(svg, prefix):
    """Keep Matplotlib's fragment identifiers local to each chart."""
    svg = svg[svg.index("<svg ") :].strip()
    svg = re.sub(
        r"\s*<metadata>.*?</metadata>|\s*<style.*?</style>", "", svg, flags=re.DOTALL
    )
    svg = re.sub(r"\s*<defs>\s*</defs>", "", svg)
    return re.sub(r'(id="|href="#|url\(#)', rf"\g<1>{prefix}-", svg)


def replace_block(page, start, end, content):
    before, rest = page.split(start)
    _, after = rest.split(end)
    return before + start + "\n" + content + end + after


def fastest_times(methods):
    """Return the lowest CPU and GPU medians starting from ordinary host input."""
    # Day 1's fused histogram is a GPU kernel. Day 2's separately pinned
    # inputs have a different starting point from its ordinary host timings.
    gpu = ("cupy", "cudf", "cugraph", "fused")
    host = {
        k: v for k, v in methods.items() if not k.endswith(("_resident", "_pinned"))
    }
    cpu_us = min(v for k, v in host.items() if not k.startswith(gpu))
    gpu_us = min(v for k, v in host.items() if k.startswith(gpu))
    return cpu_us, gpu_us


def original_times(first, daily):
    """Keep the full solve for each timed part of the original puzzles."""
    times = {
        (1, part): fastest_times(first[f"part{part}"]["median_us"]) for part in (1, 2)
    }
    for day, results in daily.items():
        for row in results:
            if row["case"] == "input":
                # Day 12 also times just the final sums over precomputed routes.
                solve = row["complete"] if day == 12 else row
                times[day, row["part"]] = fastest_times(solve["median_us"])
    return times


def calendar_chart(times):
    """Encode the size of each gap on a log scale, with exact text labels."""
    max_ratio = max(abs(math.log2(cpu / gpu)) for cpu, gpu in times.values())
    max_gap = max(abs(cpu - gpu) for cpu, gpu in times.values())
    cells = []
    for day in range(1, 13):
        cells.append(f"<div><b>Day {day}</b>")
        for part in (1, 2):
            if (day, part) == (12, 2):
                cells.append(
                    '<span class="finale" aria-label="No second timed part">—</span>'
                )
                continue
            cpu, gpu = times[day, part]
            winner = "CPU" if cpu < gpu else "GPU"
            ratio, gap = max(cpu, gpu) / min(cpu, gpu), abs(cpu - gpu)
            saved = f"{gap / 1000:.2f} ms" if gap >= 1000 else f"{gap:.1f} µs"
            intensity = math.log2(ratio) / max_ratio
            duration = math.log1p(gap) / math.log1p(max_gap)
            target = f"day-{day:02d}-times"
            if day == 1:
                target = "day-01-arrays" if part == 1 else "day-01-part-2"
            title = f"Day {day}, Part {part} · CPU {cpu:,.3f} µs · GPU {gpu:,.3f} µs"
            cells.append(
                f'<a href="#{target}" class="{winner.lower()}" data-part="Part {part}" '
                f'title="{title}" aria-label="{title}. {winner} wins by {ratio:.2f}×, saving {saved}." '
                f'style="--ratio:{intensity:.4f};--gap:{duration:.4f}">'
                f'{winner}<strong class="factor">{ratio:.2f}×</strong>'
                f'<strong class="saved">{saved}</strong></a>'
            )
        cells.append("</div>")
    return "\n".join(cells) + "\n"


def processing_table(results):
    """Read each speedup against the CPU library for that API."""
    pairs = (
        ("cuDF", "pandas", "cudf"),
        ("cudf.pandas", "pandas", "cudf_pandas"),
        ("Polars GPU", "polars_cpu", "polars_gpu"),
        ("DuckDB with Sirius", "duckdb", "sirius"),
    )
    days = {1: "Count IDs", 4: "Join and group", 5: "Remove duplicates"}
    headings = "".join(f'<th scope="col">{name}</th>' for name, _, _ in pairs)
    output = [
        '<table aria-label="Parquet queries, CPU and GPU medians in milliseconds">',
        f'<thead><tr><th scope="col">Input</th>{headings}</tr></thead>',
    ]
    for day, title in days.items():
        output.append(f'<tbody class="query-{day}">')
        output.append(
            f'<tr class="query-title"><th colspan="5" scope="rowgroup">Day {day} · {title}</th></tr>'
        )
        for row in results:
            if row["day"] != day:
                continue
            times = row["median_ms"]
            if day == 1:
                detail = f"{row['keys']:,} distinct IDs"
            elif day == 4:
                detail = f"{row['joined_rows']:,} after join"
            else:
                detail = f"{row['keypads']:,} keypad" + (
                    "s" if row["keypads"] != 1 else ""
                )
            label = {
                "input": "Original",
                "example": "Example",
                "synthetic": "Synthetic",
            }[row["case"]]
            output.append(
                f'<tr><th scope="row">{label} · {row["rows"]:,} rows<span>{detail}</span></th>'
            )
            for name, cpu, gpu in pairs:
                speedup = times[cpu] / times[gpu]
                faster = ' class="faster"' if speedup > 1 else ""
                output.append(
                    f'<td data-label="{name}"{faster}><b>{speedup:.2f}×</b>'
                    f"<span>{times[cpu]:,.2f} → {times[gpu]:,.2f}</span></td>"
                )
            output.append("</tr>")
        output.append("</tbody>")
    return "\n".join([*output, "</table>"]) + "\n"


def selection_rows(results):
    """Keep the precomputed top-three query separate from counting and Part 2."""
    columns = {row["keys"]: row["median_us"] for row in results if row["part"] == 1}
    methods = (
        ("NumPy", "numpy"),
        ("pandas", "pandas"),
        ("Numba", "numba"),
        ("cuDF", "cudf"),
        ("CuPy", "cupy"),
        ("CuPy (−)", "cupy_negated"),
        ("cuVS", "cuvs"),
    )
    rows = []
    for label, name in methods:
        cells = []
        for size in (100, 500, 1_000_000):
            times = columns[size]
            value = f"{times[name]:,.2f}"
            if times[name] == min(times.values()):
                value = f"<strong>{value}</strong>"
            cells.append(f"<td>{value}</td>")
        rows.append(f'<tr><th scope="row">{label}</th>{"".join(cells)}</tr>')
    return "\n".join(rows) + "\n"


def speedup_chart(results):
    """Compare the lowest host-to-answer median on each processor."""
    cases = {}
    for row in results:
        if row["case"] == "example":
            continue
        cpu, gpu = fastest_times(row["median_us"])
        if "tables" in row:
            dimensions = (row["tables"],)
        elif "programs" in row:
            dimensions = (row["programs"],)
        elif "regions" in row:
            dimensions = (row["regions"],)
        elif "letters" in row:
            dimensions = (row["letters"],)
        elif "systems" in row:
            dimensions = (row["systems"],)
        elif "keypads" in row:
            dimensions = (row["keypads"],)
        elif "symbols" in row:
            dimensions = (row["symbols"],)
        else:
            dimensions = (row["height"], row["width"])
        cases.setdefault((dimensions, row["case"]), {})[row["part"]] = (cpu, gpu)

    rows = []
    # Both columns use the same base-two scale, centered on parity.
    limit = (
        math.ceil(
            max(
                abs(math.log2(c / g))
                for parts in cases.values()
                for c, g in parts.values()
            )
        )
        or 1
    )
    columns = sorted({p for parts in cases.values() for p in parts})
    for (dimensions, case), parts in sorted(cases.items()):
        label = " × ".join(f"{n:,}" for n in dimensions)
        style = ""
        if case == "input":
            label += " · Input"
            style = ' class="original"'
        cells = []
        for part in columns:
            if part not in parts:
                cells.append('<td aria-label="Not benchmarked">—</td>')
                continue
            cpu, gpu = parts[part]
            ratio = cpu / gpu
            size = 50 * math.log2(ratio) / limit
            color = "gpu" if ratio >= 1 else "cpu"
            cells.append(
                f'<td title="CPU {cpu:,.3f} µs · GPU {gpu:,.3f} µs">'
                f'<span><i class="{color}" style="--bar-size:{size:.3f}%"></i>'
                f"<b>{ratio:.2f}×</b></span></td>"
            )
        rows.append(f'<tr{style}><th scope="row">{label}</th>{"".join(cells)}</tr>')
    return "\n".join(rows) + "\n"


def main():
    page = ROOT / "docs/index.html"
    original = page.read_text(encoding="utf-8")
    feedback = render((ROOT / "feedback.md").read_text(encoding="utf-8"))
    updated = replace_block(original, START, END, feedback)
    _, intro = (ROOT / "summary.md").read_text(encoding="utf-8").split("\n", 1)
    guide = render("# CUDA-X library guide\n" + intro, guide=True)
    updated = replace_block(
        updated, "<!-- Begin summary -->", "<!-- End summary -->", guide
    )
    folder = ROOT / "results"
    first = json.loads((folder / "day01-puzzle.json").read_text())
    daily = {
        day: json.loads((folder / f"day{day:02d}-l4.json").read_text())["results"]
        for day in range(2, 13)
    }
    updated = replace_block(
        updated,
        "<!-- Begin calendar -->",
        "<!-- End calendar -->",
        calendar_chart(original_times(first, daily)),
    )
    # Use the same full, host-to-host timings as the calendar.
    times = original_times(first, daily)

    def gpu_cell(match):
        day, part = int(match[3]), int(match[2])
        label = "CuPy" if (day, part) == (1, 1) else "Custom CuPy kernel"
        return (
            f'{match[1]}{label}</a><span class="time">'
            f'{times[day, part][1]:,.3f} µs</span></td>'
        )

    updated, count = re.subn(
        r'(<td data-label="GPU · Part (\d)"><a href="#day-(\d+)[^"]*">)'
        r'[^<]*</a><span class="time">[^<]*</span></td>',
        gpu_cell,
        updated,
    )
    if count != len(times):
        raise ValueError("Missing GPU result cells")
    queries = json.loads((ROOT / "results/data-processing-l4.json").read_text())
    updated = replace_block(
        updated,
        "<!-- Begin Parquet -->",
        "<!-- End Parquet -->",
        processing_table(queries["results"]),
    )
    selection = json.loads((ROOT / "results/day01-selection-l4.json").read_text())
    updated = replace_block(
        updated,
        "<!-- Begin selection -->",
        "<!-- End selection -->",
        selection_rows(selection["results"]),
    )
    chart = (ROOT / "docs/day-01-speedup.svg").read_text(encoding="utf-8")
    updated = replace_block(
        updated,
        "<!-- Begin chart -->",
        "<!-- End chart -->",
        inline_svg(chart, "overview") + "\n",
    )
    for day in range(3, 13):
        updated = replace_block(
            updated,
            f"<!-- Begin day {day} -->",
            f"<!-- End day {day} -->",
            speedup_chart(daily[day]),
        )
    if updated != original:
        page.write_text(updated, encoding="utf-8")


if __name__ == "__main__":
    main()
