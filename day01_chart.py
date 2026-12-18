# /// script
# requires-python = ">=3.12"
# dependencies = ["matplotlib>=3.9,<4"]
# ///
"""Render the Day 1 GPU speedups from the checked-in measurements."""

import json
from io import StringIO
from pathlib import Path
from statistics import median

import matplotlib as mpl
from matplotlib.figure import Figure
from matplotlib.font_manager import FontProperties, fontManager

ROOT = Path(__file__).resolve().parent
GREEN, BLACK, GRAY = "#76B900", "#1A1A1A", "#4B4B4B"


def load(name):
    return json.loads((ROOT / "results" / f"day01-{name}.json").read_text())


def measured(data, repeats):
    samples = data["samples_ns"]
    if any(len(s) != repeats or min(s) <= 0 for s in samples.values()):
        raise ValueError("Missing or invalid timing samples")
    return {k: median(s) / 1000 for k, s in samples.items()}


def render():
    puzzle = load("puzzle")
    scaled = [load(name) for name in ("l4", "polars", "duckdb")]
    size = 10_000_000
    if len({(s["seed"], s["repeats"]) for s in scaled}) != 1:
        raise ValueError("Synthetic inputs have different seeds or repeat counts")
    synthetic = {}
    for run in scaled:
        if any(
            run["environment"][k] != puzzle["environment"][k] for k in ("cpu", "gpu")
        ):
            raise ValueError("Hardware differs between runs")
        (case,) = (
            r for r in run["results"] if r["case"] == "synthetic" and r["rows"] == size
        )
        synthetic.update(measured(case, run["repeats"]))
    part2 = puzzle["part2"]
    actual = measured(part2, part2["repeats"])
    pairs = [
        (actual, "fused", "numpy", "Fused CuPy", "NumPy"),
        (synthetic, "cupy_packed", "numpy", "8-bit CuPy", "NumPy"),
        (synthetic, "cudf", "pandas", "cuDF", "pandas"),
        (synthetic, "cupy", "numpy", "64-bit CuPy", "NumPy"),
        (synthetic, "polars_memory_gpu", "polars_memory_cpu", "Polars", "Polars"),
        (synthetic, "sirius_gpu", "duckdb_cpu", "Sirius", "DuckDB"),
        (synthetic, "polars_gpu", "polars_cpu", "Polars", "Polars"),
    ]

    # NVIDIA Light External v2, NV26 Column Green. Use local fonts only.
    for file in Path("/Library/Fonts/Managed").glob("NVIDIASans*.ttf"):
        fontManager.addfont(file)
    available = {f.name for f in fontManager.ttflist}
    family = next((f for f in ("NVIDIA Sans", "Arial") if f in available), None)
    if not family:
        raise RuntimeError("Install NVIDIA Sans or Arial to render the chart.")
    mpl.rcParams.update({"svg.hashsalt": "aoc-day-1", "svg.fonttype": "path"})
    fig = Figure(figsize=(16, 9), facecolor="white")

    def label(x, y, text, size, weight="normal", color=BLACK, align="center"):
        font = FontProperties(family=family, weight=weight, size=size)
        return fig.text(
            x, y, text, ha=align, va="center", fontproperties=font, color=color
        )

    title = "GPU Speedup on Day 1 of Advent of Code 2026"
    label(0.05, 0.923, title, 32, "bold", align="left")
    label(
        0.05,
        0.851,
        f"Part 2 took {actual['fused']:.2f} microseconds on an NVIDIA L4 "
        f"and {actual['numpy']:.2f} microseconds on an Intel Xeon.",
        16,
        color=GRAY,
        align="left",
    )

    left, width = 0.10, 0.86
    x = [0, 1.30, 2.30, 3.30, 4.30, 5.60, 6.60]
    start, stop = -0.7, 7.2

    def page_x(pos):
        return left + (pos - start) * width / (stop - start)

    for pos, name, subtitle in (
        (0, "Part 2 · Puzzle", f"{puzzle['rows']:,} IDs"),
        (2.8, "Part 1 · Host memory", "10 million synthetic IDs"),
        (6.1, "Part 1 · Parquet", "10 million synthetic IDs"),
    ):
        label(page_x(pos), 0.751, name, 16, "bold")
        label(page_x(pos), 0.710, subtitle, 13, color=GRAY)

    ax = fig.add_axes((left, 0.275, width, 0.385))
    ax.set(xlim=(start, stop), ylim=(0, 2.76))
    ax.set_axis_off()
    for pos in (0.65, 4.95):
        ax.axvline(pos, ymin=-0.30, ymax=1.26, clip_on=False, color="#E0E0E0", lw=1)
    for tick in (0, 0.5, 1, 1.5, 2, 2.5):
        ax.axhline(
            tick,
            color=GRAY if tick in (0, 1) else "#E0E0E0",
            lw=1.2 if tick == 1 else 0.8,
            ls=(0, (5, 4)) if tick == 1 else "-",
        )
        label(
            0.087,
            0.275 + 0.385 * tick / 2.76,
            f"{tick:g}×",
            13,
            "bold" if tick == 1 else "normal",
            BLACK if tick == 1 else GRAY,
            "right",
        )
    ratios = [times[cpu] / times[gpu] for times, gpu, cpu, _, _ in pairs]
    ax.bar(x, ratios, width=1 / (1 + 3.33), color=GREEN, zorder=3)
    for pos, ratio, (_, _, _, gpu, cpu) in zip(x, ratios, pairs, strict=True):
        value = label(
            page_x(pos),
            0.275 + 0.385 * ratio / 2.76 + 0.021,
            f"{ratio:.2f}×",
            15,
            "bold",
        )
        # Keep the reference and grid lines from crossing the value labels.
        value.set_bbox({"facecolor": "white", "edgecolor": "none", "pad": 1.5})
        label(page_x(pos), 0.233, gpu, 13, "bold")
        label(page_x(pos), 0.191, cpu, 13, color=GRAY)
    label(0.087, 0.233, "GPU", 12, "bold", align="right")
    label(0.087, 0.191, "CPU", 12, color=GRAY, align="right")
    label(
        0.05,
        0.122,
        "Speedup = CPU time ÷ GPU time. Above 1×, the GPU was faster.",
        13,
        "bold",
        align="left",
    )
    label(
        0.05,
        0.080,
        f"Medians of {scaled[0]['repeats']} warm runs for Part 1 and {part2['repeats']} for Part 2. "
        "Timings include transfers, 8-bit conversion and Parquet reads where applicable.",
        12,
        color=GRAY,
        align="left",
    )
    env = puzzle["environment"]
    polars = scaled[1]["environment"]
    label(
        0.05,
        0.043,
        f"NumPy {env['numpy']} · pandas {env['pandas']} · CuPy {env['cupy']} · "
        f"cuDF {env['cudf']} · Polars {polars['polars']} · "
        f"DuckDB {scaled[2]['environment']['duckdb']}",
        12,
        color=GRAY,
        align="left",
    )
    dest = ROOT / "docs" / "day-01-speedup"
    fig.savefig(dest.with_suffix(".png"), dpi=160)
    svg = StringIO()
    fig.savefig(svg, format="svg", metadata={"Date": None, "Title": title})
    dest.with_suffix(".svg").write_text(
        "".join(line.rstrip() + "\n" for line in svg.getvalue().splitlines())
    )


if __name__ == "__main__":
    render()
