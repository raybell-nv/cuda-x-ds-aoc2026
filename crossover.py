# /// script
# requires-python = ">=3.12"
# ///
"""Find the input size where CUDA-X library code overtakes the CPU on each puzzle.

    uv run crossover.py [--results results/crossover] [--output results/crossover.json]

Every benchmark report in results/crossover/ times several methods per input
size. benchmarks.py writes the day reports and data_processing.py the Parquet
report. This
script sorts each method into one of four groups and compares their medians:

    cpu       NumPy, pandas, Numba, SciPy, Python, Polars CPU, DuckDB CPU
    library   GPU code built only from CUDA-X library calls: CuPy array
              functions, cuDF, pylibcugraph, cuVS, Polars GPU, DuckDB Sirius
    custom    hand-written CUDA launched through CuPy (RawKernel, RawModule)
    resident  a library method that starts with its input already on the GPU

The library and custom timings include uploading the input. "Wins from" is the
smallest tested size from which the fastest library method beats the fastest
CPU method at every larger size. "10x from" applies the same rule to a 10x
margin. Sizes are the synthetic scales each day script generates.
"""

import argparse
import json
from pathlib import Path

CPU = {
    "numpy", "numpy_pinned", "numpy_fft", "pandas", "numba", "numba_parallel",
    "numba_sparse", "numba_sparse_parallel", "numba_filtered", "numba_bfs",
    "numba_walk", "numba_runs", "numba_bounded", "python", "python_bitset",
    "scipy", "bytes", "polars_cpu", "polars_memory_cpu", "duckdb_cpu",
}
# Hand-written CUDA, or library calls mixed with hand-written CUDA.
CUSTOM = {
    "cupy_fused", "cupy_fused_pinned", "cupy_device_pack",
    "cupy_fft", "cupy_bfs", "fused",
}
# Days whose plain `cupy` method is a hand-written kernel.
CUSTOM_CUPY = {"04", "05", "06", "07", "08", "09", "10", "11", "12"}
# Names that mean a hand-written kernel only on some days.
CUSTOM_BY_DAY = {"03": {"cupy_packed"}}
# Parquet query engines in data_processing.py. Every GPU engine is a library.
PIPELINE_CPU = {"pandas", "pandas_nlargest", "polars_cpu", "duckdb"}

# The synthetic size field in each report.
AXIS = {
    "01": "rows", "02": "steps", "03": "height", "04": "symbols", "05": "keypads",
    "06": "height", "07": "systems", "08": "letters", "09": "height",
    "10": "regions", "11": "programs", "12": "tables",
}
UNITS = {
    "rows": "IDs", "steps": "instructions", "height": "grid side",
    "symbols": "symbols", "keypads": "keypads", "systems": "systems",
    "letters": "letters", "regions": "regions", "programs": "programs",
    "tables": "tables",
}
# CPU library each GPU library replaces, for like-for-like ratios.
COUNTERPART = {"cudf": "pandas", "cupy": "numpy", "polars_gpu": "polars_cpu",
               "sirius_gpu": "duckdb_cpu"}


def kind(day, name):
    if name in CPU:
        return "cpu"
    if name.endswith("_resident"):
        # Same code as the base method with the input already in GPU memory.
        base = kind(day, name.removesuffix("_resident"))
        return "resident" if base == "library" else "custom_resident"
    if name in CUSTOM or name in CUSTOM_BY_DAY.get(day, ()):
        return "custom"
    if day in CUSTOM_CUPY and name == "cupy":
        return "custom"
    return "library"


def load(folder):
    """Yield (day, part, size, {method: median_us}) for every synthetic case."""
    for path in sorted(folder.glob("day[01][0-9]-l4.json")):
        day = path.stem[3:5]
        for row in json.loads(path.read_text())["results"]:
            if row.get("case") != "synthetic":
                continue
            if "median_ms" in row:  # Day 1 reports milliseconds
                times = {k: v * 1000 for k, v in row["median_ms"].items()}
            else:
                times = row["median_us"]
            yield day, row.get("part", 1), row[AXIS[day]], times


def best(times, day, group):
    found = {k: v for k, v in times.items() if kind(day, k) == group}
    if not found:
        return None
    name = min(found, key=found.get)
    return name, found[name]


def first_from(sizes, ok):
    """Smallest size from which ok holds at this and every larger size."""
    start = None
    for size in sorted(sizes):
        if ok[size]:
            start = size if start is None else start
        else:
            start = None
    return start


def analyse(folder):
    table = {}
    for day, part, size, times in load(folder):
        table.setdefault((day, part), {}).setdefault(size, {}).update(times)
    rows = []
    for (day, part), by_size in sorted(table.items()):
        sizes = sorted(by_size)
        points = []
        for size in sizes:
            times = by_size[size]
            point = {"size": size}
            for group in ("cpu", "library", "custom", "resident"):
                found = best(times, day, group)
                if found:
                    point[group] = {"method": found[0], "us": round(found[1], 3)}
            pairs = {
                f"{gpu}/{cpu}": round(times[cpu] / times[gpu], 3)
                for gpu, cpu in COUNTERPART.items()
                if gpu in times and cpu in times and kind(day, gpu) == "library"
            }
            if pairs:
                point["like_for_like"] = pairs
            points.append(point)
        speedup = {
            p["size"]: p["cpu"]["us"] / p["library"]["us"]
            for p in points if "cpu" in p and "library" in p
        }
        if not speedup:
            continue
        largest = points[-1]
        resident = (
            largest["cpu"]["us"] / largest["resident"]["us"]
            if "resident" in largest and "cpu" in largest
            else None
        )
        rows.append({
            "day": int(day),
            "part": part,
            "axis": UNITS[AXIS[day]],
            "sizes": sizes,
            "library_wins_from": first_from(speedup, {s: v > 1 for s, v in speedup.items()}),
            "library_10x_from": first_from(speedup, {s: v >= 10 for s, v in speedup.items()}),
            "largest": largest["size"],
            "speedup_at_largest": round(speedup.get(largest["size"], float("nan")), 2),
            "resident_speedup_at_largest": resident and round(resident, 2),
            "points": points,
        })
    return rows


def ratio(value):
    return "–" if value is None else f"{value:.2f}×"


def size(value):
    return "not reached" if value is None else f"{value:,}"


def pipeline(folder):
    """The same crossover for Parquet queries, against the fastest CPU engine."""
    path = folder / "data-processing-l4.json"
    if not path.exists():
        return []
    series = {}
    for row in json.loads(path.read_text())["results"]:
        if row["case"] != "synthetic":
            continue
        day = row["day"]
        size = row.get("keypads") or row["rows"]
        label = {1: "IDs", 4: "symbols", 5: "keypads"}[day]
        if day == 1:
            label += ", 100 keys" if row["keys"] == 100 else ", many keys"
        times = {k: v * 1000 for k, v in row["median_ms"].items()}
        series.setdefault((day, label), {})[size] = times
    out = []
    for (day, label), by_size in sorted(series.items()):
        points = []
        for size in sorted(by_size):
            times = by_size[size]
            cpu = {k: v for k, v in times.items() if k in PIPELINE_CPU}
            gpu = {k: v for k, v in times.items() if k not in PIPELINE_CPU}
            c, g = min(cpu, key=cpu.get), min(gpu, key=gpu.get)
            points.append({
                "size": size,
                "cpu": {"method": c, "us": round(cpu[c], 3)},
                "library": {"method": g, "us": round(gpu[g], 3)},
            })
        speedup = {p["size"]: p["cpu"]["us"] / p["library"]["us"] for p in points}
        out.append({
            "day": day,
            "part": 1,
            "axis": label,
            "sizes": sorted(by_size),
            "library_wins_from": first_from(speedup, {k: v > 1 for k, v in speedup.items()}),
            "library_10x_from": first_from(speedup, {k: v >= 10 for k, v in speedup.items()}),
            "largest": points[-1]["size"],
            "speedup_at_largest": round(speedup[points[-1]["size"]], 2),
            "points": points,
        })
    return out


def markdown(rows, resident=True):
    lines = [
        "| Day | Part | Size axis | Library wins from | 10× from | Largest size | CPU → library at largest | Speedup |"
        + (" Input already on GPU |" if resident else ""),
        "| --- | ---: | --- | ---: | ---: | ---: | --- | ---: |" + (" ---: |" if resident else ""),
    ]
    for r in rows:
        last = r["points"][-1]
        cpu, lib = last.get("cpu"), last.get("library")
        trip = (
            f"{cpu['method']} {cpu['us'] / 1000:,.2f} ms → {lib['method']} {lib['us'] / 1000:,.2f} ms"
            if cpu and lib else ""
        )
        lines.append(
            f"| {r['day']} | {r['part']} | {r['axis']} | {size(r['library_wins_from'])} "
            f"| {size(r['library_10x_from'])} | {r['largest']:,} | {trip} "
            f"| {r['speedup_at_largest']:.2f}× |"
            + (f" {ratio(r.get('resident_speedup_at_largest'))} |" if resident else "")
        )
    return "\n".join(lines)


NAMES = {
    "numpy": "NumPy", "pandas": "pandas", "numba": "Numba", "scipy": "SciPy",
    "numba_parallel": "Numba, 4 threads", "numba_sparse": "Numba, sparse",
    "numba_sparse_parallel": "Numba, sparse, 4 threads", "numba_filtered": "Numba, filtered",
    "numba_walk": "Numba walk", "numba_bfs": "Numba BFS", "numba_runs": "Numba runs",
    "numba_bounded": "Numba, bounded", "bytes": "Python byte search",
    "polars_cpu": "Polars CPU", "duckdb": "DuckDB", "duckdb_cpu": "DuckDB",
    "cudf": "cuDF", "cudf_nlargest": "cuDF", "cudf_pandas": "cudf.pandas",
    "cudf_pandas_nlargest": "cudf.pandas", "cupy": "CuPy", "cupy_lib": "CuPy",
    "cupy_columns": "CuPy columns", "cupy_packed": "CuPy, packed upload",
    "cugraph": "cuGraph", "polars_gpu": "Polars GPU", "sirius": "DuckDB with Sirius",
    "sirius_gpu": "DuckDB with Sirius", "pandas_nlargest": "pandas",
    "polars_memory_cpu": "Polars CPU", "polars_memory_gpu": "Polars GPU",
}


CAPTIONS = {
    "solvers": "Library solvers against the fastest CPU method",
    "queries": "GPU query engines against the fastest CPU engine",
}


def label(method):
    return NAMES.get(method, method)


def html(rows, title):
    """One table for the report. Times are milliseconds at the largest size."""
    out = [
        f'<table aria-label="{CAPTIONS[title]}">',
        "  <thead><tr><th scope=\"col\">Puzzle</th><th scope=\"col\">Input</th>"
        "<th scope=\"col\">Minimum input for GPU speedup</th><th scope=\"col\">Minimum input for 10× speedup</th>"
        "<th scope=\"col\">Largest input · CPU → GPU</th><th scope=\"col\">Speedup</th>"
        + ("<th scope=\"col\">Input already on GPU</th>" if title == "solvers" else "")
        + "</tr></thead>",
        "  <tbody>",
    ]
    for r in rows:
        last = r["points"][-1]
        cpu, lib = last["cpu"], last["library"]
        part = f", Part {r['part']}" if r["day"] not in (12,) and title == "solvers" else ""
        out.append(
            f'    <tr><th scope="row"><a href="#day-{r["day"]:02d}">Day {r["day"]}</a>{part}</th>'
            f'<td>{r["axis"]}</td>'
            f'<td data-label="Minimum input for GPU speedup">{size(r["library_wins_from"])}</td>'
            f'<td data-label="Minimum input for 10× speedup">{size(r["library_10x_from"])}</td>'
            f'<td data-label="Largest input · CPU → GPU">{r["largest"]:,}: {label(cpu["method"])} '
            f'{cpu["us"] / 1000:,.2f} ms → {label(lib["method"])} {lib["us"] / 1000:,.2f} ms</td>'
            f'<td data-label="Speedup"><b>{r["speedup_at_largest"]:.2f}×</b></td>'
            + (
                f'<td data-label="Input already on GPU">{ratio(r.get("resident_speedup_at_largest"))}</td>'
                if title == "solvers"
                else ""
            )
            + "</tr>"
        )
    out += ["  </tbody>", "</table>"]
    return "\n".join(out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--results", type=Path, default=Path(__file__).parent / "results/crossover"
    )
    parser.add_argument("--output", type=Path)
    parser.add_argument(
        "--site", type=Path, help="Replace the crossover tables in this HTML page"
    )
    args = parser.parse_args()
    solvers, queries = analyse(args.results), pipeline(args.results)
    if args.output:
        report = {"solvers": solvers, "queries": queries}
        args.output.write_text(json.dumps(report, indent=2) + "\n")
    if args.site:
        page = args.site.read_text(encoding="utf-8")
        for key, rows in (("solvers", solvers), ("queries", queries)):
            begin, end = f"<!-- Begin crossover {key} -->", f"<!-- End crossover {key} -->"
            head, rest = page.split(begin)
            page = head + begin + "\n" + html(rows, key) + "\n" + end + rest.split(end)[1]
        args.site.write_text(page, encoding="utf-8")
    print("Solvers: fastest library method vs fastest CPU method\n")
    print(markdown(solvers))
    print("\nParquet queries: fastest GPU engine vs fastest CPU engine\n")
    print(markdown(queries, resident=False))
