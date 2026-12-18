# Advent of Code 2026 with CUDA-X for Data Science

For the next GPU benchmarks, try **Day 3** for grid operations with CuPy,
**Day 6** for graph traversal with cuGraph, and **Day 10** for assignment
with cuOpt. Each has a natural way to split the work across many cells,
vertices, or robot–shelter pairs.

## Days 1–2 · Benchmarked on an NVIDIA L4

| Puzzle | What you need to do | Library fit and results |
| --- | --- | --- |
| [1 · Dusty Shed](https://adventofcode.com/2026/day/1) · Part 1 | Multiply the three IDs that appear most often. | **cuDF** can count IDs with `value_counts()`. **CuPy** can build a histogram with `bincount()` when the ID range is small. NumPy won on the 1,993-ID input. |
| [1 · Dusty Shed](https://adventofcode.com/2026/day/1#part2) · Part 2 | Multiply the three rarest IDs that actually appear. | A custom **CuPy** kernel counted IDs and selected the smallest positive counts in one pass over the input. It achieved **1.46×** NumPy’s speed on repeated solves. |
| [2 · Fulminating Farmland](https://adventofcode.com/2026/day/2) · Part 1 | Find how far a robot travels around a repeating sequence of colors. Repeating a color costs a full lap. | **CuPy** can compare adjacent colors in parallel and sum the lap crossings. NumPy won on the 994-instruction input. |
| [2 · Fulminating Farmland](https://adventofcode.com/2026/day/2#part2) · Part 2 | Rearrange the instructions so each move goes as far as possible. Find the new distance. | **CuPy** can find the final color with a minimum reduction. **Python’s byte search** can stop at the first matching color and won at every size tested. |

**Where scale changed the result.** These comparisons use 10 million synthetic
IDs or instructions. Each speedup divides the CPU median by the GPU median.

- [Day 1 counting](docs/day-01.html) reached **1.58×** with cuDF versus pandas, including upload. For [existing Parquet files](docs/day-01-engines.html), Polars GPU via cuDF reached **2.07×** versus Polars CPU, and DuckDB with Sirius reached **2.38×** versus DuckDB CPU.
- [Day 2 lap counting](docs/day-02.html) reached **1.90×** with fused CuPy versus NumPy when both started in pinned host memory. Starting in ordinary host memory added a staging copy and brought the result down to **0.58×**.

## Days 3–12 · Suggested approaches

These recommendations use the public Part 1 descriptions from the
[2026 calendar](https://adventofcode.com/2026). We haven’t benchmarked them yet.

| Puzzle | What you need to do | Library to try and why |
| --- | --- | --- |
| [3 · Foggy Forest](https://adventofcode.com/2026/day/3) | Count grid-aligned squares with trees at all four corners. | **CuPy** can compare four offset slices of a Boolean tree map for each side length and count positions where all four are true. |
| [4 · Perilous Pier](https://adventofcode.com/2026/day/4) | Find the shortest repeating pattern that fits each damaged barcode, then sum the lengths. | **CuPy** can test many candidate lengths in parallel. For length `p`, known colors at the same position modulo `p` must agree. Ignore `?` positions. |
| [5 · Rhythmic Factory](https://adventofcode.com/2026/day/5) | Sum the distinct numbers a microwave can display after at most three button presses from zero. | **Python sets** suit the short search. For many keypads, **cuDF** can deduplicate the generated values by keypad before summing. |
| [6 · Obscured Airfield](https://adventofcode.com/2026/day/6) | Identify the center light of a square grid using only its wiring list. | **cuGraph** can find the four corners by vertex degree. Run breadth-first search from each corner and find the light equally distant from all four. |
| [7 · Lava Flows](https://adventofcode.com/2026/day/7) | Locate a shovel from coordinates, offsets, and midpoints buried among unrelated clues. | **cuGraph** can follow dependencies from the shovel. **cuDF** can join coordinates to resolve many independent clues together. For one short chain, use a Python dictionary. |
| [8 · Word Pass](https://adventofcode.com/2026/day/8) | Repeatedly append reversed slices of a seed string, then read a specified substring. | **CuPy** can trace the requested character positions back to the seed in parallel, avoiding construction of the entire string. |
| [9 · Peaceful Parlor](https://adventofcode.com/2026/day/9) | Deduce damaged circuit traces from neighboring tiles and sum the position-weighted print times of known traces. | **CuPy** can store possible shapes as bit masks, eliminate incompatible connections across the grid, and repeat until nothing changes. |
| [10 · Icy Expanse](https://adventofcode.com/2026/day/10) | Move robots to separate shelters without collisions in as few moves as possible. Multiply the regional totals. | **cuGraph** can compute shortest routes. **cuOpt** can assign robots to shelters using those distances. Check that the moves can be scheduled without sharing a cell. |
| [11 · Sprawling Warehouse](https://adventofcode.com/2026/day/11) | Run a sequence of conditional arithmetic instructions to find the storage location of item 2026. | **Python** suits a single item because each step depends on the previous value. For a batch of item IDs, **CuPy** can update many accumulators in parallel. |
| [12 · Unfathomable Workshop](https://adventofcode.com/2026/day/12) | Find the shortest left-to-right path through a maze built by expanding nested room templates eight times. | Cache distances between doorways for repeated rooms. **CuPy** can combine batches of distances, and **cuGraph** can search a compact weighted graph if it fits in memory. |

## Library guides

[cuDF](https://docs.nvidia.com/cudf/latest/cudf/) ·
[CuPy](https://docs.cupy.dev/en/stable/) ·
[cuGraph](https://docs.nvidia.com/cugraph/latest/) ·
[cuOpt](https://docs.nvidia.com/cuopt/) ·
[Polars GPU](https://docs.pola.rs/user-guide/gpu-support/) ·
[DuckDB with Sirius](https://duckdb.org/docs/2.0/core_extensions/sirius)
