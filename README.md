# cuda-x-ds-aoc2026

How large does an Advent of Code input have to be before a GPU beats a CPU?

| Day | Puzzle | Benchmarks |
| --- | --- | --- |
| **Day 1** | Multiply the three most common IDs in the list. Repeat with the three rarest. | [Part 1](#day-1-part-1) · [Polars and DuckDB](#polars-and-duckdb-with-sirius) · [Part 2](#day-1-part-2) |
| **Day 2** | Measure how far an object travels between waypoints. Two consecutive targets with the same label are six steps apart. | [Parts 1 and 2](#day-2-distance-between-waypoints) · [Speedup chart](https://raybell-nv.github.io/cuda-x-ds-aoc2026/day-02.html#speedup) |

[All 12 puzzles and CUDA-X library recommendations](summary.md) · [Benchmark site](https://raybell-nv.github.io/cuda-x-ds-aoc2026/)

![Day 1 GPU speedup on an NVIDIA L4. The fused Part 2 kernel achieved 1.46× versus NumPy on 1,993 IDs. Part 1 ranged from 0.72× to 2.38× on 10 million synthetic IDs.](docs/day-01-speedup.png)

[Download PNG](docs/day-01-speedup.png) · [Download SVG](docs/day-01-speedup.svg) · [Day 1 input](inputs/day01.txt) · [Puzzle timings](results/day01-puzzle.json) · [CUDA-X feedback](feedback.md)

Run `uv run day01_chart.py` with NVIDIA Sans or Arial installed to rebuild both
formats from the saved samples in `results/`. The chart compares each GPU
method to the CPU library below it. Values above 1× favor the GPU.

Read the [feedback on GitHub Pages](https://raybell-nv.github.io/cuda-x-ds-aoc2026/#feedback).
After editing [feedback.md](feedback.md), run `uv run render_feedback.py`
and commit the updated `docs/index.html` with the Markdown.

## Day 1, Part 1

[Day 1, Part 1](https://adventofcode.com/2026/day/1) asks for the product of the
three most frequent IDs. [day01.py](day01.py) compares pandas and native NVIDIA
cuDF using the same `value_counts()` operation. NumPy and CuPy use
`bincount` and `argpartition` to find the same three IDs. Both switch to
`unique(return_counts=True)` for negative IDs or a large ID range.

[View the HTML report](docs/day-01.html) · [Raw timings and versions](results/day01-l4.json)

On the same Intel Xeon and NVIDIA L4 machine, NumPy was fastest on the public
example (4.52 µs) and on the 1,993-ID puzzle input (10.65 µs).
The first tested size where cuDF beat pandas and 8-bit CuPy
beat NumPy was 3 million synthetic IDs. The table shows median times at
10 million IDs.

| Comparison | CPU | GPU including upload | Speedup |
| --- | ---: | ---: | ---: |
| pandas vs. cuDF | 50.87 ms | 32.15 ms | 1.58× |
| NumPy vs. CuPy | 19.85 ms | 24.72 ms | 0.80× |
| NumPy vs. CuPy with 8-bit upload | 19.85 ms | 11.77 ms | 1.69× |

All synthetic IDs fit in one byte. Converting them from 64 to 8 bits cut the
largest upload from 80 MB to 10 MB. The last row includes that CPU conversion.
With the original 64-bit IDs already on the GPU, CuPy took 2.38 ms.

### Polars and DuckDB with Sirius

[View the query engine report](docs/day-01-engines.html) · [Polars timings](results/day01-polars.json) · [DuckDB timings](results/day01-duckdb.json)

The same L4 and four CPU threads processed the same IDs as above. These
medians for 10 million synthetic rows include reading Parquet where indicated.
The first win is the smallest input tested where the GPU was faster.

| Engine and input | CPU | GPU | Speedup | First GPU win |
| --- | ---: | ---: | ---: | ---: |
| Polars, Parquet | 81.25 ms | 39.31 ms | 2.07× | 10M |
| DuckDB with Sirius, Parquet | 45.06 ms | 18.90 ms | 2.38× | 3M |
| Polars, host array | 45.81 ms | 63.34 ms | 0.72× | None through 10M |

[day01_engines.py](day01_engines.py) groups IDs, sorts by frequency and
returns the top three to Python. Both engines read identical uncompressed
Parquet files with dictionary encoding disabled. The JSON files include a
SHA-256 hash per file. Measurements include the scan, computation, transfers
and final product. File creation and startup are excluded. Caches may be warm.

Polars uses its in-memory CPU engine and a strict GPU engine that raises on
unsupported plans. A separate DuckDB connection runs the CPU query without
Sirius. The GPU connection disables CPU fallback and verifies a Sirius
completion event for each input in an untimed probe. The native in-memory
DuckDB table probe aborted in this Sirius build, so only Parquet results
are available for DuckDB.

### Reproduce the benchmark

Run the CPU benchmark with [uv](https://docs.astral.sh/uv/).

```sh
uv run --python 3.12 day01.py
```

To run all four libraries on a Linux NVIDIA GPU machine, use one environment
for the script dependencies and the CUDA libraries. The L4 run used CUDA 13.

```sh
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r day01.py 'cudf-cu13==26.12.*' 'cupy-cuda13x[ctk]>=14.0.1'
.venv/bin/python day01.py --gpu --output day01-results.json
```

For the query engine comparisons, use the same Linux environment with
[Polars GPU](https://docs.pola.rs/user-guide/gpu-support/) and a
[Sirius-compatible driver and kernel](https://duckdb.org/docs/2.0/core_extensions/sirius).
Install the DuckDB loader once. It selects and downloads the CUDA backend.
Run each pair separately to keep the GPU runtimes isolated.

```sh
uv pip install --python .venv/bin/python -r day01_engines.py
.venv/bin/python -c 'import duckdb; duckdb.sql("INSTALL httpfs; LOAD httpfs; SET http_timeout=900; INSTALL sirius; LOAD sirius; FROM sirius_status()").show()'
.venv/bin/python day01_engines.py polars --output day01-polars.json
.venv/bin/python day01_engines.py duckdb --output day01-duckdb.json
```

The default run checks the 21-row example (57 × 43 × 76 = 186,276), then
benchmarks seeded synthetic arrays from 1,000 to 10 million rows. The three
leading IDs account for 10%, 8%, and 6% of rows. The rest are drawn uniformly
from the other 97 IDs. This keeps the ID range small as the row count grows.

The [Day 1 input](inputs/day01.txt) contains all 1,993 IDs used for the puzzle
benchmarks. To check the example and this file on CPU, run
`uv run --python 3.12 day01.py --input inputs/day01.txt --sizes`.
To try a different input, save one ID per line in `inputs/local.txt` and change
the `--input` path. Git ignores all other files in `inputs/`.
Use `--sizes 10000 1000000` to select synthetic sizes.

### Loading IDs onto the GPU

For repeated solves, upload once and reuse the CuPy array. For IDs known to
fit in 0–65,535, a raw little-endian `uint16` file needs two bytes per ID.
The file has no header, so the reader must specify the dtype.

```python
from pathlib import Path

import cupy as cp
import numpy as np

# Convert once when the text input changes.
values = np.loadtxt("inputs/day01.txt", dtype=np.int64, ndmin=1)
if values.min() < 0 or values.max() > 65535:
    raise ValueError("ID outside uint16 range")
values.astype("<u2").tofile("inputs/day01.u16")

# Load the saved file for a new GPU session.
ids = np.frombuffer(Path("inputs/day01.u16").read_bytes(), dtype="<u2")
gpu_ids = cp.asarray(ids)
```

[day01_io.py](day01_io.py) compares text, raw binary, NumPy and Parquet on
the L4. It generates temporary files from the text input and checks every
GPU value. Run it in the CUDA 13 environment above.

```sh
.venv/bin/python day01_io.py inputs/day01.txt --output inputs/day01-io.json
```

The 101 warm trials time file reads through CUDA synchronization. The
`array` and `pinned` tests start from host memory. The `preallocated` tests
reuse buffers. File conversion, allocation of reusable buffers, CUDA startup
and correctness checks are outside the timer. The CUDA text decoder requires
exactly three ASCII digits and a line feed per record.

### Reading the results

- Each timing starts with parsed 64-bit integers and ends with the product as
  a Python integer. File I/O, parsing, data generation and validation are excluded.
- `cudf` and `cupy` include uploading the array. The `_resident` runs start
  with the data on the GPU. All GPU timings include returning the three IDs
  to the CPU and synchronizing CUDA.
- `cupy_packed` includes conversion to `uint8` and upload. It runs only when
  IDs fit in 0–255. The range check and method selection happen before timing.
- The script checks the IDs against Python's `Counter` on every run. It rejects
  ambiguous third-place ties and fewer than three distinct IDs.
- Times are medians of 11 runs after one warm-up. Speedup is CPU time divided
  by GPU time including upload. Values below 1 mean the CPU was faster.
  The optional JSON file contains every measured time in nanoseconds.

## Day 1, Part 2

[Part 2](https://adventofcode.com/2026/day/1#part2) multiplies the three least
frequent IDs **among those present**. [day01_part2.py](day01_part2.py) uses a
single CuPy CUDA kernel to build a histogram, select the four smallest
positive counts, and multiply the first three IDs. The fourth count detects
a tie for third place. The public example gives 55 × 45 × 78 = 193,050.

On the 1,993-ID input, the fused CuPy kernel took **11.97 µs** versus
**17.52 µs** for NumPy, a **1.46× speedup**. The standard CuPy histogram
took 1.21 ms. The timings cover repeated solves with a warm CUDA context.
One fresh Python invocation using the text input and a cached kernel took 0.79 s.

Run this in the CUDA 13 environment above on an Ampere or newer GPU with
mapped host memory. The kernel specializes in small inputs with IDs from
0 through 1,023. It accepts text or the raw little-endian file described above.

```sh
.venv/bin/python day01_part2.py inputs/day01.txt
.venv/bin/python day01_part2.py inputs/day01.u16 --benchmark --output inputs/day01-part2.json
```

For repeated calls, create one `FastSolver(ids.size)` and call `solve(ids)`
with same-length NumPy `uint16` arrays. Each call stages the input in pinned
host memory, replays a CUDA graph and returns a Python integer. The default
benchmark reports the median of 101 calls per method after five warm-ups.
It includes host staging and GPU synchronization. File reads, imports,
compilation, graph setup and verification against `Counter` are outside the timer.

## Day 2. Distance between waypoints

[Problem](https://adventofcode.com/2026/day/2) · [Solver](day02.py) ·
[HTML report](docs/day-02.html) · [Timing samples](results/day02-l4.json) ·
[Day 2 CUDA-X feedback](feedback.md#day-2)

**Part 1.** An object starts at `r` and moves forward to each target in order.
The waypoint labels `roygbv` repeat every six steps. Number them from 0 to 5.
Count how often the next rank is less than or equal to the current rank.
Multiply that count by six and add the final rank to get the total distance.
The CuPy kernel uses a warp vote to count 32 comparisons at once.

**Part 2.** Choose the farthest remaining target at each step. Matching
labels give the longest move, so the targets form groups in the order
`rvbgyo`, skipping absent labels. For `n` targets, the distance is
`6 * (n - 1) + last`, where `last` is the one-based position of the first
label in `oygbvr` that appears in the input. Python can search the original
bytes and stop at the first match.

The CPU was fastest for both parts on the 994 instructions. With 10 million
synthetic instructions, Part 1 on the L4 was **1.90× faster than NumPy** when
both started with the same pinned host array. From ordinary host memory the
extra staging copy brought the speedup down to **0.58×**. The direct Part 2
byte search was faster than every GPU method at all tested sizes.

Save a one-line program in `inputs/day02.txt` for the optional input case.
Omit `--input inputs/day02.txt` to run just the examples and generated data.
Use `--part 1` or `--part 2` to run a single part.

```sh
uv run day02.py --input inputs/day02.txt --sizes
uv run --with numpy --with pandas python -m unittest discover -s tests
```

With the [Day 1 CUDA environment](#reproduce-the-benchmark), run both parts
through 10 million instructions and check CUDA graph replay on changing inputs.

```sh
.venv/bin/python day02.py --gpu --input inputs/day02.txt --output inputs/day02-run.json
DAY02_TEST_GPU=1 .venv/bin/python -m unittest discover -s tests
```

## Share HTML with GitHub Pages

Site: https://raybell-nv.github.io/cuda-x-ds-aoc2026/

1. Add your HTML file and any assets to `docs/`, for example `docs/day-01.html`.
2. Commit and push to `main`.
3. After the Pages deployment finishes, share
   `https://raybell-nv.github.io/cuda-x-ds-aoc2026/day-01.html`.

For a shorter URL, use `docs/day-01/index.html` and share
`https://raybell-nv.github.io/cuda-x-ds-aoc2026/day-01/`.
Add links to `docs/index.html` to list pages on the homepage.

Use relative asset links, such as `./assets/chart.png`, so they work under the
repository's URL prefix. Commit any scripts, stylesheets, images, and data that
the page needs. Pages serves static files; Python and other server-side code must
run elsewhere or produce HTML ahead of time.

GitHub Pages publishes `docs/` on `main`, with Jekyll processing disabled by
`docs/.nojekyll`. Check deployments in the repository's **Actions** tab and
configuration under **Settings → Pages**.

Both this repository and its Pages site are public. GitHub Pages serves
`docs/`, and readers can access other tracked files through the repository.
