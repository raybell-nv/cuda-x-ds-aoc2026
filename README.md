# cuda-x-ds-aoc2026

How large does an Advent of Code input have to be before CUDA-X data
science libraries beat a CPU?

**Parquet query pipelines win first and by the most.** Reading the same
files, the fastest GPU engine beat the fastest CPU engine by **26–33×**
at the largest sizes tested: 100 million IDs with one million keys for
Day 1, and five million barcode symbols for Day 4. The GPU took the lead
from one million IDs and 50,000 symbols.

**cuOpt on Days 7 and 10.** [Independent checks](cuopt_check.py) recovered
both Day 7 coordinates and verified a 30-command route in Day 10’s first
region. CPU presolve resolved every check. Numba was faster.
[Timings and solver feedback](https://raybell-nv.github.io/cuda-x-ds-aoc2026/#day-10-cuopt)

**cuVS on Day 1.** With upload included, counting 999,976 synthetic 32-bit IDs
and selecting the three rarest took 0.902 ms with CuPy and cuVS, 1.079 ms with
CuPy alone and 1.362 ms with single-thread Numba.
[Full solves and selection benchmarks](https://raybell-nv.github.io/cuda-x-ds-aoc2026/#day-01-selection)

**cuDF experiments.** [Days 4 and 5, Part 1](https://raybell-nv.github.io/cuda-x-ds-aoc2026/#cudf-update)
also beat the CPU at scale in a follow-up run, bringing the combined count to
13 of 23 parts across runs. At five million symbols, Day 4 took 7.34 ms with
cuDF and CuPy or 6.08 ms with CuPy alone, versus 22.90 ms for Numba.
Day 5 took 35.56 ms at 65,536 keypads versus 41.62 ms for Numba.
[Methods and results](feedback.md) · [Samples](results/cudf/)

**In the December 19 sweep, library calls won on 11 of 23 parts**
within the tested sizes, by 1.17–9.42×. These use CuPy array functions,
cuDF and cuGraph, with no hand-written CUDA. They are compared with the
fastest CPU method, usually four-thread Numba. The biggest win was Day 5,
Part 2 (9.42× at 4,096 keypads). With the input already in GPU memory, as
in a GPU pipeline, Day 1 reached 18.46× and Day 11, Part 2 reached 4.18×.
Where a CPU solver avoids work entirely, such as Day 2's early-exit byte
search or Day 6's four-path walk, no library path caught up.

[Where CUDA-X libraries take over](#where-cuda-x-libraries-take-over) ·
[Scaling chart](https://raybell-nv.github.io/cuda-x-ds-aoc2026/#crossover) ·
[Original inputs](#original-inputs) ·
[Compare data processing libraries](https://raybell-nv.github.io/cuda-x-ds-aoc2026/#data-processing) ·
[Choosing a CPU baseline](#choosing-a-cpu-baseline) ·
[Data processing feedback](feedback.md#data-processing-feedback)

[Small-input crossover measurements](nearby.md) show where custom CuPy kernels
beat the CPU. Including upload, Day 10 Part 1 crossed at 64 synthetic regions
instead of 256, and Day 8 Part 1 crossed at 8,192 letters instead of 16,384.

[December 21 prepared-input tuning](prepared.md): nine L4 instances, one per
day with a CPU win. Reusable buffers, CUDA graphs and mapped outputs improved
GPU paths on seven days. The prepared Day 12 route solve beat the CPU; the
other targeted original inputs still favored the CPU. These paths include
custom CUDA compiled through CuPy, with setup costs reported separately.

[December 20 L4 tuning](vroom.md): all twelve days audited, with GPU library
improvements on nine days. Day 11 improved by 4.15× and 1.50× on the puzzle
input; Day 12's largest batch improved by 2.46×. The report includes raw samples,
cuDF query improvements, cuOpt model improvements and cuVS experiments. The
tables below retain their original measurement dates.

## Where CUDA-X libraries take over

[Crossover data](results/crossover.json) · [Raw samples](results/crossover/) · [Analysis script](crossover.py)

Each row gives the smallest tested size from which the GPU stays ahead at
every larger size, the size from which it stays at least 10× ahead, and
the medians at the largest size. GPU times include uploading the input
and returning the answer. The last solver column starts with the input
already in GPU memory. Rows that never win show where the GPU stops
being worth it for that puzzle.

**Parquet queries.** Fastest GPU engine (cuDF, cudf.pandas, Polars GPU or
DuckDB with Sirius) against the fastest CPU engine (pandas, Polars or DuckDB).

| Day | Part | Size axis | Library wins from | 10× from | Largest size | CPU → library at largest | Speedup |
| --- | ---: | --- | ---: | ---: | ---: | --- | ---: |
| 1 | 1 | IDs, 100 keys | 10,000,000 | not reached | 100,000,000 | duckdb 408.23 ms → sirius 116.07 ms | 3.52× |
| 1 | 1 | IDs, many keys | 1,000,000 | 10,000,000 | 100,000,000 | duckdb 3,458.25 ms → polars_gpu 133.38 ms | 25.93× |
| 4 | 1 | symbols | 50,000 | 500,000 | 5,000,000 | duckdb 3,780.05 ms → sirius 114.35 ms | 33.06× |
| 5 | 1 | keypads | 1,024 | not reached | 40,960 | duckdb 517.74 ms → sirius 69.47 ms | 7.45× |

**Puzzle solvers.** Fastest GPU method built only from CUDA-X library
calls against the fastest CPU method, including Numba.

| Day | Part | Size axis | Library wins from | 10× from | Largest size | CPU → library at largest | Speedup | Input already on GPU |
| --- | ---: | --- | ---: | ---: | ---: | --- | ---: | ---: |
| 1 | 1 | IDs | 3,000,000 | not reached | 100,000,000 | numpy 198.68 ms → cupy_packed 121.68 ms | 1.63× | 18.46× |
| 2 | 1 | instructions | 100,000,000 | not reached | 100,000,000 | numpy 44.13 ms → cudf 32.55 ms | 1.36× | 5.39× |
| 2 | 2 | instructions | not reached | not reached | 100,000,000 | bytes 0.00 ms → cupy 30.66 ms | 0.00× | 0.00× |
| 3 | 1 | grid side | not reached | not reached | 1,024 | numba_sparse 11.25 ms → cupy 116.36 ms | 0.10× | – |
| 3 | 2 | grid side | 256 | not reached | 256 | numba_sparse_parallel 11.37 ms → cupy_lib 8.16 ms | 1.39× | 1.66× |
| 4 | 1 | symbols | not reached | not reached | 5,000,000 | numba_parallel 22.92 ms → cudf 25.28 ms | 0.91× | – |
| 4 | 2 | symbols | not reached | not reached | 5,000,000 | numba_filtered 32.65 ms → cupy_lib 39.82 ms | 0.82× | 0.85× |
| 5 | 1 | keypads | not reached | not reached | 262,144 | numba_parallel 165.51 ms → cudf 188.46 ms | 0.88× | – |
| 5 | 2 | keypads | 64 | not reached | 4,096 | numba_parallel 1,068.55 ms → cupy_lib 113.44 ms | 9.42× | 5.34× |
| 6 | 1 | grid side | not reached | not reached | 641 | numba_walk 17.60 ms → cugraph 152.39 ms | 0.12× | 0.13× |
| 6 | 2 | grid side | not reached | not reached | 641 | numba_walk 10.71 ms → cugraph 562.07 ms | 0.02× | 0.02× |
| 7 | 1 | systems | not reached | not reached | 1,024 | numba_parallel 2.37 ms → cupy_lib 24.14 ms | 0.10× | 0.10× |
| 7 | 2 | systems | not reached | not reached | 1,024 | numba_parallel 9.48 ms → cupy_lib 63.65 ms | 0.15× | 0.16× |
| 8 | 1 | letters | 4,194,304 | not reached | 33,554,432 | numba_runs 79.07 ms → cupy_lib 39.12 ms | 2.02× | – |
| 8 | 2 | letters | 33,554,432 | not reached | 33,554,432 | numba_runs 79.51 ms → cupy_lib 41.37 ms | 1.92× | – |
| 9 | 1 | grid side | 768 | not reached | 1,536 | numba_parallel 13.24 ms → cupy_lib 2.12 ms | 6.24× | – |
| 9 | 2 | grid side | not reached | not reached | 1,536 | numba 481.58 ms → cupy_lib 624.76 ms | 0.77× | – |
| 10 | 1 | regions | 16,384 | not reached | 16,384 | numba 41.94 ms → cupy_lib 35.86 ms | 1.17× | 1.29× |
| 10 | 2 | regions | 4,096 | not reached | 16,384 | numba_parallel 302.43 ms → cupy_lib 182.34 ms | 1.66× | 1.68× |
| 11 | 1 | programs | not reached | not reached | 32,768 | numba_parallel 5.68 ms → cupy_columns 32.78 ms | 0.17× | 0.31× |
| 11 | 2 | programs | 32,768 | not reached | 32,768 | numba_parallel 66.09 ms → cupy_columns 30.17 ms | 2.19× | 4.18× |
| 12 | 1 | tables | 64 | not reached | 32,768 | numba_parallel 615.54 ms → cupy_columns 222.86 ms | 2.76× | – |

- The December 19 runs used four NVIDIA L4 instances of the same type as
  the original results (Intel Xeon @ 2.20 GHz, four vCPUs), one day per
  process. The query sweep ran on its own instance.
- Library methods use only CuPy array functions, cuDF, pylibcugraph and
  cupyx.scipy in the timed path. Hand-written kernels (`cupy`,
  `cupy_fused`, `cupy_packed` on Day 3) are timed alongside them but
  excluded from these tables. They remain the fastest GPU option on
  most days.
- cuDF and cuGraph allocate from an RMM device pool
  ([gpu_pool.py](gpu_pool.py)). Day 2 uses the default allocator because
  its CUDA graph captures cannot allocate from the pool.
- Library methods pay a fixed cost of 2–25 ms per solve from dozens of
  small launches and host synchronizations. Day 4, Day 5 Part 1, Day 7,
  Day 9 Part 2 and Day 11 Part 1 stay behind within the tested sizes,
  although the gap narrows as the inputs grow.
- Day 4 (2 and 5 million symbols) and Day 10 (4,096 and 16,384 regions)
  added their largest sizes in a second run on the same instance.

Rebuild the tables from the raw reports with `uv run crossover.py`.
Regenerate the reports on a CUDA 13 machine with
`uv run benchmarks.py --output results/crossover` and
`uv run data_processing.py --output results/crossover/data-processing-l4.json`.

## Original inputs

On the original inputs, the Intel Xeon won 14 of 23 timed parts and the
NVIDIA L4 won 9. The [12-day chart](https://raybell-nv.github.io/cuda-x-ds-aoc2026/#overview)
shows the speedup and time saved for each part, including GPU transfers.
The largest GPU speedup came on Day 3 (53.68×), while Day 10 saved the
most time per solve (34.69 ms). Every one of those GPU wins used a custom
CUDA kernel.

| Day | Puzzle | Benchmarks |
| --- | --- | --- |
| **Day 1** | Multiply the three most common IDs in the list. Repeat with the three rarest. | [Part 1](#day-1-part-1) · [cuVS selection](#selecting-three-ids-with-cuvs) · [Polars and DuckDB](#polars-and-duckdb-with-sirius) · [Part 2](#day-1-part-2) |
| **Day 2** | Measure how far an object travels between waypoints. Two consecutive targets with the same label are six steps apart. | [Parts 1 and 2](#day-2-distance-between-waypoints) · [Speedup chart](https://raybell-nv.github.io/cuda-x-ds-aoc2026/#speedup) |
| **Day 3** | Count squares whose corners are all marked. First count grid-aligned squares, then include every rotation. | [Parts 1 and 2](#day-3-counting-squares) · [Speedup chart](https://raybell-nv.github.io/cuda-x-ds-aoc2026/#day-03-speedup) |
| **Day 4** | Find the shortest pattern that fits the known colors in each row, then in all the rows joined together. | [Parts 1 and 2](#day-4-finding-repeating-patterns) · [Speedup chart](https://raybell-nv.github.io/cuda-x-ds-aoc2026/#day-04-speedup) |
| **Day 5** | Sum the distinct numbers reachable from zero, first with three presses and then with a four-digit display. | [Parts 1 and 2](#day-5-reachable-numbers) · [Speedup chart](https://raybell-nv.github.io/cuda-x-ds-aoc2026/#day-05-speedup) |
| **Day 6** | Find the center of a square grid from its connections. Use three known positions to locate a fourth point. | [Parts 1 and 2](#day-6-reconstructing-a-grid) · [Speedup chart](https://raybell-nv.github.io/cuda-x-ds-aoc2026/#day-06-speedup) |
| **Day 7** | Use coordinates, offsets and midpoints to locate two targets. Some points have several definitions. | [Parts 1 and 2](#day-7-calculating-coordinates) · [Speedup chart](https://raybell-nv.github.io/cuda-x-ds-aoc2026/#day-07-speedup) |
| **Day 8** | Append reversed slices of a string. Read 16 letters, then read another 16 starting 100 trillion positions later. | [Parts 1 and 2](#day-8-reading-a-growing-string) · [Speedup chart](https://raybell-nv.github.io/cuda-x-ds-aoc2026/#day-08-speedup) |
| **Day 9** | Repair circuit traces using local connections, then require every trace to belong to one loop. | [Parts 1 and 2](#day-9-repairing-a-circuit-board) · [Speedup chart](https://raybell-nv.github.io/cuda-x-ds-aoc2026/#day-09-speedup) |
| **Day 10** | Get every robot to a shelter in as few commands as possible. First direct one robot at a time, then broadcast to the whole region. | [Parts 1 and 2](#day-10-routing-robots-to-shelters) · [Speedup chart](https://raybell-nv.github.io/cuda-x-ds-aoc2026/#day-10-speedup) |
| **Day 11** | Run a program starting at 2026. Then count every integer location ID that makes the same program return 2026. | [Parts 1 and 2](#day-11-finding-matching-locations) · [Speedup chart](https://raybell-nv.github.io/cuda-x-ds-aoc2026/#day-11-speedup) |
| **Day 12** | Find the shortest route across a maze built by expanding room templates eight times. | [Solution](#day-12-crossing-a-recursive-maze) · [Speedup chart](https://raybell-nv.github.io/cuda-x-ds-aoc2026/#day-12-speedup) |

[All 12 puzzles and CUDA-X library recommendations](summary.md) · [Benchmark site](https://raybell-nv.github.io/cuda-x-ds-aoc2026/) · [Run the benchmarks](#reproduce-the-benchmark)

![Day 1 GPU speedup on an NVIDIA L4. The fused Part 2 kernel achieved 1.48× versus NumPy on 1,993 IDs. Part 1 ranged from 0.75× to 2.29× on 10 million synthetic IDs.](docs/day-01-speedup.png)

[Download PNG](docs/day-01-speedup.png) · [Download SVG](docs/day-01-speedup.svg) · [Day 1 input](inputs/day01.txt) · [Puzzle timings](results/day01-puzzle.json) · [CUDA-X feedback](feedback.md)

Run `uv run day01_chart.py` with NVIDIA Sans or Arial installed to rebuild both
formats from the saved samples in `results/`. The chart compares each GPU
method to the CPU library below it. Values above 1× favor the GPU.

Read the [feedback on GitHub Pages](https://raybell-nv.github.io/cuda-x-ds-aoc2026/#feedback).
See [how to update the page](#share-html-with-github-pages) after changing the chart or Markdown.

### Does KvikIO speed up Day 1 Part 1?

Only at 10 million synthetic IDs with `KVIKIO_COMPAT_MODE=ON` on the
Brev GCP L4 (g2-standard-4, ext4). Reading 40 MB of fixed-width text and
returning the answer took 11.04 ms versus 13.68 ms with a reused pinned
buffer. A repeat measured 10.22 versus 12.49 ms. The original 1,993 IDs,
100K and 1M all took longer with KvikIO. Default settings lost at every
size, reaching 196.53 ms versus 13.31 ms on the 40 MB file. We did not
verify hardware GPUDirect Storage activity.

Run `uv run day01_kvikio.py inputs/day01.txt` with and without the
environment variable. Save day01-kvikio.json between runs. Both readers
use the same CuPy decode, histogram and selection. Each median covers
31 randomized trials after three warm-ups, from file open to product
with warm files and reusable buffers. The separate uint16 trials assume
preconverted files. Conversion alone took 329–390 ms at 10M.

[Default](results/day01-kvikio.json) · [Compatibility mode](results/day01-kvikio-compat.json) · [Repeat](results/day01-kvikio-repeat.json)

## Choosing a CPU baseline

For a library migration, keep the algorithm and data format fixed. Compare
NumPy with CuPy, pandas with cuDF or `cudf.pandas`, and each query engine
with its own GPU mode. To choose a solver, include optimized CPU code such
as Numba and custom CUDA kernels. Using different algorithms measures the
combined effect of the algorithm and hardware.

[Day 3, Part 1](results/day03-l4.json) illustrates how the answer changes.
All three comparisons start from the same 141 × 141 Boolean grid in host
memory and return 392. Times include packing where used, transfers and
return of the result, after warm-up.

| Comparison | CPU (µs) | GPU (µs) | CPU time ÷ GPU time |
| --- | ---: | ---: | ---: |
| Same array slices | NumPy 1,584.174 | CuPy 15,141.734 | 0.10× |
| Both pack bits on the CPU | Numba, four threads 301.943 | Custom CuPy 34.541 | 8.74× |
| Fastest tested on each processor | Numba, marked pairs 48.108 | Custom CuPy, pack on GPU 27.588 | 1.74× |

## Data processing with CUDA-X

[Interactive results](https://raybell-nv.github.io/cuda-x-ds-aoc2026/#data-processing) ·
[Benchmark](data_processing.py) · [Raw samples](results/data-processing-l4.json)

The Parquet benchmark compares seven execution paths on the same
uncompressed Parquet files. Each cell below shows **CPU → GPU** medians
in milliseconds for a large synthetic case. Both cuDF columns use the
same pandas CPU baseline. The query engines use four CPU threads.

| Query | Native cuDF | cudf.pandas | Polars GPU | DuckDB with Sirius |
| --- | ---: | ---: | ---: | ---: |
| Day 1, 10M IDs, 100 keys | 122.62 → 28.36 | 122.62 → 38.95 | 66.66 → 38.52 | 45.18 → 19.52 |
| Day 1, 10M IDs, 1M keys | 823.30 → 48.20 | 823.30 → 53.79 | 535.47 → 44.98 | 301.37 → 24.51 |
| Day 4, 2M symbols | 4,771.91 → 87.76 | 4,771.91 → 147.44 | 2,589.29 → 101.89 | 1,511.77 → 50.31 |
| Day 5, 10.24M candidates | 635.79 → 33.59 | 635.79 → 27.76 | 334.93 → 51.78 | 135.06 → 25.12 |

- **Day 1** counts 64-bit IDs and selects the three leaders. Synthetic
  inputs keep the leading shares at 10%, 8% and 6%. The remaining keys
  occur evenly, unlike the random tail in the original Day 1 benchmark.
  The raw samples include an alternative using unsorted counts and `nlargest(3)`.
- **Day 4** solves Part 1 from one row per symbol plus a small lookup
  table of positions and possible periods for widths up to 16. The
  [query](barcode_query.py) includes the join, all grouping steps and
  the final sum. Unknown colors impose no constraint.
- **Day 5** isolates Part 1 deduplication and summation. Each nine-button
  keypad supplies 1,000 rows including skips. Deduplicate pairs of keypad
  and value so two keypads can both contribute a particular number.
  Generating the candidates is outside the timer.

Run the comparison separately on a CUDA 13 Linux host with the same
[Sirius prerequisites](#reproduce-the-benchmark) as Day 1.

```sh
uv run data_processing.py
```

The script reads the included Day 1 file and optionally `inputs/day04.txt`
and `inputs/day05.txt`. The Part 1 examples for Days 4 and 5 and the
synthetic cases run without private inputs. Use `--quick --repeats 3`
for a small check or `--engines pandas cudf cudf_pandas` to select a subset.
It writes to `inputs/recheck/data-processing-l4.json` by default.

### Day 4 with Presto Native and Velox

[Raw samples and operators](results/presto-day04.json) · [Query client](presto_day04.py) · [Docker configuration](presto_day04.sh)

Run `bash presto_day04.sh` on an otherwise idle Linux GPU host with Docker,
NVIDIA Container Toolkit, curl and uv. Use a fresh checkout with port 18080
available. The script creates a local `native/` directory, runs a Java
coordinator and a single GPU-capable Velox worker, then stops its containers.
It pins the image digests for Presto 0.300 and Presto Native GPU nightly.
The worker advertises the coordinator's full version string for discovery.

Both plans use one host. The distributed plan exchanges intermediate
results between stages. The single-node plan sets
`single_node_execution_enabled=true`. Both use
`optimize_hash_generation=false` and `partial_aggregation_strategy=NEVER`.
The worker restarts with cuDF enabled or disabled. Inspect the operator
summaries in each JSON line for the operator name, input rows and output
rows from the last trial.

The client registers two external Hive tables per size and checks each
answer against the Day 4 CPU solver. Each sample times SQL submission
through receipt of the scalar over local HTTP. This includes planning,
Parquet reads, the join and all reductions. Startup, file preparation,
table registration, two warmups and operator inspection are outside
the five timed trials. Compare the medians within each plan.

### Day 1 with Spark, Dask and Ray

[Raw timings and Spark plans](results/distributed-l4.json) · [Benchmark](distributed_query.py)

Run on a four-vCPU CUDA 13 Linux host with one L4. The Spark RAPIDS
Accelerator JAR is separate from the Python environment.

```sh
export RAPIDS_JAR="$PWD/rapids-4-spark_2.12-26.10.2.jar"
curl -fL "https://repo.maven.apache.org/maven2/com/nvidia/rapids-4-spark_2.12/26.10.2/${RAPIDS_JAR##*/}" -o "$RAPIDS_JAR"
for engine in spark dask ray; do
  uv run distributed_query.py "$engine"
  uv run distributed_query.py "$engine" --gpu
done
```

Each query reads one uncompressed Parquet file, counts IDs and returns
the three most frequent IDs to Python. File creation, worker startup and
two warmups are outside the five timed trials. Each result is checked
against NumPy. The synthetic cases have 100 distinct IDs.

Spark uses four local threads and four shuffle partitions with adaptive
execution disabled. The GPU run checks for GPU hash aggregation in each
physical plan. Dask uses its local scheduler and reduces to one partition.
Ray uses one persistent actor running pandas or cuDF, including the remote
call and return. This measures single-host latency. Ray Data and multi-node
scaling are outside this comparison.

Each engine runs in its own process. After two warm-ups, 11 timed runs
include the scan, query construction, computation and return to Python.
Each result is checked against the puzzle reference. Parquet creation,
startup and validation are excluded. File caches may be warm. The runner
checks accelerator activation and sets `CUDF_PANDAS_FAIL_ON_FALLBACK=1`,
uses `pl.GPUEngine(raise_on_fail=True)` and verifies one Sirius completion
per query in a separate probe with DuckDB fallback disabled. These checks
establish the execution path. They do not time individual GPU operators.

For the [allocator comparison](results/allocator-l4.json), rerun native cuDF
and accelerated pandas with the same CUDA memory resource and with an RMM
device pool. Each process initializes its allocator before timing. The pool
reserves 80% of free device memory to match the accelerator's pool setting.

```sh
uv run data_processing.py --engines cudf cudf_pool cudf_pandas_cuda cudf_pandas_pool cudf_pandas --output inputs/recheck/allocator-l4.json
```

The two accelerated variants set `CUDF_PANDAS_RMM_MODE` to `cuda` and
`pool` respectively. Leave it unset for the default. On the largest Day 5
case the default settings gave 33.83 ms for cuDF and 28.30 ms for
`cudf.pandas`. With a device pool both were close to 22 ms. See
[the maintainer notes](feedback.md#data-processing-feedback) for the controls.

## Day 1, Part 1

[Day 1, Part 1](https://adventofcode.com/2026/day/1) asks for the product of the
three most frequent IDs. [day01.py](day01.py) compares pandas and native NVIDIA
cuDF using the same `value_counts()` operation. NumPy and CuPy use
`bincount` and `argpartition` to find the same three IDs. Both switch to
`unique(return_counts=True)` for negative IDs or a large ID range.

[View the HTML report](https://raybell-nv.github.io/cuda-x-ds-aoc2026/#day-01-arrays) · [Raw timings and versions](results/day01-l4.json)

On the same Intel Xeon and NVIDIA L4 machine, NumPy was fastest on the public
example (5.054 µs) and on the 1,993-ID puzzle input (10.745 µs).
The first tested size where 8-bit CuPy beat NumPy was 3 million synthetic
IDs. cuDF first beat pandas at 10 million IDs. The table shows median
times at that size.

| Comparison | CPU | GPU including upload | Speedup |
| --- | ---: | ---: | ---: |
| pandas vs. cuDF | 51.03 ms | 30.62 ms | 1.67× |
| NumPy vs. CuPy | 20.43 ms | 25.47 ms | 0.80× |
| NumPy vs. CuPy with 8-bit upload | 20.43 ms | 11.77 ms | 1.74× |

All synthetic IDs fit in one byte. Converting them from 64 to 8 bits cut the
largest upload from 80 MB to 10 MB. The last row includes that CPU conversion.
With the original 64-bit IDs already on the GPU, CuPy took 2.16 ms.

### Selecting three IDs with cuVS

[Selection table](https://raybell-nv.github.io/cuda-x-ds-aoc2026/#day-01-selection) ·
[Script](day01_selection.py) · [Raw timings](results/day01-selection-l4.json) ·
[Maintainer feedback](https://raybell-nv.github.io/cuda-x-ds-aoc2026/#cuvs)

**For one million precomputed counts, cuVS was fastest.** Its median of
226.43 µs includes returning three IDs from the L4. CuPy took 835.80 µs
using negated counts and 1,052.37 µs using direct selection. cuDF
`nlargest(3)` took 1,435.93 µs. The fastest CPU method, a single-threaded
Numba scan, took 1,131.52 µs. On the original 500 counts, that scan won
both queries, taking 6.51 µs for the most frequent IDs and 6.55 µs for
the rarest. Compare NumPy with CuPy for `argpartition` and pandas with
cuDF for `nlargest` and `nsmallest`.

**Including counting reduced the advantage.** A second experiment started
with the same ten million int64 IDs in a cuDF Series on the L4. There were
one million groups. The two paths that negate counts reused score buffers
sized for that known group count. Their timings include converting integer
counts to float32. The other three paths kept the integer counts.

| Counting and selection | Median (ms) |
| --- | ---: |
| cuDF sorted `value_counts()` and slice | 19.40 |
| cuDF unsorted counts and `nlargest(3)` | 18.50 |
| cuDF unsorted counts and CuPy `argpartition` | 18.80 |
| cuDF unsorted counts and CuPy on negated counts | 18.69 |
| cuDF unsorted counts and cuVS on negated counts | 18.14 |

Run the experiment separately on a CUDA 13 Linux host. The script uses
the cuVS 26.12 wheel's C interface with DLPack and requires no C++ build.

```sh
uv run day01_selection.py
```

The script reads `inputs/day01.txt`, regenerates both ten-million-row
[synthetic cases](data_processing.py) with seed 2026 and writes
`inputs/recheck/day01-selection-l4.json`. For selection alone it shuffles
the observed ID and count pairs once and puts identical int64 IDs and
float32 counts in host and device memory. Every count fits exactly.
Synthetic cases have ties among the least frequent IDs, so only the
original input runs Part 2.

Each case rotates the method order across five warm-ups and 51 measured
trials. Timings include GPU synchronization and the three IDs in Python.
Every trial checks the IDs against a Python counter outside the timer.
Counting is timed only in the second experiment. Both exclude upload,
compilation and setup, including the RMM pool, cuVS resources and output
buffers. cuVS returns three positions. CuPy's `argpartition` returns an
index array for every entry, and the DataFrame methods return ranked
series. These are timings for the full selection calls from Python.

### Polars and DuckDB with Sirius

[View the query engine report](https://raybell-nv.github.io/cuda-x-ds-aoc2026/#day-01-engines) · [Polars timings](results/day01-polars.json) · [DuckDB timings](results/day01-duckdb.json)

The same L4 and four CPU threads processed the same IDs as above. These
medians for 10 million synthetic rows include reading Parquet where indicated.
The first win is the smallest input tested where the GPU was faster.

| Engine and input | CPU | GPU | Speedup | First GPU win |
| --- | ---: | ---: | ---: | ---: |
| Polars, Parquet | 65.35 ms | 36.01 ms | 1.81× | 10M |
| DuckDB with Sirius, Parquet | 45.77 ms | 19.99 ms | 2.29× | 3M |
| Polars, host array | 46.07 ms | 61.71 ms | 0.75× | None through 10M |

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

On a Linux machine with an Ampere or newer NVIDIA GPU, CUDA 13 support, and
[a Sirius-compatible driver and kernel](https://duckdb.org/docs/2.0/core_extensions/sirius),
run all twelve days with [uv](https://docs.astral.sh/uv/).

```sh
uv run benchmarks.py
```

[The runner](benchmarks.py) sets up one Python environment, loads the DuckDB
Sirius extension, checks the answers and saves fifteen reports to
`inputs/recheck/`. It leaves the [published results](results/) untouched.
The repository includes the puzzle inputs. To use your own, save a waypoint sequence in `inputs/day02.txt`,
a grid in `inputs/day03.txt`, one barcode per line in `inputs/day04.txt`,
the keypad buttons in `inputs/day05.txt`, the wiring list in
`inputs/day06.txt`, the location instructions in `inputs/day07.txt`, the
string parameters in `inputs/day08.txt`, the circuit board in
`inputs/day09.txt`, the robot maps in `inputs/day10.txt`, the
accumulator program in `inputs/day11.txt` and the room diagrams in
`inputs/day12.txt`. Use `--day` with a number from 1 to 12 to run
one day in the same environment.

The December 18, 2026 run used an Intel Xeon and NVIDIA L4 with Python 3.12.16.
We used the newest stable versions that worked together with cuDF.

| CPU library | GPU library |
| --- | --- |
| NumPy 2.4.6 | CuPy 14.3.0 |
| Numba 0.64.0 | CuPy 14.3.0 with custom CUDA kernels |
| Numba 0.64.0 and SciPy 1.18.1 | cuGraph via pylibcugraph 26.12.0 |
| pandas 3.0.6 | cuDF 26.12.0 |
| Polars 2.1.0 | Polars 2.1.0 with cudf-polars 26.12.0 |
| DuckDB 2.0.1 | DuckDB 2.0.1 with Sirius |

The Day 1 benchmark checks the 21-row example (57 × 43 × 76 = 186,276), then
benchmarks seeded synthetic arrays from 1,000 to 10 million rows. The three
leading IDs account for 10%, 8%, and 6% of rows. The rest are drawn uniformly
from the other 97 IDs. This keeps the ID range small as the row count grows.

The [Day 1 input](inputs/day01.txt) contains all 1,993 IDs used for the puzzle
benchmarks. To check the example and this file on CPU, run
`uv run --python 3.12 day01.py --input inputs/day01.txt --sizes`.
To try a different input, save one ID per line in `inputs/local.txt` and change
the `--input` path. Git ignores files in `inputs/` other than `dayNN.txt`.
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
GPU value. To run just the loading test, use the following command.

```sh
uv run day01_io.py inputs/day01.txt --output inputs/day01-io.json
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

On the 1,993-ID input, the fused CuPy kernel took **11.84 µs** versus
**17.56 µs** for NumPy, a **1.48× speedup**. The standard CuPy histogram
took 1.22 ms. The timings cover repeated solves with a warm CUDA context.

Run this in the CUDA 13 environment above on an Ampere or newer GPU with
mapped host memory. The kernel specializes in small inputs with IDs from
0 through 1,023. It accepts text or the raw little-endian file described above.

```sh
uv run day01_part2.py inputs/day01.txt
uv run day01_part2.py inputs/day01.u16 --benchmark --output inputs/day01-part2.json
```

For repeated calls, create one `FastSolver(ids.size)` and call `solve(ids)`
with same-length NumPy `uint16` arrays. Each call stages the input in pinned
host memory, replays a CUDA graph and returns a Python integer. The default
benchmark reports the median of 101 calls per method after five warm-ups.
It includes host staging and GPU synchronization. File reads, imports,
compilation, graph setup and verification against `Counter` are outside the timer.

## Day 2. Distance between waypoints

[Problem](https://adventofcode.com/2026/day/2) · [Solver](day02.py) ·
[HTML report](https://raybell-nv.github.io/cuda-x-ds-aoc2026/#day-02) · [Timing samples](results/day02-l4.json) ·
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

On the 994 instructions, NumPy won Part 1 in **2.685 µs** and Python byte
search won Part 2 in **0.499 µs**. At 10 million synthetic instructions,
the fused Part 1 CuPy kernel reached **1.88×** NumPy’s speed when both
started with the same pinned host array. From ordinary host memory the
extra staging copy brought the ratio down to **0.59×**. The direct Part 2
byte search won at every tested size.

Save a one-line program in `inputs/day02.txt` for the optional input case.
Omit `--input inputs/day02.txt` to run just the examples and generated data.
Use `--part 1` or `--part 2` to run a single part.

```sh
uv run day02.py --input inputs/day02.txt --sizes
uv run --python 3.12 --with numpy==2.4.6 --with pandas==3.0.6 --with numba==0.64.0 python -m unittest discover -s tests
```

The [full benchmark](#reproduce-the-benchmark) runs both parts on the CPU
and GPU through 10 million instructions.

## Day 3. Counting squares

[Problem](https://adventofcode.com/2026/day/3) · [Solver](day03.py) ·
[Speedup chart](https://raybell-nv.github.io/cuda-x-ds-aoc2026/#day-03-speedup) ·
[Timing samples](results/day03-l4.json) · [Day 3 feedback](feedback.md#day-3)

On the 141 × 141 input, 1,545 cells contain `#`. Count each square with four
marked corners once. Part 2 includes the 392 grid-aligned squares from Part 1
and 1,584 more at other angles.

| Task | Answer | Fastest CPU tested | Custom CuPy with upload | Speedup |
| --- | ---: | ---: | ---: | ---: |
| Part 1, grid-aligned | 392 | Numba, 48.108 µs | 27.588 µs | 1.74× |
| Part 2, all angles | 1,976 | Numba on four threads, 1,924.748 µs | 35.857 µs | 53.68× |

The CPU baseline pairs marked cells and checks the remaining two corners.
The CuPy kernel packs 32 adjacent columns into a word. It aligns four masks,
intersects them and counts the set bits. For a bounding box spanning `d`
steps, the corners in (column, row) order are `(b, 0)`, `(d, b)`,
`(d - b, d)` and `(0, d - b)`. Part 1 uses `b = 0`. Part 2 tries every
`0 <= b < d`, so the same orientation never counts twice.

Save an optional rectangular grid of `#` and `.` in `inputs/day03.txt`.
Run both parts on the GPU host with the existing environment.

```sh
uv run benchmarks.py --day 3
```

For a CPU-only check of the example and your input, run
`uv run day03.py --input inputs/day03.txt --sizes`. The default synthetic
sizes range from 32 to 1,024 cells per side in Part 1 and 32 to 256 in
Part 2. Each cell has an 8% chance of being marked, with seed 2026.
The 11 timed calls follow three warm-ups. Both sides start from the same
Boolean grid and return a Python integer. The separate resident GPU timing
skips packing and upload. Parsing, compilation, graph capture and buffer
setup are outside the timer.

## Day 4. Finding repeating patterns

[Problem](https://adventofcode.com/2026/day/4) · [Solver](day04.py) ·
[Interactive example and chart](https://raybell-nv.github.io/cuda-x-ds-aoc2026/#day-04) ·
[Timing samples](results/day04-l4.json) · [Day 4 feedback](feedback.md#day-4)

Each `?` can take any color. For a trial period `p`, positions with the same
remainder modulo `p` must agree wherever the color is known. A partial final
copy is allowed. In `r?b`, for example, the two letters rule out both one
and two, so the shortest period is three.

| Task | Answer | Fastest CPU tested | Custom CuPy with upload | Speedup |
| --- | ---: | ---: | ---: | ---: |
| Part 1, sum across 3,994 rows | 8,144 | Numba, 237.169 µs | 47.274 µs | 5.02× |
| Part 2, join all 20,000 symbols | 1,932 | Numba with prefix filter, 111.619 µs | 36.748 µs | 3.04× |

For Part 1, each GPU thread handles a row. For Part 2, each group of 32
threads compares the first 128 symbols with a shifted copy, stopping at the
first disagreement. Just 19 of the 19,999 shorter candidate periods passed.
A second kernel checks all copies of each surviving period and returns the
smallest valid one. The full length is always a valid fallback.

The benchmark also checks a **cuDF** group-by for rows up to 16 symbols
and **NumPy FFT** and **CuPy with cuFFT** on the joined sequence. The FFT
computes the sum of squared color differences at each distance, skipping
unknown pairs. A valid period has zero cost at all its positive multiples.

Save optional input in `inputs/day04.txt`. Use `uv run benchmarks.py --day 4`
on the GPU host or `uv run day04.py --input inputs/day04.txt --sizes` to
check just the examples and input on the CPU. With default sizes, seed 2026
generates sequences of 1,000 to 500,000 symbols by repeating a random
six-color pattern ten times, masking each symbol with probability 66%
and splitting into rows of two to eight symbols.

Timings start with parsed bytes and row offsets in ordinary host memory.
Each method returns a Python integer. Medians cover 11 solves after three
warm-ups. The direct CuPy kernels reuse pinned buffers and CUDA graphs.
The chart includes staging and transfers. The separate resident timing
skips the upload. Reading, parsing, compilation and graph setup are excluded.

## Day 5. Reachable numbers

[Problem](https://adventofcode.com/2026/day/5) · [Solver](day05.py) ·
[Interactive keypad and chart](https://raybell-nv.github.io/cuda-x-ds-aoc2026/#day-05) ·
[Timing samples](results/day05-l4.json) · [Day 5 feedback](feedback.md#day-5)

Start at zero. Sum the distinct numbers that the buttons can produce.
Part 1 allows up to three presses. Part 2 allows unlimited presses and
ignores any press that would exceed four digits.

| Task on the nine-button input | Reachable values | Sum | Numba | Custom CuPy with upload | Faster method |
| --- | ---: | ---: | ---: | ---: | --- |
| Part 1, at most three presses | 88 | 22,644 | 1.854 µs | 19.371 µs | CPU by 10.45× |
| Part 2, four-digit limit | 8,524 | 39,659,180 | 661.405 µs | 153.411 µs | GPU by 4.31× |

In Part 1, CuPy enumerates all triples of buttons, including a skip option
at each position. The custom kernel records distinct values in a hash
table. A second approach uses cuDF to deduplicate pairs of keypad and value.

In Part 2, each number from 0 through 9,999 is a vertex with one outgoing
edge per button. The cuGraph version uses `pylibcugraph.bfs` to search
from zero on each keypad. The custom CuPy kernel generates moves as needed.
One CUDA block per keypad keeps a queue and a visited bitmap in shared
memory. Numba uses a queue on the CPU and can split batches across threads.

Save optional input in `inputs/day05.txt`, for example
`[9] [*9] [/2] [1->9] [oct] [bksp]`. The parser accepts single-digit
replacements and up to four digits per append, multiplier or divisor.
Run `uv run benchmarks.py --day 5` on the GPU host. To check just the
examples and input on the CPU, use `uv run day05.py --input inputs/day05.txt --sizes`.

Synthetic batches vary the operands of nine buttons with seed 2026.
Each keypad has two appends, two multipliers, a divisor, two replacements,
octal conversion and backspace. We sum each keypad independently, then
add those sums. The 1,024-keypad batch reached **13.13×** in Part 1 and
**262.50×** in Part 2 against four-thread Numba. These ratios measure
batch throughput. Python sets were timed through four keypads and cuGraph
through 64, where the graphs contain 5.76 million edges.

The chart uses the best median on each processor over 11 timed solves
after three warm-ups. Each solve starts with the parsed button array and
ends with a Python integer. GPU times include staging, upload, graph
construction for cuGraph, synchronization and result transfer. Parsing,
compilation, reusable buffer allocation and CUDA graph capture are excluded.
The separate resident runs reuse the uploaded buttons for CuPy or the
built graph for cuGraph.

## Day 6. Reconstructing a grid

[Problem](https://adventofcode.com/2026/day/6) · [Solver](day06.py) ·
[Interactive grid and chart](https://raybell-nv.github.io/cuda-x-ds-aoc2026/#day-06) ·
[Timing samples](results/day06-l4.json) · [Day 6 feedback](feedback.md#day-6)

The 3,280 connections join 1,681 points into a 41 × 41 square. Part 1
asks for the center ID. Part 2 gives the positions of IDs 1, 2 and 3
as (47, 30), (29, 59) and (56, 35). Find the coordinates of ID 2026.

| Task | Answer | Numba grid walk | CuPy grid walk with upload | Faster method |
| --- | ---: | ---: | ---: | --- |
| Part 1, center ID | 256 | 15.882 µs | 48.772 µs | CPU by 3.07× |
| Part 2, coordinates | `36,57` | 22.270 µs | 68.396 µs | CPU by 3.07× |

**Graph search.** Only the four corners have two neighbors. The center
is farthest from its nearest corner, so a single multi-source breadth-first
search suffices. For Part 2, two separate searches from adjacent corners
give two distances per point, `x + y` and `40 − x + y`. Solve for the
relative positions and align them using the three known points.
The benchmark compares cuGraph, SciPy and Numba. A custom CuPy kernel
also runs three searches in parallel to guarantee an adjacent pair.

**Grid walks.** From any corner, cross 20 unit squares diagonally to
reach the center. For Part 2, number the perimeter and walk in a straight
line from each of the four relevant points to the boundary. The exit
point and walk length determine the starting position. A turn is easy
to detect because the ends of two steps share a second neighbor.
Both single-threaded Numba and custom CuPy kernels use these shortcuts.

The chart compares the fastest median on each processor over 11 solves
after three warm-ups. Each starts with unique pairs of dense vertex
indices in host memory and an ID lookup table. Times include building
the graph, transfers, synchronization and computing the final answer.
Parsing, compilation, reusable buffer allocation and CUDA graph capture
are excluded. Separate GPU timings reuse the graph and corner IDs.

The synthetic grids have shuffled IDs and edge order with seed 2026.
CuPy won both parts starting at **161 × 161** among the sizes tested.
At **641 × 641**, CuPy achieved **10.33×** the CPU speed in Part 1 and
**5.95×** in Part 2.

Run `uv run benchmarks.py --day 6` on the GPU host. To include your
own wiring list, save it in `inputs/day06.txt`. A line such as `1-4,6`
connects 1 to both 4 and 6 in either direction. To check just the example
and input on the CPU, run `uv run day06.py --input inputs/day06.txt --sizes`.

## Day 7. Calculating coordinates

[Problem](https://adventofcode.com/2026/day/7) · [Solver](day07.py) ·
[Interactive example and chart](https://raybell-nv.github.io/cuda-x-ds-aoc2026/#day-07) ·
[Timing samples](results/day07-l4.json) · [Day 7 feedback](feedback.md#day-7)

The 827 instructions specify fixed positions, offsets and midpoints for
929 named points. Preserve every equation, including multiple definitions
of the same point. Both requested locations are uniquely determined.

| Target | Equations | Points | Coordinates | Numba | CuPy with upload |
| --- | ---: | ---: | --- | ---: | ---: |
| Part 1 | 153 | 153 | `15512,14274` | 4.100 µs | 38.612 µs |
| Part 2 | 674 | 776 | `12187,14041` | 15.415 µs | 98.356 µs |

**Preparation.** Python follows the names shared by instructions to find
the target’s connected component. The GPU version uses cuDF to extract
the fields and encode names, then CuPy and cuGraph to find components.
Both return the same integer array to the CPU. On Part 2 this took
3.18 ms in Python and 50.88 ms on the GPU. Preparation is timed separately.

**Solving.** A midpoint M of A and B gives the equation `2M − A − B = 0`.
For Part 2, two points share the same midpoint definition. Subtract the
equations to equate the points even when the endpoints are unknown.
More generally, find weights that cancel every name except the target.
A name appearing in just one remaining equation determines its weight.
Apply it to both coordinate columns, remove that equation and repeat.

Numba and the custom CuPy kernel use this shortcut on systems that
can be reduced by removing single occurrences. The binary fractions
in these systems fit in double precision. A separate sparse elimination
using Python fractions checks that each target has exactly one answer.
Use `day07.exact(*day07.parse(text, target))` for systems where the
shortcut stalls.

**Batching.** Each synthetic system starts with a known target and
builds a tree of offsets and midpoints. Part 2 reverses some offsets
and introduces 102 pairs of unknown endpoints with shared midpoints.
The generator shuffles equations with seed 2026 and matches the counts
above. Each CUDA block handles one system. At 256 systems CuPy reached
**4.70×** and **5.33×** the speed of four-thread Numba.

The chart uses the best CPU and GPU medians over 11 solves after three
warm-ups. Both start with prepared equations in host memory and return
all coordinate pairs. GPU timings include staging, upload and
synchronization. Compilation, reusable buffer allocation, CUDA graph
capture and reference checks are excluded.

Run `uv run benchmarks.py --day 7` on the GPU host. For a CPU check
with a local input, use `uv run day07.py --input inputs/day07.txt --sizes`.
The public example includes only the first target. A separate four-line
example checks Part 2.

## Day 8. Reading a growing string

[Problem](https://adventofcode.com/2026/day/8) · [Solver](day08.py) ·
[Interactive example and chart](https://raybell-nv.github.io/cuda-x-ds-aoc2026/#day-08) ·
[Timing samples](results/day08-l4.json) · [Day 8 feedback](feedback.md#day-8)

At step `n`, append a reversed copy of the letters at positions `n`
through `2n − 1`, counting from 1. Read 16 letters at the specified
position. In Part 2, add 100 trillion to the starting position.

| Task | Start | Answer | Numba | CuPy with upload |
| --- | ---: | --- | ---: | ---: |
| Part 1 | 1,454 | `hfdwnrcnqcdwnqhf` | 2.750 µs | 18.217 µs |
| Part 2 | 100,000,000,001,454 | `rchfddcqnrchfnwd` | 2.916 µs | 20.995 µs |

**Trace the source.** After step `n`, the string contains the seed
and `n(n + 1) / 2` additional letters. Find the first step whose length
reaches the requested position. With a zero-based offset `j` in that
step, the source position is `2n − 1 − j` in one-based coordinates.
Repeat until the position lies in the seed. The first letter in Part 2
takes six jumps. The compiled methods check the integer block boundaries
after estimating the step with a square root.

**Compare implementations.** Single-threaded Numba copies adjacent
letters together and caches up to 16 KiB of the beginning of the string
for longer reads. Parallel Numba and the custom CuPy kernel trace each
letter independently. A second GPU path generates 32-bit indices in
CuPy and uses `cuDF.Series.take` to gather the seed bytes.

Synthetic reads start at 1,500 or 100,000,000,001,500 in a string with
an eight-letter seed generated using random seed 2026. The shortest tested
length where CuPy won both parts was 65,536. At 4,194,304 letters the
speedups reached **3.58×** and **3.16×**.

The chart compares the lowest median on each processor over 11 timed
solves after three warm-ups. Each solve returns a complete Python string.
GPU timings include staging, upload, synchronization, download and decoding.
Parsing, compilation, reusable buffers, CUDA graph capture and answer
checks are excluded. Python was timed through 8,192 letters. Longer reads
were checked against copies from an independently expanded prefix.

Run `uv run benchmarks.py --day 8` on the GPU host. Save the three input
lines in `inputs/day08.txt` to include your input. To check just the
example and input on the CPU, use `uv run day08.py --input inputs/day08.txt --sizes`.

## Day 9. Repairing a circuit board

[Problem](https://adventofcode.com/2026/day/9) · [Solver](day09.py) ·
[Interactive example and chart](https://raybell-nv.github.io/cuda-x-ds-aoc2026/#day-09) ·
[Timing samples](results/day09-l4.json) · [Day 9 feedback](feedback.md#day-9)

Each trace connects to exactly two neighbors. In Part 1, two required
connections or two remaining possibilities determine a tile. In Part 2,
reject any link that would close a loop before it covers the board.
Each trace has a base print time multiplied by `1 + row + 1000 × column`
using zero-based indices. Damaged tiles with no definite shape contribute
zero.

| Original board | Known traces | Print time (µs) | GPU speedup including upload |
| --- | ---: | ---: | ---: |
| Part 1 | 17,149 | 8,023,509,727 | 24.51× |
| Part 2 | 19,036 | 8,776,825,166 | 5.23× |

The following medians measure solver runtime on the 140 × 140 input.
Each method ran 11 times after three warm-ups.

| Method | Part 1 (µs) | Part 2 (µs) |
| --- | ---: | ---: |
| Numba, one thread with a queue | 3,590.023 | 4,093.436 |
| Numba, four threads for local clues | 3,097.928 | 7,218.314 |
| CuPy including upload | 126.418 | 783.406 |
| CuPy and cuGraph including upload | — | 371,565.535 |
| CuPy with board on GPU | 108.066 | 778.320 |

Numba processes each fixed tile once and keeps track of the two ends
of each open path. The four-thread version first resolves local clues
in parallel, then uses the queue for Part 2. CuPy runs local passes in
a cooperative kernel. In Part 2, it uses union-find on the grid or
builds a symmetric graph and calls cuGraph for connected components.
Both GPU methods required seven rounds on the input. The chart compares
the fastest CPU median with the fastest GPU median including upload
and return of the answer. Numba allocates working arrays per solve,
CuPy reuses buffers, and cuGraph constructs a graph in every round.
Compilation, parsing and independent verification are excluded.

The six synthetic boards range from 24 × 24 to 768 × 768. Starting with
six-by-six circuits with known borders, each block after the first
joins one neighboring block above or to its left using seed 2026.
The tests check the expected tile shapes and walk the completed loop.
These deductions solve the supplied boards. The solver flags boards
that still need a search after the deductions stop.

Run `uv run benchmarks.py --day 9` on the GPU host. For just the public
example and your board on the CPU, run
`uv run day09.py --input inputs/day09.txt --sizes`.

## Day 10. Routing robots to shelters

[Problem](https://adventofcode.com/2026/day/10) · [Solver](day10.py) ·
[Interactive example and chart](https://raybell-nv.github.io/cuda-x-ds-aoc2026/#day-10) ·
[Timing samples](results/day10-l4.json) · [Day 10 feedback](feedback.md#day-10-feedback)

All 26 robots on the five maps occupy separate rooms with one reachable
shelter each. The parser checks this property. Multiply the minimum
command counts across regions to get each answer.

| Task | Commands per region | Product |
| --- | --- | ---: |
| Part 1, one robot per command | 52, 104, 80, 124, 780 | 41,844,940,800 |
| Part 2, all robots per command | 30, 24, 29, 70, 573 | 837,496,800 |

On these maps, **Numba won Part 1 by 4.83×**. In Part 2, **CuPy won by
9.92×** against the fastest CPU method, which used the same search
algorithm on four threads.

| Method | Part 1 (µs) | Part 2 (µs) |
| --- | ---: | ---: |
| Numba, one thread with A* in Part 2 | 69.535 | 176,983.288 |
| Numba, four threads with A* | — | 106,354.065 |
| Numba, four threads with bounded breadth-first search | — | 38,582.211 |
| CuPy including upload | 336.047 | 3,888.335 |
| cuGraph and CuPy including upload | 133,837.285 | 131,550.233 |
| CuPy with maps on GPU | 292.687 | 3,845.408 |

**Part 1.** Search outward from the shelters and add the distances at the
robots’ starting cells in each region. CuPy assigns one CUDA block per
room. The cuGraph version builds a graph of all rooms and runs a single
multi-source breadth-first search from the shelters. Each robot has
only one possible destination, so there is no assignment to optimize.

**Part 2.** Every robot in a region receives the same direction. A blocked
robot stays put. A robot can leave a shelter, so the search tracks all
positions together until every robot is sheltered at once. The solver
packs each region’s positions into at most 63 bits.

The farthest robot’s distance to its shelter gives a lower bound on the
remaining broadcasts. Numba uses it to prioritize states in A* search.
CuPy and a second Numba implementation search one broadcast at a time,
skipping states that cannot finish within a command limit. They increase
the limit and retry if needed. Both GPU methods use the same CuPy kernel
for this search.

Each median covers 11 solves after three warm-ups. Timings start from a
table of moves, starting cells, shelters and region boundaries. The chart
compares the fastest CPU and GPU medians including upload, return of the
regional counts and multiplication in Python. The separate resident run
skips upload. Parsing, compilation, reusable GPU buffer allocation and
answer checks are outside the timer.

The synthetic batches contain 1 to 1,024 independent regions with three
robots each. A randomized depth-first search with seed 2026 carves three
17-cell mazes per region. This measures how well each method handles more
regions of the same size. The original maps vary from two to 12 robots
per region and include two rooms with 1,151 cells each. At 1,024 synthetic
regions, CuPy reached **1.86×** Numba’s speed in Part 1 and **27.44×**
in Part 2.

Save optional maps in `inputs/day10.txt` with a blank line between regions.
Run `uv run benchmarks.py --day 10` on the GPU host. The report also
records a separate cuGraph BFS measurement on prebuilt paths with
sources at the ends and in the middle. See the
[cuGraph results](https://raybell-nv.github.io/cuda-x-ds-aoc2026/#day-10-cugraph).
To check the example and your maps on the CPU, run
`uv run day10.py --input inputs/day10.txt --sizes`.

## Day 11. Finding matching locations

[Problem](https://adventofcode.com/2026/day/11) · [Solver](day11.py) ·
[Interactive example and chart](https://raybell-nv.github.io/cuda-x-ds-aoc2026/#day-11) ·
[Timing samples](results/day11-l4.json) · [Day 11 feedback](feedback.md#day-11-feedback)

**Part 1.** Start at 2026 and apply the 165 instructions in order.
Each instruction adds a constant to the accumulator or subtracts the
accumulator from a constant. Check each condition before updating the
value. The final value is **8,523,187**.

**Part 2.** Exactly **213,349,098,628,744** integer location IDs produce
2026, including negative IDs. To see how two locations can match,
`acc = acc + 1 if acc < 2026` takes 2025 to 2026 and leaves 2026 unchanged.

Each inverse step can increase the magnitude of the accumulator by at
most the magnitude of the instruction’s arithmetic constant. Adding all
those bounds to 2026 gives a radius `R` that covers every possible
starting ID. The solver begins with one copy of every integer from
`-R` to `R`, represented by a +1 at `-R` and a −1 at `R + 1`.
Each instruction moves these boundaries, and each condition adds two
entries to account for the split. The 85 conditions leave **172 entries**.
Summing the signed changes at positions up to and including 2026 gives
the count. A separate Python check works backward from the target, and
the [tests](tests/test_day11.py) enumerate matches for small programs.

On the original program, single-threaded Numba ran **22.57×** as fast
as the CuPy kernel in Part 1 and **2.66×** as fast in Part 2, including
GPU upload.

| Method | Part 1 (µs) | Part 2 (µs) |
| --- | ---: | ---: |
| Python | 37.328 | — |
| Numba, one thread | 1.815 | 38.043 |
| Numba, four threads | 72.960 | 188.282 |
| CuPy kernel including upload | 40.967 | 101.016 |
| CuPy columns including upload | 49,265.592 | — |
| cuDF columns including upload | 363,807.084 | — |
| CuPy kernel with program on GPU | 30.171 | 89.797 |

The chart measures batches of independent programs. Numba runs them on
one or four CPU threads. CuPy assigns one GPU thread per program for
Part 1 and a warp of 32 threads per program for Part 2. The column
implementations in CuPy and cuDF apply each Part 1 instruction across
the whole batch. Both timings include transposing the batch, and cuDF
creates four Series per instruction. Python’s Part 1 timing includes
converting the parsed instructions to a list. The Python implementation
of Part 2 serves only as a correctness check.

The parser checks that the calculations fit signed 64-bit integers.
The Part 2 GPU kernel also needs enough shared memory for one program’s
boundaries.

Each median covers 11 timed runs after three warm-ups. Timings start
from parsed instructions and include returning every result. The speedup
chart includes GPU upload. The resident timing skips it. Compilation,
reusable GPU buffer allocation and correctness checks are outside the
timer. Each synthetic program has 64 instructions with 32 conditions.
Using seed 2026, the generator picks one starting ID per program and
sets the last addition so that ID produces 2026.

In Part 1, Numba won at every tested batch size when GPU timings included
upload. At 32,768 programs, four-thread Numba took **7.887 ms**. CuPy took
**14.831 ms** including upload and **0.734 ms** with the programs already
on the GPU. In Part 2, the smallest tested batch where CuPy beat Numba
including upload was **64 programs**. CuPy reached **5.27×** at 512
programs and **4.40×** at 32,768.

Save the program in `inputs/day11.txt`, one instruction per line.
Run `uv run benchmarks.py --day 11` on the GPU host. For the public
example and your program on the CPU, run
`uv run day11.py --input inputs/day11.txt --sizes`.

## Day 12. Crossing a recursive maze

[Problem](https://adventofcode.com/2026/day/12) · [Solver](day12.py) ·
[Interactive example](https://raybell-nv.github.io/cuda-x-ds-aoc2026/#day-12) ·
[Timing samples](results/day12-l4.json) · [Day 12 feedback](feedback.md#day-12-feedback)

The shortest walk is **883,281,830,313,354 steps**. The last day has
one numerical answer. Room `T` starts as a 19 × 19 grid of room names.
Eight substitutions and a final replacement by floor plans give
19¹⁰ = **6,131,066,257,801** cells per side.

1. Run breadth-first search from each of the four doors in every floor
   plan. Record which doors connect and how far apart they are.
2. Follow those connections through each template, starting at **every**
   exterior opening. On this input, only the middle opening of a side can
   reach another exterior opening. Each connected pair has one route
   through the child rooms. The solver checks that these routes stay
   usable when a child expands.
3. Store each length as the distance plus one. If a path crosses three
   rooms, the walk includes two steps between rooms. Adding three stored
   lengths gives exactly one extra step. This rule holds at every level,
   so subtract one just once at the end.

The 36 room types yield **72 doorway pairs**. Each row of the route
table lists the child pairs to add. Eight rounds update all the lengths.
The ninth only needs the west-to-east route in `T`. The solver checks
the assumptions above and the limits of its byte indices and signed
64-bit distances. It rejects unsupported layouts, including a reachable
cycle or a through route using an off-center door.

[Tests](tests/test_day12.py) compare the small examples with an explicit
grid search. [Weighted graph searches](day12_graph.py) separately check
all nine levels using SciPy and cuGraph. The two implementations agree
on the 19,472,200-step public example and the original input.

### What the timings include

Starting from the parsed diagrams, Numba on one Xeon thread finished in
**1.821 ms**. Preparing the routes on that CPU and summing them with
CuPy on the L4 took **1.886 ms**, including upload and return. Each row
below is a separate median of 11 runs after three warm-ups. Compilation,
text parsing, correctness checks and reusable GPU buffer allocation are
outside the timer.

| Work timed | Method | Median (µs) |
| --- | --- | ---: |
| Complete solve | Numba | 1,820.781 |
| Complete solve | Numba preparation and CuPy kernel | 1,885.733 |
| Floor distances | Numba | 457.522 |
| Find and validate the routes | Numba | 1,317.055 |
| Sum the routes | NumPy | 215.391 |
| Sum the routes | Numba, one thread | 61.208 |
| Sum the routes | Numba, four threads | 163.673 |
| Sum the routes | CuPy indexing and sum, including upload | 1,678.135 |
| Sum the routes | CuPy kernel, including upload | 69.845 |
| Sum the routes | CuPy kernel, data on GPU | 47.024 |

The chart isolates the **route sums**. Each synthetic table contains
72 rows with 19 to 39 randomly selected child indices, padded to 39
with a zero-cost index. These are independent arithmetic workloads.
We did not generate or time full mazes for these batches. CuPy uses one
thread block per table. Including upload, it first beat Numba at
**8 tables** and reached **21.43×** at 4,096 and **20.99×** at 32,768.
At the largest size the kernel took **29.355 ms** including upload
and **6.139 ms** with both arrays on the GPU. Both return all answers.

The weighted searches start with the floor distances. At each level
they rebuild the graph and search from three sides to cover all six
doorway pairs. The nine levels took **56.231 ms** with SciPy and
**719.133 ms** with cuGraph. The searches return every pair at every
level. See the [cuGraph profile](feedback.md#day-12-feedback) for
separate measurements of construction and traversal.

Save both diagrams for every room in `inputs/day12.txt`, preserving the
blank lines. Run `uv run day12.py --input inputs/day12.txt --sizes` on
the CPU, or `uv run benchmarks.py --day 12` on the CUDA 13 host.

## Share HTML with GitHub Pages

The [benchmark report](https://raybell-nv.github.io/cuda-x-ds-aoc2026/) is a single
page. Use the navigation links to share a section such as
[Day 1](https://raybell-nv.github.io/cuda-x-ds-aoc2026/#day-01),
[Day 2](https://raybell-nv.github.io/cuda-x-ds-aoc2026/#day-02),
[Day 3](https://raybell-nv.github.io/cuda-x-ds-aoc2026/#day-03),
[Day 4](https://raybell-nv.github.io/cuda-x-ds-aoc2026/#day-04),
[Day 5](https://raybell-nv.github.io/cuda-x-ds-aoc2026/#day-05),
[Day 6](https://raybell-nv.github.io/cuda-x-ds-aoc2026/#day-06),
[Day 7](https://raybell-nv.github.io/cuda-x-ds-aoc2026/#day-07),
[Day 8](https://raybell-nv.github.io/cuda-x-ds-aoc2026/#day-08),
[Day 9](https://raybell-nv.github.io/cuda-x-ds-aoc2026/#day-09),
[Day 10](https://raybell-nv.github.io/cuda-x-ds-aoc2026/#day-10),
[Day 11](https://raybell-nv.github.io/cuda-x-ds-aoc2026/#day-11),
[Day 12](https://raybell-nv.github.io/cuda-x-ds-aoc2026/#day-12) or the
[library guide](https://raybell-nv.github.io/cuda-x-ds-aoc2026/#summary).

1. Edit [docs/index.html](docs/index.html) for the report sections and navigation.
   Leave the generated blocks to the renderer.
2. For a new Day 1 chart, run `uv run day01_chart.py` first. After changing the
   chart, the [saved benchmark timings](results/), [summary.md](summary.md)
   or [feedback.md](feedback.md), run `uv run render_feedback.py` to refresh
   the charts, library guide and feedback.
3. Commit the updated sources and generated files, then push to `main`.

The old `day-01.html`, `day-01-engines.html` and `day-02.html` URLs redirect to the
matching sections. Keep these files so existing links continue to work.

GitHub Pages publishes `docs/` on `main`, with Jekyll processing disabled by
`docs/.nojekyll`. Check deployments in the repository's **Actions** tab and
configuration under **Settings → Pages**.

Both this repository and its Pages site are public. GitHub Pages serves
`docs/`, and readers can access other tracked files through the repository.
