# Notes for library maintainers

These notes describe where the code spent time, what we tried and which tests
could help explain the results. Each section links to code or measurements.

**cuDF distinct keys and index costs**

- **Day 5 · Measure the cost of preserving the index.** The next button
  press reads the keypad and display columns only. Setting
  `drop_duplicates(ignore_index=True)` in [the solver](day05.py) reduced
  the [65,536-keypad median](results/cudf/day05.json) from 39.82 to 35.56 ms.
  At 262,144 keypads it reduced 161.65 to 153.09 ms. Packing both columns
  into a single key took 209.19 ms there. Benchmark both index modes across
  duplicate fractions and profile the index gather separately from hashing.
  A documented fast path for discarding the index would help callers.
- **Day 4 · Compare distinct integer keys with CuPy.** Two different known
  colors at distance d rule out every period dividing d. The [new solver](day04.py)
  deduplicates (barcode, distance) keys before adding one bit per distance.
  At [five million symbols](results/cudf/day04.json), the former group-by
  took 21.86 ms, the new algorithm with `cudf.Series.unique()` took 7.34 ms
  and the same algorithm with `cupy.unique()` took 6.08 ms. These are full
  solves. To identify the source of the gap, time Series construction, distinct
  and conversion back to a CuPy array separately on the same int32 keys.
- **Day 1 · Vary cardinality in top-k benchmarks.** Unsorted cuDF counts
  followed by CuPy partition took [35.59 versus 37.08 ms](results/cudf/day01.json)
  at ten million IDs with one million keys. It was slower on the puzzle input
  and both 100-key datasets. We kept the original default.

[Reproduce the comparison](cudf_sweep.py) with `uv run cudf_sweep.py 4`
or select day 1 or 5. Each L4 run alternated method order and checked every
answer against the CPU. Medians cover 11 warm solves after three warmups,
from parsed host input through returned answer. The reports label the baseline
solver `old`, the experimental variant `candidate`, and the adopted Day 5
variant `ignore_index`. Day 4 also records `cupy_unique`.

**CuPy graph capture and small inputs**

On nine L4s we tested prepared inputs and measured where GPU solves first
stayed faster than the CPU. The new findings concern CuPy 14.3.0 and custom
CUDA kernels. The library tuning notes below also cover cuVS and cuOpt.

- **CuPy maintainers could add a capture test for concatenating small arrays.**
  On Day 5, `cp.concatenate` on one device array per button entered
  `_concatenate_single_kernel` and attempted to copy pointer metadata from
  the host during capture. CuPy rejected the transfer. Writing each result
  into a slice of a fixed device array let us capture and replay the graph.
  Try varying the number of arrays and checking that replay reads changed
  values. Document which paths need a host transfer. The
  [working example](prepared_gpu.py) still took [1,548 µs](results/prepared/day05.json)
  for the full array solve versus 15.4 µs for the custom keypad kernel.
- **CuPy maintainers could isolate a crash at the end of capture.**
  The Day 1 histogram experiment exited with signal 11 at `end_capture()`.
  We did not isolate the responsible operation. A useful next test would
  capture indexed addition, repeated argmax and sorting separately in fresh
  processes. The [successful Day 1 run](results/prepared/day01.json) used
  a custom histogram kernel. It does not establish a cause for the crash.
- **Include host answer latency in CUDA graph examples.** Compare a captured
  device-to-host copy with a kernel writing a mapped output buffer. On Day 12,
  the same route kernel took [38.77 µs with a copy and 31.43 µs with mapped output](results/prepared/day12.json).
  Both start from prepared routes. Sweep output size and include synchronization.
  The [replay tests](tests/test_prepared_gpu.py) also change inputs between calls.
- **Measure when pinned input buffers pay off.** The [upload benchmark](nearby.py)
  times the CPU copy into pinned memory, graph launch, computation and answer return.
  For [Day 10](results/nearby/day10.json), the first sustained win moved from
  256 to 64 regions. The kernel also changed to a shared-memory search.
  To separate those effects, compare both transfer paths with the same kernel.
  [All crossover measurements](nearby.md) include cases where upload erased the gain.

**Library tuning experiments and suggested tests**

The [L4 tuning pass](vroom.md) improved library implementations on nine of
twelve days. The fastest complete GPU solution for each puzzle part stayed
the same. All [163 tests passed](results/vroom/all-gpu-validation.log).

- **CuPy — show which reduction backend fusion selects.** Fusing Day 11’s
  conditional updates [cut Part 1 from 20.75 to 5.00 ms](results/vroom/instance-2/day11-both-parts.json).
  On 100 million bytes, fusing Day 2’s comparison and reduction
  [increased time from 28.64 to 116.01 ms](results/vroom/instance-1/sweep-01-02-03-12.json).
  Compare fused reduction, fused elementwise output plus a separate reduction,
  and standard CuPy across sizes and strides. Record launches and temporary
  bytes. Our [small-array cutoff](results/vroom/instance-1/sweep-02-03-accepted.json)
  is specific to this workload and L4.
- **cuDF — measure how many rows reach the join.** Filtering unknown colors
  before joining five million symbols [cut read-to-answer time from 88.54 to
  55.99 ms](results/vroom/instance-1/cudf-known-colors-final.json). At 20,000
  symbols the extra work erased the gain. Vary the unknown fraction at fixed
  size and track join output rows, peak memory and grouping time. Include
  [all-unknown barcodes](tests/test_barcode_query.py), which still contribute one.
- **cuVS — document stream capture support.** A warmed `cuvsSelectK` call
  during CuPy capture on a nonblocking stream with an RMM pool surfaced
  `cudaErrorStreamCaptureInvalidated`. Test pooled and asynchronous allocators
  and report the first failing operation. The cause remains open. Benchmark
  [selection and counting separately](results/vroom/instance-2/selection-probe.json).
  Selecting three IDs from a million counts took 219 µs. Counting ten million
  IDs with cuDF and selecting with cuVS took 17.48 ms.
- **cuGraph — isolate graph construction and traversal.** Explicit CSR
  construction [didn’t help Day 6](results/vroom/sweep-2/day06-csr.json).
  Measure graph creation, frontier expansion and output ordering separately.
  Test stopping when all four requested distances are known.
- **cuOpt — benchmark both robot formulations.** Track model creation,
  presolve, search and timeouts separately. The [paired model](day10_cuopt.py)
  resolved both cases during CPU presolve. See the [repeated trials](results/vroom/instance-3/cuopt-repeated.json).

<a name="data-processing-feedback"></a>

## Parquet queries, memory use and CPU comparisons

**Keep the CPU library and the query visible beside each speedup.** With
default memory settings on two
million synthetic Day 4 symbols, cuDF gained the most over its counterpart
(54.38× versus pandas). DuckDB with Sirius returned the answer first
(50.31 ms versus 87.76 ms for cuDF). On the original 20,000 symbols, Polars
CPU finished first at 15.06 ms. These are warm Parquet queries on one L4
and a four-vCPU Xeon host. The [comparison](https://raybell-nv.github.io/cuda-x-ds-aoc2026/#data-processing)
shows both times for each pair, including the original inputs.

**When does GPU execution pay off for Day 1?** Each cell shows CPU → GPU
in milliseconds for counting IDs and returning the top three. The original
file has 500 distinct IDs. The synthetic files have 100, so compare the
synthetic columns to isolate growth in row count.

| Execution path | 1,993 original | 100K | 1M | 10M |
| --- | ---: | ---: | ---: | ---: |
| Spark SQL → RAPIDS | 361.41 → 550.40 | 277.69 → 354.64 | 245.20 → 291.44 | 367.15 → 367.14 |
| Dask → Dask-cuDF | 9.50 → 26.65 | 11.35 → 27.74 | 22.71 → 29.88 | 151.21 → 47.83 |
| Ray actor, pandas → cuDF | 3.00 → 9.76 | 4.18 → 10.88 | 16.40 → 14.38 | 128.35 → 28.21 |
| DuckDB → Sirius | 1.62 → 13.39 | 2.38 → 13.56 | — | 45.18 → 19.52 |
| Polars → Polars GPU | 1.30 → 22.55 | 2.72 → 22.49 | — | 66.66 → 38.52 |

The [single-host runs](results/distributed-l4.json) use five warm trials on
one L4 with four vCPUs. Ray times a call to one persistent pandas or cuDF
actor. Dask uses a local scheduler. Spark runs locally with four threads.
The [Polars and DuckDB runs](results/data-processing-l4.json) used 11 trials
on a separate L4 host and skipped 1M. File hashes match at shared sizes.
All times include Parquet reads and returning the answer. See the
[commands](README.md#day-1-with-spark-dask-and-ray).

**Spark RAPIDS · Show where the time goes in short queries.** All four
plans show GPU scans, hash aggregation and top-N. At 10M the CPU and GPU
medians were within 0.01 ms. Include planning, file discovery, task launch
and GPU kernel times alongside the end-to-end result so users can see
which costs dominate. Dask first favored the GPU at 10M and the Ray actor
at 1M among the sizes tested.

**Day 4 · Presto Native with Velox and cuDF.** At two million
symbols, single-node execution took **255 ms on GPU versus 3,273 ms on CPU**
(12.83×). The GPU plan converted just one output row back to Velox.
The distributed plan converted all 11,600,964 join rows back to Velox
before the next stage. Track rows crossing that boundary alongside kernel
time when investigating the 5.33× gap between GPU plans. On the original
input the single-node sample ranges overlap, so the small median difference
does not establish a reliable win.

| Day 4 symbols | Single-node plan | Distributed plan |
| --- | ---: | ---: |
| 20,000 original | 226.97 → 216.89 | 206.17 → 280.95 |
| 100,000 | 316.61 → 186.65 | 327.03 → 311.31 |
| 500,000 | 938.36 → 203.46 | 1,199.67 → 476.72 |
| 2,000,000 | 3,273.27 → 255.07 | 5,516.99 → 1,358.43 |

Each cell shows CPU → GPU in milliseconds on one four-vCPU L4 host.
The [operator summaries](results/presto-day04.json) confirm cuDF ran
both sides of the hash join, all three groupings and the final sum.
The [benchmark](README.md#day-4-with-presto-native-and-velox) includes
planning, Parquet reads and the local HTTP round trip. DuckDB with
Sirius took 50.31 ms on the same two-million-symbol files in a separate
embedded query benchmark.

**Presto and Velox maintainers · Test the default aggregation plan.**
With the pinned Java coordinator and GPU nightly worker, the Day 4 plan
referenced a missing generated hash field. Disabling
`optimize_hash_generation` exposed a second failure. Even
`SELECT min(barcode) FROM hive.default.symbols20000` raised
`scalar type has no children`. Setting `partial_aggregation_strategy=NEVER`
let us run the full query on both backends. Include this integer minimum
and the [join query](barcode_query.py) in coordinator and worker
compatibility tests. Check the partial and final aggregation types
before dispatching a plan.

**Other GPU SQL paths.** The
[Gluten GPU image](https://github.com/apache/gluten/blob/main/docs/backends/velox/get-started/VeloxGPU.md)
provides build dependencies. We found no runnable Gluten JAR in it.
The Velox timings above come from Presto Native. For Day 1,
[Starburst Enterprise Torin](https://docs.starburst.io/latest/admin/gpu-acceleration.html)
supports grouping, counting and top-N. We have no Starburst measurements.

**cuDF and RMM · Record the allocator in benchmark output.** In a
[second run](results/allocator-l4.json) on byte-identical Parquet files,
the 10.24 million Day 5 candidate rows exposed a difference in defaults.
Native cuDF used `CudaMemoryResource` and took 33.83 ms. Accelerated
pandas used `PrefetchResourceAdaptor` and took 28.30 ms. Matching the
memory resource changed the comparison.

| Day 5 memory resource | cuDF | cudf.pandas |
| --- | ---: | ---: |
| Direct CUDA allocations | 33.83 ms | 34.43 ms |
| Device memory pool | 22.16 ms | 21.52 ms |

Include both matched configurations in performance tests and report
pool initialization separately. The same pool reduced native cuDF time
on two million Day 4 symbols from 93.36 to 47.23 ms, but the original
20,000 symbols took 20.07 and 20.33 ms. The pool reserved 80% of free
GPU memory before timing. This experiment measures steady-state latency
on an otherwise idle L4. A shared GPU or a single cold query may behave
differently. The [commands](README.md#data-processing-with-cuda-x)
reproduce the default and matched configurations.

**cuDF · Test the number of groups independently of the row count.**
At ten million rows, increasing distinct IDs from 100 to one million
raised native cuDF time from 28.36 to 48.20 ms and pandas time from
122.62 to 823.30 ms. The three most frequent IDs kept their positions
and frequencies. The rest were spread evenly across the remaining IDs.
The proposed `value_counts(sort=False).nlargest(3)` took 48.13 ms
versus 48.20 ms for `value_counts()` and slicing at one million keys.
The samples overlap. A [follow-up with cuVS](https://raybell-nv.github.io/cuda-x-ds-aoc2026/#cuvs) isolates selection on
resident counts and then measures the impact of including counting.

**cudf.pandas · Profile the join and reductions with fallback disabled.**
At 100,000 symbols the same [DataFrame operations](barcode_query.py)
took 168.55 ms in pandas, 55.75 ms in accelerated pandas and 26.18 ms
in native cuDF. Reproduce with `CUDF_PANDAS_FAIL_ON_FALLBACK=1`. Start
with already loaded frames, profile the join and each of the three
grouping steps separately, then add the two reads back. Preserve rows
where every color is unknown. Their shortest valid period is one.

**Polars GPU · Separate query setup from execution.** The Day 4 join
produced 310 rows on the example and 2,900,288 on the 500,000-symbol
case. Polars GPU took 80.67 and 81.26 ms respectively. The CPU took
2.68 and 528.98 ms. Compare building a new LazyFrame each call with
collecting a reused plan. Expose translation, scan, join and aggregation
times separately in profiles. A nearly flat total warrants investigation
but cannot identify which stage dominates. Keep strict execution enabled.

**Sirius · Publish a regression query with a join and multiple reductions.**
The [SQL](barcode_query.py) joins on width and position, groups by three
keys, rejects periods with conflicting colors and reduces to one scalar.
At two million symbols the join produced 11,600,964 rows. DuckDB CPU
took 1,511.77 ms and Sirius took 50.31 ms. Track peak temporary bytes and
the number of rows after each group-by. Assert an answer of 813,061 and
one GPU completion in the probe. A structured execution record would
let callers check this without matching a log message.

Run `uv run data_processing.py` on a compatible CUDA 13 host. The
[reproduction notes](README.md#data-processing-with-cuda-x) describe
what each input contains and the [raw samples](results/data-processing-l4.json)
include file hashes and execution checks. The Day 5 query starts after
generating keypad values. Only compare it to other methods starting
from the same table.

<a name="day-1"></a>

## Day 1 · Frequency counts and selecting three IDs

**Prioritize small frequency queries in cuDF.** Finding the three most common
IDs in 1,993 rows took **5.56 ms** with the data already on an NVIDIA L4,
compared with **0.243 ms** in pandas. At 10 million synthetic rows, cuDF beat
pandas even including the upload. The first question for maintainers is how
much work cuDF can skip when the caller needs only three results.

The [Day 1 input](inputs/day01.txt) has 500 distinct IDs ranging from
103 to 998. The [synthetic benchmark](day01.py)
scales to 10 million rows but uses only IDs 1–100. That difference matters for
both histogram size and transfer cost.

### Counting IDs and choosing the top three in cuDF

The [Part 1 code](day01.py) calls `series.value_counts().index[:3].to_numpy()`.
The application needs three IDs, while the expression asks cuDF to produce
all counts in frequency order.

| Part 1 input | pandas | cuDF from host | cuDF already on GPU |
| --- | ---: | ---: | ---: |
| 21 example IDs | 0.186 ms | 5.50 ms | 6.09 ms |
| 1,993 puzzle IDs | 0.243 ms | 5.80 ms | 5.56 ms |
| 1 million synthetic IDs | 5.20 ms | 9.72 ms | 7.76 ms |
| 10 million synthetic IDs | 51.03 ms | 30.62 ms | 11.62 ms |

The [selection experiment](https://raybell-nv.github.io/cuda-x-ds-aoc2026/#cuvs)
found that replacing `nlargest(3)` with cuVS saved 0.36 ms at the median
when cuDF also counted ten million rows. Profile Python dispatch, grouping
and result transfer separately before changing the ranking algorithm.
The [synthetic timings](results/day01-l4.json)
and [puzzle timings](results/day01-puzzle.json) cover the whole operation.

For bounded integer keys, test a histogram followed by selection of just the
requested IDs. Preserve the API's handling of nulls and
ties. For the puzzle, skip absent IDs and check the fourth count to detect a
tie at the cutoff. Track latency on the two small inputs and guard against
regressions on large or sparse inputs.

### Combining small CuPy operations

For Part 2, we needed the three least frequent IDs **among IDs present**.
The [measurements](results/day01-puzzle.json) start with identical
host `uint16` values and end with a Python answer.

| Part 2 implementation | Median time |
| --- | ---: |
| cuDF `value_counts` and slice | 5,763.99 µs |
| CuPy `bincount`, `where`, and `argpartition` | 1,217.09 µs |
| NumPy with the same histogram operations | 17.56 µs |
| [Custom CuPy kernel](day01_part2.py) with CUDA graph replay | 11.84 µs |

The custom kernel delivered a **1.48× speedup over NumPy** using a single
CUDA block, 1,024 bins, mapped pinned memory, and a reusable graph for a
fixed input length. It also computes the product on the GPU. We changed
these together, so the contribution of each optimization remains unknown.

**Give Python users a reusable alternative to writing a CUDA kernel.** Test a
graph-compatible histogram and selection operation that accepts a known bin
count and reusable output buffers. In the CuPy example, add buffer reuse,
fusion, and graph replay one at a time. Report setup time and how many calls
it takes to beat NumPy including setup.

### How much time does the upload add?

At 10 million synthetic rows, the [Part 1 histogram](results/day01-l4.json)
took NumPy **20.43 ms**. CuPy took **25.47 ms** with a 64-bit upload,
**11.77 ms** with conversion to 8 bits and upload, and **2.16 ms** with
64-bit IDs already on the GPU. The smaller upload moved 10 MB instead of 80 MB.
The range check was outside the timer. The real puzzle IDs would overflow
`uint8`.

**Show upload bytes, input type, and where the data starts** alongside each
speedup in performance guides. Include a range check and time it when the
schema does not guarantee that the values fit. Demonstrate buffer
reuse before recommending pinned memory. In the [upload test](day01_io.py),
reusing the GPU destination reduced the 1,993-ID copy from 114.00 to 24.45 µs.
Pinning the source as well brought it to 23.59 µs.

### Reading from memory or Parquet with Polars

The [Polars query](day01_engines.py) grouped the same 10 million IDs, sorted
by count, and returned three rows. Both engines used Polars 2.1.0. The GPU
engine used cudf-polars 26.12.0.

| Source | Polars CPU | Polars GPU via cuDF | CPU time ÷ GPU time |
| --- | ---: | ---: | ---: |
| NumPy array in host memory | 46.07 ms | 61.71 ms | 0.75× |
| Existing Parquet file | 65.35 ms | 36.01 ms | 1.81× |

**Include the cost of moving data in cudf-polars query profiles.** Show
the input source, bytes copied, and time spent planning, reading,
transferring, and executing. Compare rebuilding the LazyFrame on each call,
as the [benchmark](results/day01-polars.json) does, with reusing one. Keep
`GPUEngine(raise_on_fail=True)` enabled so a fallback cannot hide a regression.

Writing Parquet was outside the timer. For the tiny puzzle file,
[loading into a synchronized GPU array](results/day01-puzzle.json) took
2.43 ms via cuDF Parquet, 1.30 ms via cuDF CSV, and 0.302 ms via NumPy text
parsing plus CuPy upload. A guide should distinguish reading existing Parquet
from converting an array for one query.

### Which queries ran on the GPU with Sirius?

On 10 million Parquet rows, [DuckDB with Sirius](results/day01-duckdb.json)
took **19.99 ms** versus **45.77 ms** on DuckDB CPU. To verify execution we
disabled fallback and matched a completion message in DuckDB logs during a
separate probe. An earlier [native table probe](README.md#polars-and-duckdb-with-sirius)
aborted the process with Sirius backend `1290c3ea84`.

**Report the execution engine and fallback reason per query** in structured
fields that callers can check without parsing logs. Test the same query on
Parquet and a native table in separate processes. With fallback disabled,
an unsupported plan should return a clear error and leave the connection usable.

### Selecting from existing scores with cuVS

**Day 1 · Include counting and transfers.** The [full solver comparison](cuvs_sweep.py)
uses CuPy to increment a reusable int32 histogram and cuVS to select three minima.
Part 1 negates counts. Part 2 assigns infinity to absent IDs. Both check the
three winning IDs and their product against the expected results on every solve.
Input ranges are known before timing. Counts up to 2²⁴ fit exactly in float32.

With 32-bit host input, [Part 1](results/cuvs-1.json) at one million IDs took
1.048 ms and [Part 2](results/cuvs-2.json) at 999,976 IDs took 0.902 ms.
The fastest matched CuPy alternatives took 1.101 and 1.079 ms.
At roughly ten million IDs, the 32-bit CuPy alternatives edged ahead.
With 64-bit IDs already on the device, Part 2 at 999,976 IDs took 0.299 ms
with cuVS versus 0.647 ms with CuPy partition. Measure transfer and selection
separately before attributing gains from narrower inputs to cuVS.

Run `uv run cuvs_sweep.py 1` or substitute 2 or 4. The reports contain 11 timed
solves per method after three warmups, rotating method order. The 32 suffix
means both processors start from preconverted int32 arrays. Unsuffixed methods
start from int64 host arrays. Resident timings skip upload. Synthetic Part 1
uses three frequent IDs. Part 2 repeats three IDs once, twice and three times
and every other ID ten times. Each size uses one distribution and seed.

**Day 4 · Support many short rows in the C API.** On cuVS 26.12,
`cuvsSelectK` rejected a matrix of period scores with
`only supports a single row (batch_size == 1)`.
Calling once per barcode and combining results took [86.28 ms for the full solve](results/cuvs-4.json)
versus 2.17 ms using CuPy argmax. A useful regression case would select one
minimum per row for 3,994 short barcodes in one call. Document the batch
constraint alongside the C signature and show a supported batched alternative.

The [Day 1 experiment](https://raybell-nv.github.io/cuda-x-ds-aoc2026/#day-01-selection)
uses cuVS to select three IDs from a frequency table. On one million
resident counts, cuVS took **226 µs**, compared with **836 µs** for CuPy
selecting the three smallest negated counts and **1,436 µs** for cuDF
`nlargest(3)`. All methods returned the three IDs to Python. On the original
500 counts, a compiled CPU scan took just 6.51 µs.

**Give Python callers the same choices as the
[C++ selection API](https://docs.nvidia.com/cuvs/api-reference/cpp-api-selection-select-k).**
With cuVS 26.12 we used `ctypes` and kept three DLPack capsules alive
to call `cuvsSelectK`. The C function takes float32 scores and returns
positions of minima. Finding the most common IDs required negating the
counts and gathering IDs by position. Both operations are in the timings.
Add a Python binding that accepts CuPy arrays, supports both directions,
and can return caller-supplied IDs directly. Show how to reuse output
buffers and run on the caller's stream.
Test ties at the cutoff and adjacent integer counts above 2²⁴, where a
float32 conversion can change the ranking. All counts here fit exactly.

**For cuDF integration, measure the whole query too.** Starting with ten
million IDs on the L4, `value_counts(sort=False)` followed by `nlargest(3)`
took 18.50 ms. Passing those counts to cuVS instead took 18.14 ms,
including conversion. The middle 50% of the 51 samples spanned
18.31–18.92 ms and 17.77–18.51 ms respectively. The cuVS path also knew
the number of groups ahead of time for buffer allocation. Test changing
group counts and include allocation before drawing conclusions for
one-off DataFrame queries.

Run `uv run day01_selection.py` in a separate script environment on a CUDA 13
host. The [benchmark](day01_selection.py) and [samples](results/day01-selection-l4.json)
include both CuPy approaches and the original rarest-ID query.

### Reproduce the measurements

On a [Linux machine with a compatible NVIDIA GPU](README.md#reproduce-the-benchmark),
run all twelve days from the repository root.

```sh
uv run benchmarks.py
```

The [runner](benchmarks.py) pins one Python 3.12 environment for all CPU
and GPU measurements. It checks the Day 1 answers and verifies that Polars
and DuckDB read identical Parquet files. It saves fifteen reports in
`inputs/recheck/` for comparison with the published samples.

The Intel Xeon and NVIDIA L4 tests used NumPy 2.4.6, pandas 3.0.6,
CuPy 14.3.0, cuDF 26.12.0, Polars 2.1.0, cudf-polars 26.12.0,
DuckDB 2.0.1 and PyArrow 26.0.1.

Part 1 and the query engines used 11 warm trials per method. Part 2 and
loading used 101. The solver timings exclude file reads, imports, and graph
setup. The Parquet queries include reads with potentially warm caches.
Recheck on other hardware, ID ranges and frequency distributions before
choosing any automatic CPU/GPU threshold.

<a name="day-2"></a>

## Day 2 · Copying data and stopping a search early

**Make the cost of preparing GPU input visible.** On [Day 2](https://adventofcode.com/2026/day/2),
we calculated how far an object traveled by comparing consecutive waypoint labels.
At 10 million synthetic instructions, the custom CuPy kernel went from
**0.59× to 1.88×** the speed of NumPy when the input was already in pinned
host memory. The CPU won both parts on the 994-instruction input.

### Does pinned memory make transfers faster?

The [Part 1 benchmark](day02.py) used one byte per instruction. Each row
compares NumPy and the fused CuPy kernel at 10 million instructions.

| Starting point | NumPy (µs) | CuPy (µs) | CPU time ÷ GPU time |
| --- | ---: | ---: | ---: |
| Ordinary host array | 1,565.97 | 2,632.13 | 0.59× |
| Same pinned host array for both | 1,605.74 | 855.15 | 1.88× |
| NumPy on host, CuPy already on GPU | 1,565.97 | 33.77 | 46.38× |

Both host cases include the upload. In the first, each solve also copies
the input into a reusable pinned buffer. Only the last row skips the upload.
One million instructions was the first tested size where CuPy beat NumPy
from pinned memory. From ordinary memory, NumPy won at every tested size.

**Add a CuPy example that reads directly into a reusable pinned array.**
Compare it with copying an existing NumPy array into that buffer. Report
the time to fill the buffer, upload, run the kernel, and return the result.
Include allocation in a separate first-call measurement so readers can
decide whether reuse makes sense.

### Debugging CUDA graph capture in CuPy

On the 994 instructions, the ordinary CuPy comparison and count took
**281.96 µs**. A fused kernel with reusable buffers and graph replay took
**20.20 µs** including upload. NumPy took **2.69 µs**. The GPU comparison
changes several things at once, so it cannot tell us the benefit of replay
alone.

While building [`FusedDistance`](day02.py), CuPy 14.3.0 rejected
`ndarray.get(out=..., stream=..., blocking=False)` during stream capture,
even with a pinned destination. We used `cupy.cuda.runtime.memcpyAsync`
with fixed addresses to capture the copy back to the CPU.

**Document a supported way to capture an asynchronous result copy.** When
capture fails, point users to that example in the error message. Explain
which buffers must stay alive and when the host can read the result. The
[replay test](tests/test_day02.py) changes inputs without rebuilding the
graph and checks for stale results around warp and block boundaries.

### Timing each step of a cuDF comparison

Part 1 uses `shift(1, fill_value=0)`, compares neighbors, and reads both the
sum and the final waypoint rank into Python. On the original input, pandas took
**155.68 µs** and cuDF took **2,477.43 µs** including upload. Starting with
a cuDF Series already on the GPU still took **2,326.14 µs**. At 10 million
synthetic instructions, cuDF beat pandas by **1.70×** including upload.

**Measure the shift, comparison, reduction, and scalar reads separately.**
Try returning both values in one transfer. Then test a fused comparison
and reduction that avoids materializing the shifted column and Boolean mask.
Track allocations and synchronizations as well as elapsed time. The current
measurements cover the whole solve and cannot isolate any one cost.

### When can a CPU search stop early?

In Part 2, the number of targets and the final waypoint label determine
the distance. If the label `o` appears anywhere, it comes last. On the
original input, Python found it at the fourth instruction and returned the
answer in **0.499 µs**. The custom CuPy reduction took **17.067 µs** even
with the data on the GPU.

At 10 million synthetic instructions, cuDF ran **7.04×** as fast as pandas,
yet the direct byte search still won. The generator restarts with seed
2026 at each size, so the synthetic programs share a prefix. Every synthetic
input had its first `o` at position eight. This favors the early exit.

**Vary match position as well as input length.** Test inputs where `o` comes
first, comes last, or is absent. Include inputs containing only `r`.
Compare single programs with batches of independent programs and report
the cost of validating the input separately. The current byte search assumes
valid input.

### Reproduce Day 2

The same [benchmark command](README.md#reproduce-the-benchmark) runs both
parts on the examples and synthetic inputs. To include a local input, save
the waypoint sequence on one line in `inputs/day02.txt` before running
`uv run benchmarks.py`.

The [saved L4 timings](results/day02-l4.json) are medians of 21 solves after
three warm-ups on an Intel Xeon and NVIDIA L4. Each solve ends with a Python
integer and includes GPU synchronization where applicable. File reads,
validation, label encoding, reusable buffer allocation, and CUDA graph setup
were outside the timer.

<a name="day-3"></a>

## Day 3 · Packing grid cells into bits

**Show how to process a Boolean grid without launching a separate series of
operations for every offset.** For grid-aligned squares, a direct translation
of the NumPy slices into CuPy took **15.14 ms** on the 141 × 141 input. NumPy
took **1.58 ms**. Packing on the GPU and checking 32 possible placements per
thread in a [custom CuPy kernel](day03.py) cut the GPU time to **27.59 µs**.
The fastest CPU method tested, a Numba loop over marked pairs, took **48.11 µs**.
The custom path also reuses buffers and replays a CUDA graph, so the timings
cannot isolate the effect of packing alone.

### Should the CPU or GPU pack the grid?

The original grid occupies 19,881 bytes as Booleans or 2,820 bytes in padded
32-bit words. Even with the larger transfer, packing on the GPU won on this
input. At 1,024 × 1,024, packing before upload won.

| Grid and task | Pack on CPU (µs) | Pack on GPU (µs) |
| --- | ---: | ---: |
| 141 × 141, aligned | 34.54 | 27.59 |
| 141 × 141, all angles | 41.27 | 35.86 |
| 1,024 × 1,024, aligned | 298.85 | 368.29 |

**Add a CuPy recipe for packed Boolean rows.** Include little-endian bit order,
zero padding, shifts across word boundaries and a 64-bit final count. Compare
CPU packing with a GPU warp ballot at several widths and densities. The
[tests](tests/test_day03.py) include offsets of exactly 32 and 64 columns and
dense inputs with more than four billion squares.

### Allocating a pinned array with the right shape

The first attempt reshaped the entire allocation returned by
`cupy.cuda.alloc_pinned_memory`. The pool returned more bytes than requested.
A 2,400 × 2,400 packed grid needed 180,000 words, but NumPy saw 262,144 and
rejected the reshape. **Show `cupyx.zeros_pinned` and `cupyx.empty_pinned`
first** when callers need a specific shape. For raw buffers, show the explicit
`count` argument to `numpy.frombuffer` and explain why it matters.

Run `uv run benchmarks.py --day 3` to reproduce the examples and synthetic
cases. The [saved samples](results/day03-l4.json) cover 11 timed calls per
method after three warm-ups, including synchronization and result retrieval.

<a name="day-4"></a>

## Day 4 · Finding repeating patterns

The [same input](https://raybell-nv.github.io/cuda-x-ds-aoc2026/#day-04) gives two
different tasks. With row boundaries, it contains 3,994 short searches.
Without boundaries, it gives a single search over 20,000 symbols.
The [CuPy kernels](day04.py) took **47.27 µs** and **36.75 µs** respectively,
including the upload and return of the answer.

### Checking colors in short strings with cuDF

For each possible period, the known colors that occupy the same slot must
agree. We expanded 6,810 known symbols into 32,722 candidate records,
then grouped by row, period and slot to compare the smallest and largest
color codes. The cuDF and CuPy pipeline took **6.75 ms**. The direct CuPy
kernel kept the comparisons within a thread and skipped the candidate table.
These are complete solve times, so the difference includes table construction,
grouping, result selection and the direct kernel’s use of CUDA graphs.

**Add a cuDF example that passes string offsets and character data to a
CuPy kernel.** Show how to keep the buffers alive, account for sliced
columns and handle null rows. Include both a group-by and a direct scan,
and report the temporary storage each needs as row lengths grow.

### Filtering matches during CUDA graph replay

For the joined sequence, the first 128 symbols ruled out all but **19 of
19,999** shorter periods. The second kernel still has to check every copy
because unknown colors can hide disagreements. The direct search took
**36.75 µs**. A CuPy implementation using cuFFT took **2.13 ms** to compute
costs for all distances and find the shortest valid period. The FFT path
uses ordinary CuPy calls and includes intermediate allocations.

**Add a CuPy example with a variable number of matches on each replay.**
Keep the match count on the GPU, reset it before each search and let the
next kernel read it directly. Test an empty result, a sparse result and
an all-unknown sequence where every period survives. This avoids a trip
back to Python between filtering and verification.

Run `uv run benchmarks.py --day 4` to reproduce the examples and synthetic
cases. The [saved samples](results/day04-l4.json) separate repeated solves
on resident data from the host timings used in the chart.

<a name="day-5"></a>

## Day 5 · Finding reachable numbers

The [nine-button keypad](https://raybell-nv.github.io/cuda-x-ds-aoc2026/#day-05)
illustrates how the same input can favor different processors. Numba
won the three-press search by **10.45×**. With unlimited presses and a
four-digit limit, a custom CuPy kernel won by **4.31×**, including upload.

### Summing distinct values by group in cuDF

With nine buttons and a skip option, three positions give 1,000 candidate
sequences. Only 88 distinct values remain. The [cuDF implementation](day05.py)
builds a table of keypad IDs and values, drops duplicate pairs and sums
the value column. This took **2.06 ms**. The CuPy kernel generated each
value and added it to the sum only on its first insertion, taking **19.37 µs**.
These times cover the whole solve, including candidate generation.

**Benchmark a grouped distinct sum that skips writing the deduplicated
table.** Compare it with `drop_duplicates` followed by a reduction.
Include data with many small groups, report peak temporary memory and
check that the same number can contribute once to each group.

### When is building a graph worth the cost?

In Part 2, each of the 10,000 possible displays has nine outgoing edges.
We built the 90,000 edges directly in compressed sparse row format.
Searching from zero with cuGraph and summing reachable values took
**6.33 ms** including graph construction and **4.73 ms** with a prebuilt
graph. The CuPy kernel generated moves during the search and finished in
**153.41 µs** including upload. The prebuilt timing includes traversal,
filtering and reduction, so it does not isolate traversal time.

**Add a cuGraph example for many small, independent searches.** Give
each graph its own range of vertex IDs and start one breadth-first search
from all the zero states. Compare the cost of returning full distance and
vertex arrays with a reachability bitmap for applications that only need
membership. Report graph construction separately. At 64 keypads, the
explicit graphs already contain **5.76 million edges**.

Run `uv run benchmarks.py --day 5` for the examples and synthetic batches.
The [timing samples](results/day05-l4.json) include both the original
keypad and batches of up to 1,024 independent keypads.

<a name="day-6"></a>

## Day 6 · Measuring distances from grid corners

The [41 × 41 grid](https://raybell-nv.github.io/cuda-x-ds-aoc2026/#day-06)
has 1,681 vertices and 3,280 undirected edges. Only four positions matter
in Part 2. A single CPU thread following grid lines found them in
**22.27 µs**. The same approach in CuPy took **68.40 µs** including upload.
The fastest method changed as the grid grew.

### Finding distances between selected points in cuGraph

Part 1 needs the distance to the nearest corner. One call to
`pylibcugraph.bfs` with four sources handles that case. Part 2 needs
separate distances from two adjacent corners. The [solver](day06.py)
runs two searches, reorders the results by vertex ID and extracts eight
distances. A single multi-source call would lose the distinction between
the two sources.

**Benchmark a query that accepts source and target IDs and returns a
small distance matrix.** Compare full traversal with stopping once every
target is reached. Include a grid with few vertices at each distance and
a graph with many. Measure graph construction, traversal, result
reordering and transfer separately. This would show where an optimized
query could save time.

Here the complete Part 2 solve took **42.14 ms** in cuGraph. Reusing
the built graph took **44.58 ms**. The sample ranges overlap, so the
difference between medians cannot tell us the construction cost.

### Reusing a table of neighbors in CuPy

At 641 × 641, the CuPy grid walk took **1.70 ms** for Part 2 including
upload and **0.47 ms** with the neighbor table and query indices on the
GPU. The full CuPy breadth-first search took **5.12 ms** including
upload. The grid walk builds the same table but follows only the
perimeter and four straight lines.

**Add a working example of CUDA graph replay with changing inputs.**
Capture one path that uploads a new edge list and builds a four-column
neighbor table, and a second that reuses it. Show how to keep the pinned
buffers alive and clear the per-vertex counters before rebuilding.
The [reuse test](tests/test_day06.py) alternates two grids of the same
size to catch stale connections, then repeats each query on the GPU.

Run `uv run benchmarks.py --day 6` for the example and synthetic grids.
The [timing samples](results/day06-l4.json) include the original input
and six synthetic sizes.

<a name="day-7"></a>

## Day 7 · Solving many sets of equations

The [coordinate benchmark](https://raybell-nv.github.io/cuda-x-ds-aoc2026/#day-07)
starts with 827 instructions. Several instructions can refer to the same
point, so keeping only the last definition loses information. We timed
preparing the equations and solving them separately.

### Sharing one name index across cuDF columns

Each instruction contains up to three point names. The same name needs
the same integer ID in every column. The [GPU parser](day07.py) extracts
fields with `str.extract`, fills missing fields, concatenates three name
columns and factorizes them together. CuPy builds a sparse graph and
cuGraph identifies the connected component containing the target.

For Part 2, the full preparation step took **50.88 ms** on the L4 and
**3.18 ms** in Python. Both started with text and returned 674 rows
of integers to host memory. These measurements include the graph
operations and transfers, so they cannot isolate the cost of cuDF.

**Provide an example that encodes several nullable columns together.**
Compare concatenation and factorization with reusing a shared dictionary.
Show how to preserve missing values and repeated definitions, then pass
the integer arrays directly to a GPU graph operation. Report the time
and peak memory for each stage as the number of instructions grows.

### Solving small systems in batches with CuPy

At 256 independent systems, the custom CuPy kernel solved Part 2 in
**0.658 ms** including upload, **5.33×** as fast as four-thread Numba.
At 1,024 systems the speedup fell to **2.46×**. The larger batch took
**3.878 ms** starting in host memory and **0.266 ms** with the equations
already on the GPU. Both runs returned all 1,024 coordinate pairs.

**Add a CuPy example that separates staging from transfer time.**
Compare a single upload, two alternating pinned buffers and input
produced directly on the GPU. Time the host copy, device transfer,
computation and result transfer separately. Verify every coordinate
after changing the batch to catch stale buffer reuse.

Run `uv run benchmarks.py --day 7` for the examples and synthetic batches.
The [saved samples](results/day07-l4.json) also include preparation and
solve times on the original instructions.

<a name="day-8"></a>

## Day 8 · Reading a slice of a long string

The [string benchmark](https://raybell-nv.github.io/cuda-x-ds-aoc2026/#day-08)
asks for 16 letters in both parts. Moving the start 100 trillion
positions forward increased the fastest CPU median from **2.750 µs**
to **2.916 µs**. Requesting more letters changed the comparison much
more. At 65,536 letters, the L4 won both parts.

### Testing large string positions in CuPy

The [CuPy kernel](day08.py) estimates which reversed slice contains
each letter using a square root. At large positions, a floating-point
estimate can land on the wrong side of a slice boundary. The kernel
checks both boundaries with 64-bit integer arithmetic before reading
the seed. A one-position error can change the rest of the lookup.

**Include a boundary test in the CuPy indexing examples.** Compare
the kernel against Python’s exact integer square root for the last
letter of a slice and the first letter of the next. Show how to test
positions above 2⁵³ with tiny input and output arrays. The
[replay test](tests/test_day08.py) also changes the seed and position
between calls to catch accidental reuse of old inputs.

### Measuring the cost of fetching letters by index

In Part 2, generating indices in CuPy and gathering bytes with
`Series.take` in cuDF took **1.921 ms** on the original input.
The fused CuPy kernel took **20.995 µs**. At 4,194,304 letters, the
two paths took **5.664 ms** and **2.403 ms** respectively. Both
returned the entire string to Python. These timings cover the full
solve, including construction of the cuDF Series.

**Benchmark gathering from a generated index sequence.** At the largest
size the separate 32-bit index array occupies 16 MiB for a 4 MiB result.
Compare a materialized index array, a generated index per thread and
reuse of the same indices across several columns. Report peak temporary
memory and time the gather separately from conversion back to Python.

Run `uv run benchmarks.py --day 8` for the example and synthetic reads.
The [timing samples](results/day08-l4.json) include both starting positions
and a separate CuPy run with the seed and start already on the GPU.

<a name="day-9"></a>

## Day 9 · Updating connections on a circuit board

The [circuit board](https://raybell-nv.github.io/cuda-x-ds-aoc2026/#day-09)
has 19,600 tiles. Local deductions reveal 17,149 traces. Connecting
all 19,036 traces takes seven rounds on the L4, including the final
connectivity check. The number of unresolved tiles drops from
**1,887 to 522, 153, 52, 21, 8 and finally 0**.

### Covering the grid when CuPy launches fewer blocks

The [local repair kernel](day09.py) synchronizes CUDA blocks after every
pass over the board. The original board needed 27 passes in Part 1,
including the final check for changes. Synchronizing on the GPU lets the
kernel repeat without returning a flag to Python after each pass.

On the 768 × 768 board we requested 4,608 blocks of 128 threads.
CuPy warned that it reduced the cooperative launch to 696 blocks.
A kernel that updates just one tile per thread would leave most tiles
untouched. Our loop advances by the number of threads actually launched
and keeps every thread in the synchronization calls.

**Add an oversized grid to the CuPy cooperative groups example.**
In the [CuPy repository](https://github.com/cupy/cupy), pair the
`RawModule` example with a test that covers more tiles than can be
resident at once. Compare every tile with a CPU reference, including
the final partial block. The warning could link to this example and
suggest a grid-stride loop.

### Adding connections to a cuGraph network

In Part 2 the [cuGraph implementation](day09.py) builds a symmetric
edge list from the confirmed links, creates an `SGGraph`, calls
`weakly_connected_components` and puts the labels back in tile order.
The median solve time was **371.566 ms**. CuPy used union-find directly
on the grid and took **0.783 ms**. Both medians include the local
deductions, upload and return of the print time. The comparison does
not isolate the cost of the component algorithm.

**Add a sequence of edge insertions to the
[cuGraph benchmarks](https://github.com/rapidsai/cugraph).** Keep
the 19,600 vertex IDs fixed and retain isolated vertices as links
appear. Report edge extraction, graph construction, component labeling
and label reordering separately. Compare a fresh graph in each round
with reusing the previous labels to merge newly connected components.
Verify the partition by vertex membership because label numbers can
differ between implementations.

Run `uv run benchmarks.py --day 9` to reproduce the example and
synthetic boards. The [timing samples](results/day09-l4.json) include
the number of local passes in each round.

<a name="day-10-feedback"></a>

## Day 10 · Robot routes and shared commands

On the [five maps](https://raybell-nv.github.io/cuda-x-ds-aoc2026/#day-10),
each of the 26 robots can reach just one shelter. The challenge in Part 2
is finding the shortest sequence of commands that gets every robot in a
region to its shelter at the same time.

### What happens when a CuPy search queue fills up?

The second region has 12 robots with 17 possible positions each.
Even one bit for each of the 17¹² combinations would require **66 TiB**.
The [CuPy search](day10.py) packs a combination into a 60-bit key and
stores only the keys it visits in a hash table. Smaller regions can
use a bitset. Each block signals overflow before writing past the queue.
Python doubles the capacity and retries the search.

**Add a bounded queue example to the [CuPy repository](https://github.com/cupy/cupy).**
Show how to distinguish a full queue from an exhausted search and how
to clear the visited set before retrying. Our [regression test](tests/test_day10.py)
starts with space for 256 states and a corridor that needs 300 commands.
It forces a retry with both storage formats and checks the answer again
with the input already on the device. A second case has no solution.

### Searching long, narrow paths with cuGraph

Part 1 took **133.837 ms** with cuGraph and **0.336 ms** with CuPy.
Both include transfers. The cuGraph version also builds the graph and
restores cell order. To separate those costs, we timed just
`pylibcugraph.bfs` and device synchronization on prebuilt graphs with
**3,072 vertices** and one source per disjoint path.

Moving the source from one end to the middle of each path kept the
graph and source count fixed. On three paths of 1,024 vertices each,
the maximum distance fell from 1,023 to 512 edges and the median fell
from **273.637 ms to 130.463 ms**. On 192 paths of 16 vertices each,
the change was smaller, from **7.872 ms to 6.703 ms**.

**Add this path sweep to the [cuGraph benchmarks](https://github.com/rapidsai/cugraph).**
Starting in the middle reduces the number of search levels and lets
each level visit more vertices. Record active vertices, kernel launches
and host waits per level to see which costs dominate. Try advancing
multiple levels per launch for narrow paths. Check every vertex’s
distance against its offset from the source in both directions.

Run `uv run benchmarks.py --day 10` on a CUDA 13 host. The
[`graph_paths` function](day10.py) runs without the private maps.
The [raw samples](results/day10-l4.json) include both source positions
at five path lengths, with three warm-ups and 11 timed searches per case.

### How long does cuOpt take to rule out a shorter route?

On the first region of the original Day 10 input, cuOpt ruled out exactly
29 commands in **513 ms** and found a valid 30-command sequence in **1.89 s**.
Numba found the minimum in **3.37 ms**. We used that minimum to pick the
two lengths to check. Ruling out one length alone does not prove that
every shorter sequence fails. Each cuOpt median covers model creation and
solving over three warm trials. We replayed the returned commands outside
the timer. [Day 10 timings and presolve logs](results/cuopt-day10.json)

**Report when CPU presolve finishes the job.** The thread budget listed
a GPU worker, but PaPILO resolved every Day 10 check during presolve.
On [Day 7](results/cuopt-day07.json), PSLP also solved both linear programs
in presolve. A structured result field identifying the phase that finished
the solve would help benchmark authors distinguish GPU execution from
CPU preprocessing.

For Day 7, cuOpt found weights that cancel every coordinate except the
target. Applying them to the two columns of offsets gave both coordinates.
We checked the weights with exact fractions outside timing. Across seven
warm trials, model construction, solving and coordinate recovery took
3.04 ms and 3.53 ms versus 12.24 µs and 36.06 µs for Numba.
Run [the checker](cuopt_check.py) with `uv run cuopt_check.py 7` or
`uv run cuopt_check.py 10` in the repository with the original inputs.

On the first public region, the paired model proved 20 commands infeasible
in **52.5 ms** and found a replay-verified 21-command route in **65.3 ms**.
These medians include model creation over seven warm trials. The pair model
succeeded every time. At 21 commands the individual model succeeded three
times and hit the five-second limit four times. A timeout leaves feasibility
unresolved. Run `uv run vroom_cuopt.py --output repeated.json` to compare them.

In the original single-call test, cuOpt found a valid 21-step route in **1.07 seconds**.
With 20 steps it reached the **60-second limit**. An [independent search](tests/test_day10.py)
proved that 21 is the minimum.

**Add both cases to the [cuOpt MIP benchmarks](https://github.com/NVIDIA/cuopt).**
Track time to find a feasible route separately from time to prove infeasibility.

<details>
<summary>Reproduce the cuOpt results and inspect the solver statistics</summary>

Run `uv run day10_cuopt.py` on a CUDA 13 host. cuOpt 26.10.1
[requires cuDF 26.10.x](https://pypi.org/pypi/cuopt-cu13/26.10.1/json).
The [script](day10_cuopt.py) uses cuDF 26.10.2 in its own uv environment
so the main benchmarks can keep cuDF 26.12.0.

The model chooses one shared direction per step. A robot stays put at a
wall and can leave a shelter. All three must be sheltered at the end.

- **20 steps.** With 80 binary variables and 699 constraints, cuOpt spent
  5.60 seconds on root cut passes, explored 1,242 nodes and returned
  `TimeLimit` after 60.15 seconds. Try fewer root cut passes and compare
  node counts and time to prove infeasibility.
- **21 steps.** With 84 binary variables and 759 constraints, cuOpt explored
  six nodes and returned `Optimal`. Replaying `RRRRDLLLLDDDDRRUURRDD`
  confirmed that all three robots reached their shelters.

The [L4 results](results/day10-cuopt.json) cover one `Solve` call per case,
excluding model construction and replay. They are separate from the
full-input timing chart.

</details>

<a name="day-11-feedback"></a>

## Day 11 · Counting possible starting values

The [original program](https://raybell-nv.github.io/cuda-x-ds-aoc2026/#day-11)
runs 165 instructions in order. Part 1 updates one value. Part 2 counts
all starting values that reach 2026, including negative IDs. Numba won
both parts on one program. The synthetic runs batch independent programs
to show how much parallel work changes the result.

### Summing large signed integers in CuPy

Part 2 has **213,349,098,628,744** matches. The [CuPy kernel](day11.py)
keeps 172 signed changes in the count and sums them with
`__shfl_down_sync`. Every lane in the warp calls the shuffle. When the
source lane is out of range, the shuffle returns the caller’s own value.
Adding it unconditionally can double a large signed integer in an unused
lane, even if the sum in lane zero fits.

**Add a full-warp reduction to the [CuPy RawKernel examples](https://github.com/cupy/cupy).**
Show the shuffle outside the condition and guard the addition with
`lane < delta`. Put a large value such as 2⁶⁰ + 1 in lane 31 and check
the partial sums as well as the result. Our [GPU test](tests/test_day11.py)
uses that offset in the last lane and compares the result with Python
integers. The small input also catches a conversion to floating point
that loses the final unit.

### Updating selected rows repeatedly in cuDF

The Part 1 column implementations compute a candidate value and keep it
where a condition on the old value is true. Each step needs the previous
result. On 64-instruction synthetic programs, the cuDF median went from
**139.690 ms** for one program to **154.041 ms** for 32,768.
At the largest size the equivalent CuPy column operations took
**34.479 ms** and one CuPy kernel took **14.831 ms**.

**Separate Series creation from the cost of updating values in the
[cuDF benchmarks](https://github.com/rapidsai/cudf).** The current loop
constructs 256 Series per synthetic batch, four per instruction. Compare
that loop with a run that reuses the same Series. Measure the comparison,
arithmetic and `Series.where` operations together, then compare against
one fused operation. Keep the integer type, threshold equality behavior
and returned values identical. The reported timings include layout
conversion, upload and return, so they cannot isolate `where` alone.

Run `uv run benchmarks.py --day 11` on a CUDA 13 host. The
[raw samples](results/day11-l4.json) include the public example, six
synthetic batch sizes and a separate run with programs already on the L4.

<a name="day-12-feedback"></a>

## Day 12 · Reusing routes through a maze

The [maze](https://raybell-nv.github.io/cuda-x-ds-aoc2026/#day-12) has
6,131,066,257,801 cells per side, but only 36 room types. Numba needed
**1.821 ms** to find and reuse 72 routes between doorways. Moving the
route sums to the L4 brought the total to **1.886 ms**. The two
experiments below separate the weighted graph search from the arithmetic
that remains once we know the routes.

### Repeating cuGraph searches as distances change

Our [weighted graph check](day12_graph.py) needs the distances from
three different sources to selected destinations at each of nine
levels. Each source links to one side of all 36 rooms. We need a
separate distance for each source, so taking the minimum over all
three would lose information. Each level has **27,363 vertices** and
**34,280 directed edges**. The weights change at each level.

SciPy 1.18.1 accepts three source indices in one call to `dijkstra`.
With pylibcugraph 26.12.0 we made three `sssp` calls per level and
indexed the distances by the returned vertex IDs. We used float64
weights to preserve the integer steps on these inputs. Both methods
returned the same distances for all six door pairs in every room at
every level. Starting from the floor distances, SciPy took **56.231 ms**
and cuGraph took **719.133 ms**, including graph construction and transfers.

A separate run synchronized the GPU around two stages. Creating the
vertex IDs and nine `SGGraph` objects took **3.875 ms**. The 27 searches,
output allocation and indexing took **708.260 ms**. These medians exclude
edge preparation, transfers and the final selection of door distances.
They point to the search and output steps as the first place to investigate.

**Add a three-source case to the [cuGraph benchmarks](https://github.com/rapidsai/cugraph).**
Compare the current loop with a prototype that returns a distance row
per source in one call. Measure traversal and reordering separately. Include a case
that needs only the selected targets and no predecessors. Check source
identity, unreachable doors and integer distances above 2²⁴.

### Looking up and summing route lengths in CuPy

The [route solver](day12.py) looks up the length of every child route
and sums each row. At 32,768 synthetic tables, the indexed array in
`costs[batch, rows].sum(axis=2)` contains **702 MiB** of int64 values
per full round. Eight full rounds run before the final crossing.

On CuPy 14.3.0 this took **222.174 ms**. A single `RawKernel` kept two
small arrays of lengths in shared memory per block and read one byte
per child index. It took **29.355 ms** with the same upload and return,
or **6.139 ms** with the inputs already on the GPU. The comparison
changes both memory traffic and the number of launches.

**Add an indexed reduction example to the [CuPy performance guide](https://docs.cupy.dev/en/stable/user_guide/performance.html).**
Show advanced indexing followed by a sum, then a kernel that combines
them. Test widths of 31, 32, 33 and 39, report peak temporary memory and
keep the sums in int64. The [corridor test](tests/test_day12.py)
checks a result above 2⁵³ where float64 loses individual steps.

Run `uv run benchmarks.py --day 12` on a CUDA 13 host. The public
example exercises the same search pattern with 243 vertices and the
synthetic route tables use seed 2026. The [raw samples](results/day12-l4.json)
include graph sizes and timings, the synchronized profile and all six batch sizes.
