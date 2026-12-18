# Feedback for NVIDIA CUDA-X for Data Science

**Prioritize small frequency queries in cuDF.** Finding the three most common
IDs in 1,993 rows took **6.05 ms** with the data already on an NVIDIA L4,
compared with **0.258 ms** in pandas. At 10 million synthetic rows, cuDF beat
pandas even including the upload. The first question for maintainers is how
much work cuDF can skip when the caller needs only three results.

These observations come from Advent of Code 2026 Day 1. The [puzzle input](inputs/day01.txt)
has 500 distinct IDs ranging from 103 to 998. The [synthetic benchmark](day01.py)
scales to 10 million rows but uses only IDs 1–100. That difference matters for
both histogram size and transfer cost.

## 1. Reduce the cost of counting and selecting a few IDs in cuDF

The [Part 1 code](day01.py) calls `series.value_counts().index[:3].to_numpy()`.
The application needs three IDs, while the expression asks cuDF to produce
all counts in frequency order.

| Part 1 input | pandas | cuDF from host | cuDF already on GPU |
| --- | ---: | ---: | ---: |
| 21 example IDs | 0.177 ms | 5.82 ms | 5.75 ms |
| 1,993 puzzle IDs | 0.258 ms | 6.59 ms | 6.05 ms |
| 1 million synthetic IDs | 5.80 ms | 9.90 ms | 7.77 ms |
| 10 million synthetic IDs | 50.87 ms | 32.15 ms | 14.64 ms |

Profile Python dispatch, counting, sorting, and returning the result separately.
Compare the current expression with
`series.value_counts(sort=False).nlargest(3).index.to_numpy()` and try
`nsmallest(3)` for Part 2. If ranking contributes little, prioritize the
overhead shared by both paths. The [synthetic timings](results/day01-l4.json)
and [puzzle timings](results/day01-puzzle.json) cover the whole operation.

For bounded integer keys, test a histogram followed by selection of just the
requested IDs. Preserve the API's handling of nulls and
ties. For the puzzle, skip absent IDs and check the fourth count to detect a
tie at the cutoff. Track latency on the two small inputs and guard against
regressions on large or sparse inputs.

## 2. Make repeated small GPU operations easier to write

For Part 2, we needed the three least frequent IDs **among IDs present**.
The [puzzle measurements](results/day01-puzzle.json) start with the same
host `uint16` array and end with a Python answer.

| Part 2 implementation | Median time |
| --- | ---: |
| cuDF `value_counts` and slice | 5,882.68 µs |
| CuPy `bincount`, `where`, and `argpartition` | 1,210.93 µs |
| NumPy with the same histogram operations | 17.52 µs |
| [Custom CuPy kernel](day01_part2.py) with CUDA graph replay | 11.97 µs |

The custom kernel delivered a **1.46× speedup over NumPy** using a single
CUDA block, 1,024 bins, mapped pinned memory, and a reusable graph for a
fixed input length. It also computes the product on the GPU. We changed
these together, so the contribution of each optimization remains unknown.

**Give Python users a reusable alternative to writing a CUDA kernel.** Test a
graph-compatible histogram and selection operation that accepts a known bin
count and reusable output buffers. In the CuPy example, add buffer reuse,
fusion, and graph replay one at a time. Report setup time and how many calls
it takes to beat NumPy including setup.

## 3. Show when data movement changes the recommendation

At 10 million synthetic rows, the [Part 1 histogram](results/day01-l4.json)
took NumPy **19.85 ms**. CuPy took **24.72 ms** with a 64-bit upload,
**11.77 ms** with conversion to 8 bits and upload, and **2.38 ms** with
64-bit IDs already on the GPU. The smaller upload moved 10 MB instead of 80 MB.
The range check was outside the timer. The real puzzle IDs would overflow
`uint8`.

**Show upload bytes, input type, and where the data starts** alongside each
speedup in performance guides. Include a range check and time it when the
schema does not guarantee that the values fit. Demonstrate buffer
reuse before recommending pinned memory. In the [upload test](day01_io.py),
reusing the GPU destination reduced the 1,993-ID copy from 116.95 to 24.49 µs.
Pinning the source as well brought it to 23.04 µs.

## 4. Explain why Polars GPU performance depends on the source

The [Polars query](day01_engines.py) grouped the same 10 million IDs, sorted
by count, and returned three rows. Changing the source reversed the result.

| Source | Polars CPU | Polars GPU via cuDF | CPU time ÷ GPU time |
| --- | ---: | ---: | ---: |
| NumPy array in host memory | 45.81 ms | 63.34 ms | 0.72× |
| Existing Parquet file | 81.25 ms | 39.31 ms | 2.07× |

**Include the cost of moving data in cudf-polars query profiles.** Show
the input source, bytes copied, and time spent planning, reading,
transferring, and executing. Compare rebuilding the LazyFrame on each call,
as the [benchmark](results/day01-polars.json) does, with reusing one. Keep
`GPUEngine(raise_on_fail=True)` enabled so a fallback cannot hide a regression.

Writing Parquet was outside the timer. For the tiny puzzle file,
[loading into a synchronized GPU array](results/day01-puzzle.json) took
2.48 ms via cuDF Parquet, 1.34 ms via cuDF CSV, and 0.316 ms via NumPy text
parsing plus CuPy upload. A guide should distinguish reading existing Parquet
from converting an array for one query.

## 5. Make GPU execution verifiable in the Sirius integration

On 10 million Parquet rows, [DuckDB with Sirius](results/day01-duckdb.json)
took **18.90 ms** versus **45.06 ms** on DuckDB CPU. To verify execution we
disabled fallback and matched a completion message in DuckDB logs during a
separate probe. A [native table probe](README.md#polars-and-duckdb-with-sirius)
aborted the process with Sirius backend `1290c3ea84`.

**Report the execution engine and fallback reason per query** in structured
fields that callers can check without parsing logs. Test the same query on
Parquet and a native table in separate processes. With fallback disabled,
an unsupported plan should return a clear error and leave the connection usable.

## Reproduce the measurements

Follow the [environment setup](README.md#reproduce-the-benchmark) and run
the following from the repository root. The first command includes the
example, puzzle, and synthetic sizes. The engine runs use the example and
synthetic sizes only.

```sh
.venv/bin/python day01.py --gpu --input inputs/day01.txt
.venv/bin/python day01_part2.py inputs/day01.txt --benchmark
.venv/bin/python day01_io.py inputs/day01.txt
.venv/bin/python day01_engines.py polars --output inputs/day01-polars.json
.venv/bin/python day01_engines.py duckdb --output inputs/day01-duckdb.json
```

Results are warm medians on one Intel Xeon and NVIDIA L4 machine with
cuDF and cudf-polars 26.12, CuPy 14.3.0, and CUDA 13. Part 1 and the query
engines used 11 trials. Part 2 and loading used 101. The solver timings
exclude file reads, imports, and graph setup. The Parquet queries include
reads with potentially warm caches. Recheck on other hardware, ID ranges,
and frequency distributions before choosing any automatic CPU/GPU threshold.
