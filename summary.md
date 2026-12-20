# Advent of Code 2026 with CUDA-X for Data Science

**When do CUDA-X libraries take over?** [The scaling
study](README.md#where-cuda-x-libraries-take-over) grows each puzzle until
the GPU wins. Parquet queries won first and by the most: the fastest GPU
engine beat the fastest CPU engine by 26× on 100 million Day 1 IDs and
33× on five million Day 4 symbols. Solvers built only from CuPy, cuDF and
cuGraph calls beat four-thread Numba on 11 of 23 parts, by up to 9.42×
on Day 5, Part 2. The rest stayed behind within the tested sizes.

**Moving a data processing pipeline to the GPU?** [Compare the same Parquet
queries](https://raybell-nv.github.io/cuda-x-ds-aoc2026/#data-processing)
in pandas, cuDF, cudf.pandas, Polars and DuckDB with Sirius. The original
Day 4 query ran fastest on Polars CPU. On two million synthetic symbols,
Sirius was fastest at 50.31 ms. The [maintainer notes](feedback.md#data-processing-feedback)
cover key counts, memory allocation and grouped reductions.

**Looking for the fastest solver?** The charts for Days 3–12 include
compiled Numba loops alongside other CPU methods. A custom CUDA kernel
can use a different algorithm. [Compare like-for-like operations and
optimized solvers](https://raybell-nv.github.io/cuda-x-ds-aoc2026/#comparisons)
to see how the choice changes the result.

On the original inputs, the largest GPU speedup came from **Day 3, Part 2**.
CuPy counted squares at every orientation **53.68×** as fast as Numba,
including the upload. **Days 5, 6, 9 and 10** compare cuGraph with custom
CuPy kernels for reachability, grid reconstruction, connected components
and shortest paths. **Day 12** checks weighted routes with SciPy and
cuGraph and measures how quickly Numba and CuPy can reuse those routes.

## Days 1–12 · Benchmarked on an NVIDIA L4

| Puzzle | What you need to do | Library fit and results |
| --- | --- | --- |
| [Day 1, Part 1](https://adventofcode.com/2026/day/1) | Multiply the three IDs that appear most often. | **cuDF** can count IDs with `value_counts()`. **CuPy** can build a histogram with `bincount()` for a small ID range. NumPy won on the 1,993-ID input. [**cuVS**](https://raybell-nv.github.io/cuda-x-ds-aoc2026/#day-01-selection) selected the top three from one million precomputed counts in **226 µs**. |
| [Day 1, Part 2](https://adventofcode.com/2026/day/1#part2) | Multiply the three rarest IDs that actually appear. | A custom **CuPy** kernel counted IDs and selected the smallest positive counts in one pass over the input. It achieved **1.48×** NumPy’s speed on repeated solves. |
| [Day 2, Part 1](https://adventofcode.com/2026/day/2) | Measure how far an object travels between waypoints. Two consecutive targets with the same label are six steps apart. | **CuPy** can compare adjacent waypoint ranks in parallel and count how often the sequence wraps around. NumPy won on the 994-instruction input. |
| [Day 2, Part 2](https://adventofcode.com/2026/day/2#part2) | Choose the farthest remaining target at each step and calculate the total distance. | **CuPy** can find the final label with a minimum reduction. **Python’s byte search** can stop at the first matching label and won at every size tested. |
| [Day 3, Part 1](https://adventofcode.com/2026/day/3) | Count grid-aligned squares with four marked corners. | A custom **CuPy** kernel checked 32 positions at once using packed bits. It found **392** squares on the 141 × 141 grid at **1.74×** Numba’s speed, including upload. |
| [Day 3, Part 2](https://adventofcode.com/2026/day/3#part2) | Count squares at all angles, including grid-aligned squares. | **CuPy** tested multiple orientations in parallel. It found **1,976** squares on the same grid at **53.68×** parallel Numba’s speed, including upload. |
| [Day 4, Part 1](https://adventofcode.com/2026/day/4) | Find the shortest pattern that fits the known colors in each row and sum the lengths. | **CuPy** handled one row per thread. It returned **8,144** at **5.02×** Numba’s speed. A **cuDF** group-by also worked but took 6.75 ms to build and process the candidate table. |
| [Day 4, Part 2](https://adventofcode.com/2026/day/4#part2) | Join the rows and find the shortest pattern for all 20,000 symbols. | A **CuPy** kernel ruled out all but 19 shorter candidates before checking each in full. It found a period of **1,932** at **3.04×** the speed of Numba with a similar filter. |
| [Day 5, Part 1](https://adventofcode.com/2026/day/5) | Sum the distinct numbers reachable from zero in up to three button presses. | **Numba** won on one keypad, summing 88 numbers to **22,644** in **1.854 µs**. **CuPy** can check many keypads in parallel. **cuDF** can remove duplicate pairs of keypad and value. |
| [Day 5, Part 2](https://adventofcode.com/2026/day/5#part2) | Allow unlimited presses and ignore results above 9,999. Sum every reachable number once. | **cuGraph** can search the directed graph of 10,000 displays. A custom **CuPy** kernel computed moves as needed, summing 8,524 values to **39,659,180** at **4.31×** Numba’s speed including upload. |
| [Day 6, Part 1](https://adventofcode.com/2026/day/6) | Find the center ID of a square grid from its connections. | **cuGraph** can search from all four corners at once. On the 41 × 41 grid, **Numba** crossed 20 squares diagonally and found **ID 256** in **15.882 µs**. |
| [Day 6, Part 2](https://adventofcode.com/2026/day/6#part2) | Use three known positions to find the coordinates of ID 2026. | **cuGraph** can measure distances from two adjacent corners. **CuPy** and **Numba** can trace just four paths to the perimeter. Numba found **(36, 57)** in **22.270 µs**, 3.07× as fast as CuPy including upload. |
| [Day 7, Part 1](https://adventofcode.com/2026/day/7) | Find a point using fixed coordinates, offsets and midpoints. Ignore unrelated instructions. | **cuDF** extracted names and numbers. **cuGraph** identified the 153 connected equations. Python prepared this small input faster, and **Numba** solved it in **4.100 µs**, returning **(15512, 14274)**. |
| [Day 7, Part 2](https://adventofcode.com/2026/day/7#part2) | Find X by combining equations, even when other points have no unique position. | **Numba** isolated X at **(12187, 14041)** in **15.415 µs**. A custom **CuPy** kernel used one CUDA block per system to solve independent batches in parallel. |
| [Day 8, Part 1](https://adventofcode.com/2026/day/8) | Append reversed slices to a seed string and read 16 letters at the requested position. | **Numba** traced neighboring letters together and returned `hfdwnrcnqcdwnqhf` in **2.750 µs**. **CuPy** can trace many positions in parallel. |
| [Day 8, Part 2](https://adventofcode.com/2026/day/8#part2) | Move the start forward 100 trillion positions and read another 16 letters. | **Numba** returned `rchfddcqnrchfnwd` in **2.916 µs**. A fused **CuPy** kernel took **20.995 µs**. Generating a separate index array and gathering with **cuDF** took **1.92 ms**. |
| [Day 9, Part 1](https://adventofcode.com/2026/day/9) | Infer damaged traces from their neighbors and sum the print times of known traces. | **CuPy** processed the grid in parallel, identifying 17,149 traces in **126.418 µs**. The board would take **8,023,509,727 µs** to print. |
| [Day 9, Part 2](https://adventofcode.com/2026/day/9#part2) | Make every trace part of a single loop. | **CuPy** tracked connected paths on the grid, finding a print time of **8,776,825,166 µs** in **783.406 µs**. Building an edge list and using **cuGraph** in each round took **371.57 ms** overall. |
| [Day 10, Part 1](https://adventofcode.com/2026/day/10) | Move one robot at a time to a shelter. Multiply the minimum command counts across regions. | **cuGraph** can search from all shelters at once. Each robot can reach just one shelter. **Numba** found the product **41,844,940,800** in **69.535 µs**, 4.83× as fast as CuPy including upload. |
| [Day 10, Part 2](https://adventofcode.com/2026/day/10#part2) | Broadcast each direction to every robot in a region until all are sheltered at once. | **CuPy** used the farthest robot’s remaining distance to prune the search. It found **837,496,800** in **3.89 ms** including upload, 9.92× as fast as four-thread Numba. |
| [Day 11, Part 1](https://adventofcode.com/2026/day/11) | Start the accumulator at 2026 and apply 165 instructions in order. | Single-threaded **Numba** returned **8,523,187** in **1.815 µs**, 22.57× as fast as the **CuPy** kernel including upload. |
| [Day 11, Part 2](https://adventofcode.com/2026/day/11#part2) | Count every integer location ID that makes the program return 2026. | **Numba** tracked 172 changes in the count across the number line and found **213,349,098,628,744** matching IDs in **38.043 µs**. **CuPy** used one warp per program and took **101.016 µs** including upload. |
| [Day 12](https://adventofcode.com/2026/day/12) | Find the shortest walk across a maze after eight recursive expansions. | **Numba** reused 72 routes between doorways and found **883,281,830,313,354 steps** in **1.821 ms** from parsed diagrams. Using **CuPy** for the sums took **1.886 ms** including CPU preparation and transfers. There is one numerical answer. |

**How input size affects speedup.** Each speedup divides the CPU median by the GPU
median. The Day 1 and Day 2 comparisons use 10 million synthetic IDs or instructions.

- [Day 1 counting](https://raybell-nv.github.io/cuda-x-ds-aoc2026/#day-01-arrays) reached **1.67×** with cuDF versus pandas and **1.74×** with 8-bit CuPy versus NumPy, including upload. For [existing Parquet files](https://raybell-nv.github.io/cuda-x-ds-aoc2026/#day-01-engines), Polars GPU via cuDF reached **1.81×** versus Polars CPU, and DuckDB with Sirius reached **2.29×** versus DuckDB CPU.
- [Day 2 waypoint distance](https://raybell-nv.github.io/cuda-x-ds-aoc2026/#day-02) reached **1.88×** with fused CuPy versus NumPy when both started in pinned host memory. Starting in ordinary host memory added a staging copy and brought the ratio down to **0.59×**.
- [Day 3 square counts](https://raybell-nv.github.io/cuda-x-ds-aoc2026/#day-03-speedup) compare the fastest CPU and CuPy methods at each size, including upload. On synthetic grids with about 8% of cells marked, the smallest tested grids where CuPy beat Numba were **128 × 128** for Part 1 and **64 × 64** for Part 2.
- [Day 4 repeating patterns](https://raybell-nv.github.io/cuda-x-ds-aoc2026/#day-04-speedup) favored the CPU at 1,000 synthetic symbols. At 5,000 symbols, CuPy won both parts including upload. At 500,000 symbols it reached **19.62×** for separate rows and **8.08×** for the joined sequence.
- [Day 5 reachability](https://raybell-nv.github.io/cuda-x-ds-aoc2026/#day-05-speedup) scales by running independent searches together. On 1,024 synthetic keypads, CuPy processed the batch **13.13×** as fast as four-thread Numba in Part 1 and **262.50×** as fast in Part 2.
- [Day 6 grid reconstruction](https://raybell-nv.github.io/cuda-x-ds-aoc2026/#day-06-speedup) favored single-threaded Numba on the original 41 × 41 grid. The smallest tested grid where CuPy won both parts was **161 × 161**. On the 641 × 641 grid, CuPy reached **10.33×** for the center and **5.95×** for the coordinates.
- [Day 7 coordinates](https://raybell-nv.github.io/cuda-x-ds-aoc2026/#day-07-speedup) favored single-threaded Numba for one system. CuPy reached its highest speedups at 256 synthetic systems, **4.70×** in Part 1 and **5.33×** in Part 2. These measurements start after parsing and include upload.
- [Day 8 string reads](https://raybell-nv.github.io/cuda-x-ds-aoc2026/#day-08-speedup) favored Numba for the original 16 letters. The shortest tested read where CuPy won both parts was **65,536 letters**. At 4,194,304 letters, CuPy reached **3.58×** and **3.16×**, including the return of the entire string.
- [Day 9 circuit repairs](https://raybell-nv.github.io/cuda-x-ds-aoc2026/#day-09-speedup) ran **24.51×** and **5.23×** as fast on the L4 as the fastest CPU method on the 140 × 140 input. The 768 × 768 synthetic board needed 125 connectivity checks in Part 2, compared with seven on the input.
- [Day 10 robot routes](https://raybell-nv.github.io/cuda-x-ds-aoc2026/#day-10-speedup) tested batches of regions with three robots each. CuPy first beat Numba at **256 synthetic regions** in Part 1 and **16** in Part 2. At 1,024 regions it reached **1.86×** and **27.44×**, including upload.
- [Day 11 matching locations](https://raybell-nv.github.io/cuda-x-ds-aoc2026/#day-11-speedup) used batches of independent 64-instruction programs. Including upload, Numba won Part 1 at every tested size. In Part 2, CuPy first beat Numba at **64 programs** and reached **4.40×** at 32,768.
- [Day 12 route sums](https://raybell-nv.github.io/cuda-x-ds-aoc2026/#day-12-speedup) start with the routes already identified. CuPy first beat Numba at **8 synthetic tables** and reached **21.43×** at 4,096 tables, including upload. Each table has 72 routes.

## Library guides

[cuDF](https://docs.nvidia.com/cudf/latest/cudf/) ·
[cudf.pandas](https://docs.nvidia.com/cudf/latest/cudf_pandas/) ·
[CuPy](https://docs.cupy.dev/en/stable/) ·
[cuGraph](https://docs.nvidia.com/cugraph/latest/) ·
[cuOpt](https://docs.nvidia.com/cuopt/) ·
[cuVS selection](https://docs.nvidia.com/cuvs/user-guide/api-guides/other-ap-is/k-selection) ·
[Polars GPU](https://docs.pola.rs/user-guide/gpu-support/) ·
[DuckDB with Sirius](https://duckdb.org/docs/2.0/core_extensions/sirius)
