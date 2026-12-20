# Advent of Code 2026 with CUDA-X for Data Science

## Which library fits the task?

| Library | Use it for | Example |
| --- | --- | --- |
| CuPy | Arrays and custom GPU functions | [Count squares](https://raybell-nv.github.io/cuda-x-ds-aoc2026/#day-03) by checking many possible corners at once. |
| cuDF | Tables, joins and grouped counts | [Count IDs](https://raybell-nv.github.io/cuda-x-ds-aoc2026/#day-01-arrays) with the same `value_counts()` operation you might use in pandas. |
| cudf.pandas | Running existing pandas code on a GPU | [Compare three queries](https://raybell-nv.github.io/cuda-x-ds-aoc2026/#data-processing) with pandas and cuDF. |
| cuGraph | Paths through networks | [Find distances](https://raybell-nv.github.io/cuda-x-ds-aoc2026/#day-06-method) from the corners of a grid. |
| cuVS | Finding the highest or lowest scores | [Pick the three most common IDs](https://raybell-nv.github.io/cuda-x-ds-aoc2026/#day-01-selection) once you have the counts. |
| cuOpt | Finding the best solution under constraints | [Find the shortest sequence of commands](https://raybell-nv.github.io/cuda-x-ds-aoc2026/#day-10-cuopt) that gets every robot to safety. |
| Polars GPU and DuckDB with Sirius | Querying files on disk | [Group IDs by frequency](https://raybell-nv.github.io/cuda-x-ds-aoc2026/#day-01-engines) directly from a Parquet file. |

<details>
<summary>Methods and results for all 23 puzzle parts</summary>

| Puzzle | Task | Methods and timings |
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

</details>

## Library guides

[cuDF](https://docs.nvidia.com/cudf/latest/cudf/) ·
[cudf.pandas](https://docs.nvidia.com/cudf/latest/cudf_pandas/) ·
[CuPy](https://docs.cupy.dev/en/stable/) ·
[cuGraph](https://docs.nvidia.com/cugraph/latest/) ·
[cuOpt](https://docs.nvidia.com/cuopt/) ·
[cuVS selection](https://docs.nvidia.com/cuvs/user-guide/api-guides/other-ap-is/k-selection) ·
[Polars GPU](https://docs.pola.rs/user-guide/gpu-support/) ·
[DuckDB with Sirius](https://duckdb.org/docs/2.0/core_extensions/sirius)
