# December 21 prepared-input L4 tuning

Nine Brev L4 instances ran one puzzle day each: Days 1, 2, 5, 6, 7, 8, 10, 11 and 12. These days had at least one CPU win in the saved original-input results. The source baseline was `f39595d`.

**Seven days have a GPU path at least 10% faster than its previous resident path:** Days 1, 2, 5, 8, 10, 11 and 12. This is a GPU implementation improvement, not a claim that all seven beat the CPU. **Only the prepared Day 12 route solve beats the competitive CPU control.** Days 6 and 7 have no convincing improvement.

The accepted paths use CuPy CUDA graphs, reusable buffers and mapped pinned host output. Several compile hand-written CUDA through `cupy.RawKernel`; they are not library-call-only results. Existing solvers remain available unchanged, and the prepared paths run through `prepared_gpu.py`.

## Original inputs

All times below are microseconds. Each host-answer median contains 31 samples after five warmups. Previous and candidate GPU paths alternate order with the CPU. The CPU column uses the faster of that interleaved CPU median and a separate warmed, contiguous CPU run; both sample sets are saved. This avoids claiming a GPU win caused by a cold CPU between long GPU operations.

| Day | Part | CPU control | Previous GPU | Selected GPU | GPU gain | CPU / selected GPU | Decision |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 1 | 1 | 12.344 | 5646.915 | 18.074 | 312.43x | 0.68x | Use candidate |
| 2 | 1 | 3.939 | 11.868 | 11.868 | 1.00x | 0.33x | Keep previous |
| 2 | 2 | 1.683 | 20.311 | 14.329 | 1.42x | 0.12x | Use candidate |
| 5 | 1 | 2.572 | 21.912 | 15.438 | 1.42x | 0.17x | Use candidate |
| 6 | 1 | 4.295 | 28.774 | 28.774 | 1.00x | 0.15x | Keep previous |
| 6 | 2 | 12.263 | 31.379 | 31.379 | 1.00x | 0.39x | Keep previous |
| 7 | 1 | 3.801 | 36.200 | 36.200 | 1.00x | 0.10x | Keep previous |
| 7 | 2 | 13.231 | 86.862 | 86.862 | 1.00x | 0.15x | Keep previous |
| 8 | 1 | 3.368 | 20.423 | 12.623 | 1.62x | 0.27x | Use candidate |
| 8 | 2 | 4.124 | 20.491 | 13.308 | 1.54x | 0.31x | Use candidate |
| 10 | 1 | 67.876 | 299.274 | 161.926 | 1.85x | 0.42x | Use candidate |
| 11 | 1 | 2.264 | 44.227 | 18.676 | 2.37x | 0.12x | Use candidate |
| 11 | 2 | 28.458 | 115.346 | 77.414 | 1.49x | 0.37x | Use candidate |
| 12 | 1 | 57.500 | 60.872 | 31.425 | 1.94x | 1.83x | Use candidate |

**Day 1 baseline:** the previous method in this run is cuDF `value_counts()`, not the fastest old CuPy path. The new fused histogram also improves substantially on the saved CuPy resident result (1,084 microseconds), but that older measurement is from another session and is not an exact speedup comparison. The new histogram specializes to fewer than 2^22 IDs in the range 0..1023; it counts fresh IDs on every replay.

**Day 12 scope:** both CPU and GPU start from prepared route tables. Parsing the maze, floor searches, route discovery and validation are outside these timers. The result is not a measured speedup of the complete maze-to-answer pipeline.

## What is prepared, and what stays timed

- Setup uploads input arrays, builds adjacency or move tables, allocates buffers, compiles kernels and captures graphs. Per-case setup and per-candidate capture times are saved in the JSON reports; cold setup can include CPU JIT compilation. GPU setup has to be amortized over reuse.
- Every graph replay computes a fresh answer. Histogram counts, equation elimination, instruction execution, searches and route sums stay inside the solve. The changed-input tests verify that graph replay does not cache answers.
- Wall time includes graph submission, stream synchronization, access to every returned answer and required host alignment or string decoding. Mapped outputs write the answer over PCIe and eliminate a separate device-to-host copy node; that write remains timed.
- CUDA event measurements are separate. They cover 100 graph launches submitted from Python and can include submission gaps. Mapped variants also write host memory. They must not be presented as host-answer latency.
- Day 6 gives both CPU and GPU prebuilt adjacency. Day 12 gives both prebuilt routes. Other CPU controls use their corresponding parsed input. No CPU answer is embedded in a graph.

## Accepted changes

- Day 1 counts the small ID domain in shared memory and selects three IDs in the same kernel.
- Day 2 Part 2 uses one warp to reduce the ranks and writes the scalar to mapped memory. Part 1 gains were too small to retain.
- Day 5 combines the keypad hash-table sums before one mapped output write. The CuPy library alternative now enumerates into fixed buffers and uses a fixed sorting network; it is correct but slower than the custom kernel.
- Day 8 retains exact integer correction around the square-root estimate and returns letters directly to mapped memory.
- Day 10 loads each room into shared memory and runs a warp-sized BFS before summing robot distances.
- Day 11 captures the existing instruction and event kernels and uses mapped scalar output.
- Day 12 captures the route kernel and writes its result directly to mapped memory. A captured CuPy gather/sum alternative was also measured.

## Rejected experiments and limits

More threads did not materially improve Day 7. Serial queues in GPU global/shared memory were slower on Days 7 and 10; those samples remain in the reports. Day 6 changes stayed below the 10% threshold. The unmodified solvers are retained for these paths.

Day 1 dynamic array graph capture segfaulted when ending capture; that experiment was removed. Day 5 CuPy concatenation tried to upload pointer metadata during capture; fixed preallocated slices removed that error. An initial Day 6 projection launch used too few warps; those results were discarded and replaced with correct 192-thread launches. Every final candidate in the saved reports passes answer checks.

cuDF is measured as the Day 1 baseline. [Earlier cuVS experiments](vroom.md#cuvs-experiments) measured selection alone at about 219 microseconds for a million resident counts; that does not replace counting IDs. [Earlier cuOpt experiments](vroom.md#cuopt-formulation) concern Day 10 Part 2, which already beat the CPU in the saved results, and were resolved in CPU presolve. Neither is represented here as a new GPU speedup.

## Reproduce

```sh
uv run prepared_gpu.py --day 12 --output results/prepared/day12.json
uv run prepared_gpu.py --self-test
```

Use CUDA 13 Linux with an L4. Dependencies are declared inline. The report runner checks each returned result against the CPU after timing. `Plan` and `MappedCall` can also be reused directly for other fixed-shape workloads.

Five GPU tests passed: fresh-input replay, mapped waypoint reductions across warp boundaries, histogram tie handling and changed IDs, randomized room distances, and randomized equation systems. Every final puzzle candidate also passed repeated answer checks. Ruff and `git diff --check` were run locally.

## Instances and cost

The nine `aoc26-tune-dayNN` instances use `g2-standard-4:nvidia-l4:1`: one 24 GB L4, four Xeon vCPUs and 16 GiB RAM each. Quoted compute is $0.845421/hour each, or **$7.608789/hour combined**, plus storage. All nine were verified RUNNING and are left running at the user's explicit request; no disks were deleted. See [session metadata](results/prepared/session.json).
