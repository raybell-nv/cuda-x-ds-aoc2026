# December 20 L4 tuning

All twelve puzzle days were audited. Accepted GPU library changes improved
at least one measured path on **nine days**; Days 1, 6 and 7 had no convincing
improvement. The largest puzzle-input gain was **4.15× on Day 11 Part 1**.
Day 12's largest batch improved by **2.46×**. These compare the previous and
changed GPU implementations; they are not speedups over the CPU.

Six Brev `g2-standard-4:nvidia-l4:1` instances ran independent experiments
across two rounds, with four usable instances in parallel in the broader round.
Each had an NVIDIA L4, four Intel Xeon vCPUs and 16 GiB host RAM, with driver
580.196.07. The catalog quoted $0.845421/hour each, plus storage. The source
baseline was commit `99a864066f66b4dfa2557ad5470ab6bc8d215399`.

## All twelve days

| Day | Accepted change or outcome | Puzzle-input gain | Scaled result |
| --- | --- | --- | --- |
| 1 | Kept original implementation; selection alternatives gave no new convincing win | unchanged | Histogram plus cuVS was slower than cuDF plus cuVS |
| 2 | Fuse small reductions; retain CuPy's original reductions above 4,096 elements | 1.28× / 1.19× | 100 million elements essentially unchanged |
| 3 | Fuse corner expressions; retain original large-grid Part 2 reductions | 1.74× / 1.71× | Part 1: 1.74× at side 256, 1.23× at side 1,024 |
| 4 | Fuse group keys; optional known-color query filtering | Part 1: 1.05× | Five-million-symbol cuDF query: 1.58× |
| 5 | Fuse arithmetic and per-digit display updates | 1.13× / 1.09× | 256 keypads: 1.11× / 1.06× |
| 6 | Kept original cuGraph construction; rejected CSR conversion | unchanged | CSR did not improve the tested grids |
| 7 | Kept original wavefront implementation; rejected marginal pivot fusion | unchanged | Gains and losses stayed within a few percent |
| 8 | Fuse exact block arithmetic and prefix offsets | 1.23× / 1.19× | 4.19 million letters: 1.42× / 1.81× |
| 9 | Fuse neighbor masks | 1.30× / 1.07× | Side 1,536: 1.15× / 1.03× |
| 10 | Check BFS convergence every four layers | Part 1: 1.39×; Part 2 essentially unchanged | 1,024 regions, Part 1: 1.15× |
| 11 | Fuse conditional steps and event updates | 4.15× / 1.50× | 32,768 programs: 1.39× / 1.14× |
| 12 | Compute flattened route indices once and reuse them across levels | 1.32× | 32,768 route tables: 2.46× |

Two gains separated by `/` refer to Parts 1 and 2. Small differences below
10% deserve further repetition. The Day 4 query and puzzle solver are different
paths. No comparison hides CPU upload conversion or preprocessing in a timer
that claims to include it. The unchanged Day 6 comparison also illustrates
normal run-to-run noise between identical implementations.

Broader raw reports:
[accepted Days 2 and 3](results/vroom/instance-1/sweep-02-03-accepted.json),
[Day 12 and initial reduction experiments](results/vroom/instance-1/sweep-01-02-03-12.json),
[Days 4 and 5](results/vroom/sweep-1/sweep.json),
[Days 6 and 7](results/vroom/sweep-2/sweep.json),
[Day 8 and initial Day 10 experiment](results/vroom/sweep-3/sweep.json),
[accepted Day 10](results/vroom/sweep-3/day10-final.json), and
[rejected Day 6 CSR experiment](results/vroom/sweep-2/day06-csr.json).

The initial Day 2 fused reductions were roughly four times slower at 100 million
elements. The accepted code uses them only on small inputs, where launch cost
dominates; larger inputs retain CuPy's optimized reduction path. Day 3 Part 2
similarly uses fusion only through grid side 160. The first Day 10 candidate
executed a fixed upper bound of layers and regressed on the puzzle input; the
accepted version checks for convergence every four layers instead.

## CuPy library solvers

| Solver and input | Previous (ms) | Changed (ms) | Speedup |
| --- | ---: | ---: | ---: |
| Day 9 Part 1, puzzle | 7.007 | 5.396 | 1.30× |
| Day 9 Part 2, puzzle | 32.684 | 30.514 | 1.07× |
| Day 11 Part 1, puzzle | 20.752 | 5.005 | 4.15× |
| Day 11 Part 2, puzzle | 26.179 | 17.436 | 1.50× |
| Day 11 Part 1, 32,768 programs | 22.773 | 16.426 | 1.39× |
| Day 11 Part 2, 32,768 programs | 28.108 | 24.737 | 1.14× |

`cupy.fuse` combines whole-array expressions without introducing hand-written
CUDA. Day 9 combines the neighbor masks in each propagation sweep. Day 11
combines each conditional arithmetic step and the event transforms used to
count matching integer inputs. Connected-component labeling still dominates
Day 9 Part 2.

Each comparison alternated the previous and changed solver on the same L4,
after three warm-ups, with 21 timed samples per method. Timings include host
input upload and answer download; construction and compilation are excluded.
Every answer is checked against the CPU reference after timing. RMM uses a
device pool, and CuPy retains its own pool. These changes are used by the
existing `cupy_lib` and `cupy_columns` benchmark methods.

Raw reports: [Day 9](results/vroom/instance-2/day09-fusion.json) and
[Day 11, both parts](results/vroom/instance-2/day11-both-parts.json).
The earlier [Part 1-only run](results/vroom/instance-2/day11-fusion.json)
is retained as a separate measurement.

## cuDF barcode query

`barcode_query.dataframe(read, known_only=True)` removes unknown colors before
the join. Every period still appears for barcodes with a known color. Barcodes
with no known colors contribute period 1 and are restored to the final sum.
The default preserves the dense query because filtering can add overhead on
small GPU inputs.

| Input | cuDF previous → changed | Speedup | pandas previous → changed | Speedup |
| --- | ---: | ---: | ---: | ---: |
| Puzzle, 20,000 symbols | 21.240 → 21.522 ms | 0.99× | 55.221 → 34.088 ms | 1.62× |
| 500,000 symbols | 26.016 → 23.742 ms | 1.10× | 1,011.476 → 458.186 ms | 2.21× |
| 2 million symbols | 42.922 → 28.819 ms | 1.49× | 4,673.223 → 1,725.081 ms | 2.71× |
| 5 million symbols | 88.540 → 55.993 ms | 1.58× | 12,118.981 → 5,459.585 ms | 2.22× |

Both libraries read the same uncompressed Parquet files and perform the same
query rewrite. Timings include reading, computation and returning the scalar;
file caches may be warm. Three warm-ups precede 11 GPU samples or five CPU
samples, with the two query versions alternating order. The synthetic data's
known-color fraction is recorded in each row; results depend on that fraction.

[Final samples](results/vroom/instance-1/cudf-known-colors-final.json) and
[earlier variant](results/vroom/instance-1/cudf-known-colors.json). The earlier
variant still performed redundant `where` operations after filtering; the
final version omits them.

## cuOpt formulation

The optional `--pairwise` model follows synchronized pairs of robots, sharing
one binary direction choice at each time step. It strengthens the continuous
relaxation while preserving the command sequences accepted by the original
individual-flow model. It constructs pair transitions and shortest-distance
bounds on the CPU. Model construction is included in the reported totals.

On the first public region, the original model hit its 60-second limit at
20 commands without proving infeasibility. The pair model proved infeasibility
in **451 ms including model creation on its first call**. In seven warm
repetitions, the pair model proved the 20-command case in a median **52.5 ms**
and found a valid 21-command sequence in **65.3 ms**, including model creation.
Every feasible sequence was replayed against the maze.

The repeated individual model completed the 21-command case in three of seven
trials and hit a five-second limit in four. Time limits are inconclusive;
they are not recorded as infeasibility or converted to an exact speedup.
The pair models were resolved by **CPU presolve**. This is a cuOpt modeling
improvement, not evidence of faster GPU execution, and only this small public
region has been benchmarked with cuOpt.

cuOpt remains in its own 26.10 environment because its dependency versions
differ from the 26.12 cuDF/cuVS environment. See the
[individual](results/vroom/instance-3/cuopt-individual.json),
[pair](results/vroom/instance-3/cuopt-pairs.json), and
[repeated](results/vroom/instance-3/cuopt-repeated.json) reports.

## cuVS experiments

For one million resident counts, the existing cuVS selector remained the best
tested GPU method: **219.4 µs**, versus **793.1 µs** for the negated-count
CuPy selection. Counting ten million resident IDs and selecting the leaders
took **17.48 ms** with cuDF plus cuVS. Replacing cuDF counting with
`cupy.bincount` took **19.33 ms**, so it was not adopted.
Changing Day 1's default counting path to unsorted counts plus `nlargest(3)`
gave only a 2% gain on the large trial and a 3% loss on the puzzle input;
the original default was retained.

CUDA graph capture around the cuVS C selector failed with
`cudaErrorStreamCaptureInvalidated` in RMM's
`stream_ordered_memory_resource.hpp:460` using `PoolMemoryResource`.
That path was not adopted. This observation applies to the tested C API and
allocator configuration, not all cuVS operations or allocators.

[Selection samples](results/vroom/instance-2/selection-probe.json).

## Reproduce

On a compatible CUDA 13 Linux host, keep a checkout of the baseline commit
alongside the changed checkout. The scripts declare their dependencies inline
for `uv`; the cuOpt runner uses a separate environment automatically.

```sh
uv run vroom.py --baseline /path/to/baseline --day 9 --output /tmp/day09.json
uv run vroom.py --baseline /path/to/baseline --day 11 --output /tmp/day11.json
uv run vroom_sweep.py --baseline /path/to/baseline --days 1 2 3 4 5 6 7 8 10 12 --output /tmp/sweep.json
uv run vroom_queries.py --output /tmp/queries.json
uv run vroom_selection.py --output /tmp/selection.json
uv run day10_cuopt.py --time-limit 60 --output /tmp/cuopt-individual.json
uv run day10_cuopt.py --pairwise --time-limit 60 --output /tmp/cuopt-pairs.json
uv run vroom_cuopt.py --output /tmp/cuopt-repeated.json
```

The GPU correctness checks are enabled with `DAY02_TEST_GPU=1` through
`DAY12_TEST_GPU=1` and `BARCODE_TEST_GPU=1` in the CUDA-X environment.
The pair-flow formulation is also tested with SciPy MILP against exhaustive
command enumeration, including turns, blocked moves and impossible cases.

Final validation: **all 163 tests passed with every available GPU test enabled,
with no skips**, in 130.3 seconds on the final L4. See the
[full validation log](results/vroom/all-gpu-validation.log). Ruff checks and
`git diff --check` also passed. The earlier CPU-only run passed 163 tests with
36 optional/GPU skips.

All six instances were verified **STOPPED** after the experiments. Their disks
were retained as authorized and can continue to incur storage charges.
[Session provenance](results/vroom/session.json).
