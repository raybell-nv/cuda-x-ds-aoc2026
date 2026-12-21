# How much larger does the puzzle need to be?

On an L4, Day 6 Part 1 first stayed ahead at **81 × 81** including upload, up from the original 41 × 41. That is nearly four times as many cells. Day 10 Part 1 benefited most from the new upload path. The first sustained win moved from 256 to **64 synthetic regions**.

These are the first tested sizes that won for all three runs and every larger tested size. A dash means the method was not measured. “None” means no sustained win through the maximum. The GPU methods include custom CUDA kernels compiled through CuPy. The [library-only crossover table](README.md#where-cuda-x-libraries-take-over) uses a different set of methods.

| Day and part | Unit | Previous resident | Resident | Standard upload | New captured upload | Largest |
|---|---|---:|---:|---:|---:|---:|
| 1.1 | IDs | None | 1,993 | None | — | 64,000 |
| 2.1 | instructions | — | 256,000 | None | — | 1,000,000 |
| 2.2 | instructions | — | None | None | — | 1,000,000 |
| 6.1 | grid side | — | — | 81 | — | 321 |
| 6.2 | grid side | — | — | 113 | — | 321 |
| 8.1 | letters | 16,384 | 8,192 | 16,384 | 8,192 | 262,144 |
| 8.2 | letters | 8,192 | 4,096 | 8,192 | 8,192 | 262,144 |

Day 1’s original-input win is sensitive to timing. The resident median was 11.57 µs against 12.73 µs for NumPy. The [earlier run](prepared.md) favored NumPy. Upload took 31.40 µs here. Day 1 extends the original sample by resampling IDs while avoiding ambiguous top-three sets. Day 2 appends random colors. Day 6 uses shuffled synthetic grids above side 41 and rebuilds adjacency on both processors. Day 8 increases the requested output length at fixed starting positions.

## Batches of independent work

| Day and part | Unit | Previous resident | Resident | Standard upload | New captured upload | Largest |
|---|---|---:|---:|---:|---:|---:|
| 5.1 | keypads | — | 16 | 24 | — | 256 |
| 7.1 | systems | — | 10 | 16 | — | 256 |
| 7.2 | systems | — | 4 | 5 | — | 256 |
| 10.1 | regions | 96 | 24 | 256 | 64 | 1,024 |
| 11.1 | programs | 256 | 64 | None | None | 1,024 |
| 11.2 | programs | 16 | 8 | 16 | 10 | 1,024 |
| 12 | route tables | 1 | 1 | 2 | 1 | 256 |

These use the repository’s synthetic generators. Each Day 10 region has three small rooms. Day 11 programs have 64 instructions. Day 12 starts from route tables and excludes maze preparation. These batch sizes do not measure growth of one original puzzle.

## What changed

The new upload path copies parsed arrays into reusable pinned buffers and replays one CUDA graph for upload and computation. The kernel writes directly to mapped host memory. At 64 regions on Day 10, this took 60.84 µs versus 120.84 µs with the standard solver and 72.04 µs on CPU. The new path also uses the shared-memory room search. At ten programs on Day 11 Part 2, the same comparison was 41.06, 59.98 and 45.24 µs. These gains include both kernel and transfer changes.

Resident methods skip upload. Standard upload uses the existing solver except on Day 1, which uploads into the fused histogram solver. Previous resident uses the existing CuPy solver. Days 2, 5 and 7 use existing kernels for both modes. Every timing includes returning the result. Allocation, graph capture, compilation, input generation and parsing are outside warm solve timings.

Run `uv run nearby.py 10` on a four-vCPU L4 host to write `near.json`. See [runner](nearby.py) and [raw nanosecond samples](results/nearby/). Each method runs in a fixed block with three warmups and 21 measured solves checked against the CPU. The CPU control uses the faster serial or parallel median where both are provided. Each size runs with seeds 2026–2028. Fixed inputs repeat unchanged. Reported times are medians of run medians. Small margins can move between sweeps. Day 11 Part 2 crossed at six resident programs in the exploratory run and eight in the final run.
