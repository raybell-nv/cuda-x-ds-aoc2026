# /// script
# requires-python = ">=3.12"
# dependencies = [
#   "numpy>=2,<3",
#   "cupy-cuda13x[ctk]>=14.0.1",
#   "cudf-cu13==26.12.*",
# ]
# ///
"""Day 1, Part 2 on Ampere or newer. The fast path targets small, 10-bit IDs."""

import argparse
import json
from collections import Counter
from math import prod
from pathlib import Path
from statistics import median
from time import perf_counter_ns

import cupy as cp
import numpy as np

# Each of the 1,024 threads owns one bin. Rank by (frequency, ID), with
# absent IDs sorted last. The fourth key lets us detect a tie at the cut.
RAREST = cp.RawKernel(
    r"""
extern "C" __global__ void rarest(const unsigned short *ids, int n, unsigned *out) {
    __shared__ unsigned counts[1024];
    __shared__ unsigned shortlist[4][32];
    __shared__ unsigned invalid;
    const int id = threadIdx.x, lane = id % 32, warp = id / 32;
    if (id == 0) invalid = 0;
    counts[id] = 0;
    __syncthreads();
    for (int i = id; i < n; i += 1024) {
        const unsigned bin = ids[i];
        if (bin < 1024) atomicAdd(&counts[bin], 1u);
        else atomicExch(&invalid, 1u);
    }
    __syncthreads();

    unsigned key = counts[id] ? (counts[id] << 10) | id : ~0u;
    #pragma unroll
    for (int rank = 0; rank < 4; ++rank) {
        unsigned best = __reduce_min_sync(0xffffffffu, key);
        if (lane == 0) shortlist[rank][warp] = best;
        if (key == best) key = ~0u;
    }
    __syncthreads();

    // Merge the 32 sorted shortlists. Only the winning lane advances.
    if (warp == 0) {
        int cursor = 0;
        unsigned product = 1, third = 0, result = 0;
        #pragma unroll
        for (int rank = 0; rank < 4; ++rank) {
            unsigned head = shortlist[cursor][lane];
            unsigned best = __reduce_min_sync(0xffffffffu, head);
            cursor += (head == best);
            if (rank < 3) product *= (best & 1023u);
            if (lane == rank + 1) result = best;
            if (rank == 2) third = best;
            if (rank == 3 && (best >> 10) == (third >> 10)) product = ~0u;
        }
        // 1023^3 fits in 32 bits. Write the product and keys together.
        if (lane == 0) result = (invalid || third == ~0u) ? ~0u : product;
        if (lane < 5) out[lane] = result;
    }
}
""",
    "rarest",
)


def mapped_array(size, dtype):
    """Return NumPy and CUDA views of one pinned host allocation."""
    nbytes = size * np.dtype(dtype).itemsize
    buf = cp.cuda.alloc_pinned_memory(nbytes)
    ptr = cp.cuda.runtime.pointerGetAttributes(buf.ptr).devicePointer
    if not ptr:
        raise RuntimeError("The current GPU cannot map pinned host memory.")
    mem = cp.cuda.UnownedMemory(ptr, nbytes, buf, device_id=cp.cuda.Device().id)
    gpu = cp.ndarray((size,), dtype=dtype, memptr=cp.cuda.MemoryPointer(mem, 0))
    return np.frombuffer(buf, dtype=dtype, count=size), gpu


class FastSolver:
    """Reuse one captured launch and fixed buffers for inputs of the same length."""

    def __init__(self, size):
        if not 3 <= size < (1 << 22) - 1:
            raise ValueError("Expected 3 to 4,194,302 IDs for the packed counter.")
        self.host, self.ids = mapped_array(size, np.uint16)
        self.result, self.out = mapped_array(5, np.uint32)
        self.stream = cp.cuda.Stream(non_blocking=True)
        RAREST.compile()
        with self.stream:
            self.stream.begin_capture()
            RAREST((1,), (1024,), (self.ids, np.int32(size), self.out))
            self.graph = self.stream.end_capture()

    def solve(self, ids):
        if ids.shape != self.host.shape or ids.dtype != np.uint16:
            raise ValueError("Expected a matching uint16 array.")
        self.host[:] = ids
        self.graph.launch(self.stream)
        self.stream.synchronize()
        answer = self.result.item(0)
        if answer == 0xFFFFFFFF:
            raise ValueError("Need IDs in 0..1023 and an unambiguous bottom three.")
        return answer

    def rarest(self):
        """Return (ID, count) pairs from the most recent successful launch."""
        return [(k & 1023, k >> 10) for k in self.result[1:4].tolist()]


def histogram(ids, xp):
    counts = xp.bincount(xp.asarray(ids))
    # A zero count means the ID is missing, not that it wins.
    ranks = xp.where(counts == 0, ids.size + 1, counts)
    return xp.argpartition(ranks, 2)[:3].tolist()


def benchmark(ids, solver, repeats):
    import cudf

    expected = sorted(
        Counter(ids.tolist()).items(), key=lambda item: (item[1], item[0])
    )
    solver.solve(ids)
    if solver.rarest() != expected[:3]:
        raise AssertionError("GPU IDs or frequencies differ from Counter")
    winners = sorted(k for k, _ in expected[:3])
    answer = prod(winners)

    def with_product(keys):
        return prod(keys), keys

    methods = {
        "numpy": lambda: with_product(histogram(ids, np)),
        "fused": lambda: (solver.solve(ids), None),
        "cudf": lambda: with_product(
            cudf.Series(ids).value_counts().index[-3:].to_numpy().tolist()
        ),
        "cupy": lambda: with_product(histogram(ids, cp)),
    }
    # Timings start with the same host array and finish with a Python answer.
    # Device-to-host reads block, and the captured graph explicitly synchronizes.
    samples = {name: [] for name in methods}
    for name, method in methods.items():
        for trial in range(repeats + 5):
            start = perf_counter_ns()
            value, keys = method()
            elapsed = perf_counter_ns() - start
            if keys is None:
                keys = [k for k, _ in solver.rarest()]
            if value != answer or sorted(keys) != winners:
                raise AssertionError(f"{name} returned {keys}, {value}")
            if trial >= 5:
                samples[name].append(elapsed)
    times = {name: median(t) / 1000 for name, t in samples.items()}
    for name, us in times.items():
        print(f"{name:8} {us:10.3f} µs")
    return {
        "gpu": cp.cuda.runtime.getDeviceProperties(cp.cuda.Device().id)[
            "name"
        ].decode(),
        "numpy": np.__version__,
        "cudf": cudf.__version__,
        "cupy": cp.__version__,
        "rows": ids.size,
        "answer": answer,
        "rarest": expected[:3],
        "repeats": repeats,
        "median_us": times,
        "samples_ns": samples,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="One ID per line or a .u16 file")
    parser.add_argument("--benchmark", action="store_true")
    parser.add_argument("--repeats", type=int, default=101)
    parser.add_argument("--output", type=Path, help="Save benchmark results as JSON")
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats must be positive")
    if args.input.suffix == ".u16":
        ids = np.frombuffer(args.input.read_bytes(), dtype="<u2")
    else:
        values = np.loadtxt(args.input, dtype=np.int64, ndmin=2)
        if values.shape[1] != 1 or np.any((values < 0) | (values > 1023)):
            parser.error("Expected one ID in 0..1023 per line")
        ids = values[:, 0].astype(np.uint16)
    solver = FastSolver(ids.size)
    answer = solver.solve(ids)
    print(f"Part 2: {answer}  (ID, count): {solver.rarest()}")
    if args.benchmark or args.output:
        report = benchmark(ids, solver, args.repeats)
        if args.output:
            args.output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
