# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["numpy==2.4.6", "numba==0.64.0"]
# ///
"""Read a slice of the growing string. Run benchmarks.py --day 8 for CUDA."""

import argparse
import json
import platform
import random
import re
from importlib.metadata import version
from math import isqrt, sqrt
from pathlib import Path
from statistics import median
from time import perf_counter_ns

import numba
import numpy as np
from numba import njit, prange

SHIFT = 100_000_000_000_000
EXAMPLE = ("abcde", 60, 8)
DEFAULT_SIZES = (128, 1024, 8192, 65536, 524288, 4194304, 33554432)
WARMUPS = 3


def parse(text):
    fields = re.fullmatch(
        r"Seed: ([A-Za-z]{2,})\r?\nPassword start: ([0-9]+)\r?\nPassword length: ([0-9]+)",
        text.strip(),
    )
    if not fields:
        raise ValueError("Expected a seed of at least two letters, start and length")
    seed, start, length = fields.groups()
    start, length = int(start), int(length)
    if start < 1 or length < 1:
        raise ValueError("Start and length must both be positive")
    return seed, start, length


def python_solve(seed, start, length):
    """Follow each letter separately with an exact integer square root."""
    out = []
    for p in range(start - 1, start - 1 + length):
        while p >= len(seed):
            q = p - len(seed)
            n = (1 + isqrt(8 * q + 1)) // 2
            p = 2 * n - 2 - (q - n * (n - 1) // 2)
        out.append(seed[p])
    return "".join(out)


def forward_check(seed, start, length):
    """Independent oracle: build enough source text to copy the final slices."""
    end = start - 1 + length
    if end <= len(seed):
        return seed[start - 1 : end]
    # Binary search for the last block without using the solver's inverse.
    lo, hi = 1, 1
    while len(seed) + hi * (hi + 1) // 2 < end:
        hi *= 2
    while lo < hi:
        mid = (lo + hi) // 2
        if len(seed) + mid * (mid + 1) // 2 < end:
            lo = mid + 1
        else:
            hi = mid
    if 2 * hi > 32_000_000:
        return python_solve(seed, start, length)
    prefix = bytearray(seed.encode("ascii"))
    step = 0
    while len(prefix) < 2 * hi - 1:
        step += 1
        prefix.extend(prefix[step - 1 : 2 * step - 1][::-1])
    # Read whole or partial blocks from the end back to the start.
    parts = []
    while end > len(prefix) and end >= start:
        begin = len(seed) + hi * (hi - 1) // 2 + 1
        left = max(start, begin)
        parts.append(
            prefix[2 * hi - 2 - (end - begin) : 2 * hi - 1 - (left - begin)][::-1]
        )
        end = begin - 1
        hi -= 1
    if end >= start:
        parts.append(prefix[start - 1 : end])
    return b"".join(reversed(parts)).decode("ascii")


@njit(inline="always")
def locate(q):
    """Block and offset of the zero-based q-th letter after the seed."""
    n = int(sqrt(2.0 * q + 0.25) + 0.5)
    # The estimate can round across a block boundary above 2**53.
    # Halve the even factor first to avoid overflow for signed 64-bit indices.
    before = (n // 2) * (n - 1) if n % 2 == 0 else n * ((n - 1) // 2)
    offset = q - before
    if offset < 0:
        n -= 1
        offset += n
    elif offset >= n:
        offset -= n
        n += 1
    return n, offset


@njit(parallel=True)
def trace_parallel(seed, start, length):
    result = np.empty(length, np.uint8)
    for j in prange(length):
        p = start - 1 + np.int64(j)
        while p >= len(seed):
            n, offset = locate(p - len(seed))
            p = 2 * n - 2 - offset
        result[j] = seed[p]
    return result


@njit
def read_runs(seed, start, length):
    """Trace contiguous runs together. Each descent reverses their direction."""
    base = len(seed)
    prefix = np.frombuffer(seed, np.uint8)
    # On a long read, cache a short literal prefix and copy runs from it.
    # Stop partway through the last step if it would exceed the cache limit.
    limit = min(16384, length // 4)
    if limit > base and length >= 128:
        last, _ = locate(start - 1 + length - 1 - base)
        limit = min(limit, 2 * last - 1)
        if limit > base:
            prefix = np.empty(limit, np.uint8)
            for j in range(base):
                prefix[j] = seed[j]
            used = base
            n = 1
            while used < limit:
                take = min(n, limit - used)
                for j in range(take):
                    prefix[used + j] = prefix[2 * n - 2 - j]
                used += take
                n += 1

    result = np.empty(length, np.uint8)
    done = 0
    while done < length:
        p = start - 1 + done
        forward = True
        take = length - done
        while p >= len(prefix):
            n, offset = locate(p - base)
            take = min(take, n - offset if forward else offset + 1)
            p = 2 * n - 2 - offset
            forward = not forward
        if forward:
            take = min(take, len(prefix) - p)
            for j in range(take):
                result[done + j] = prefix[p + j]
        else:
            take = min(take, p + 1)
            for j in range(take):
                result[done + j] = prefix[p - j]
        done += take
    return result


def cpu_solve(seed, start, length, *, parallel=False):
    raw = seed.encode("ascii")
    if parallel:
        out = trace_parallel(np.frombuffer(raw, np.uint8), start, length)
    else:
        out = read_runs(raw, start, length)
    return str(out, "ascii")


CUDA = r"""
// The packet holds a zero-based start followed by the seed bytes.
__device__ int seed_index(const unsigned char *packet, int base, int i) {
    using U = unsigned long long;
    U p = *reinterpret_cast<const U *>(packet) + i;
    while (p >= base) {
        U q = p - base;
        U n = (U)(sqrt(2.0 * (double)q + 0.25) + 0.5);
        // n <= 2^32 over the signed 64-bit input domain. n*(n-1) fits in U.
        U before = n*(n-1)/2;
        if (q < before) {
            --n;
            before -= n;
        } else if (q-before >= n) {
            before += n;
            ++n;
        }
        p = 2*n-2 - (q-before);
    }
    return (int)p;
}

extern "C" __global__
void read_letters(const unsigned char *packet, int base, int length, unsigned char *out) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < length) out[i] = packet[8 + seed_index(packet,base,i)];
}
"""


class GpuSolver:
    """One thread per output letter. Reuse allocations for a given shape."""

    def __init__(self, seed, start, length):
        import cupy as cp
        import cupyx

        self.packet = cupyx.empty_pinned(8 + len(seed), dtype=np.uint8)
        self.position = self.packet[:8].view(np.int64)
        self.seed = memoryview(self.packet)[8:]
        self.stage(seed, start)
        self.result = cupyx.empty_pinned(length, dtype=np.uint8)
        self.stream = cp.cuda.Stream(non_blocking=True)
        self.kernel = cp.RawKernel(CUDA, "read_letters")
        rt = cp.cuda.runtime
        with self.stream:
            self.input = cp.empty(self.packet.shape, dtype=cp.uint8)
            self.output = cp.empty(length, dtype=cp.uint8)

            def launch(upload):
                if upload:
                    rt.memcpyAsync(
                        self.input.data.ptr,
                        self.packet.ctypes.data,
                        self.packet.nbytes,
                        rt.memcpyHostToDevice,
                        self.stream.ptr,
                    )
                self.kernel(
                    ((length + 127) // 128,),
                    (128,),
                    (self.input, np.int32(len(seed)), np.int32(length), self.output),
                )
                rt.memcpyAsync(
                    self.result.ctypes.data,
                    self.output.data.ptr,
                    length,
                    rt.memcpyDeviceToHost,
                    self.stream.ptr,
                )

            launch(True)
            self.stream.synchronize()
            self.graphs = {}
            for upload in (False, True):
                self.stream.begin_capture()
                launch(upload)
                self.graphs[upload] = self.stream.end_capture()

    def stage(self, seed, start):
        if len(seed) != len(self.seed) or start < 1:
            raise ValueError("Expected the original seed length and a positive start")
        self.position[0] = start - 1
        self.seed[:] = seed.encode("ascii")

    def solve(self, seed=None, start=None):
        if seed is not None:
            self.stage(seed, start)
        self.graphs[seed is not None].launch(self.stream)
        self.stream.synchronize()
        return str(self.result, "ascii")


PREFIX = 1 << 14


def before(xp, n):
    """Letters appended by the first n - 1 steps. n(n - 1) fits in 64 unsigned bits."""
    if xp is not np:
        from gpu_ops import kernels

        return kernels().before(n)
    u = n.astype(xp.uint64)
    return (u * (u - xp.uint64(1)) >> xp.uint64(1)).astype(xp.int64)


def blocks(xp, q):
    """Vectorized locate: one-based block of each zero-based q after the seed."""
    if xp is not np:
        from gpu_ops import kernels

        return kernels().blocks(q)
    n = (xp.sqrt(2.0 * q + 0.25) + 0.5).astype(xp.int64)
    # The estimate can round across a block boundary above 2**53.
    offset = q - before(xp, n)
    return n - (offset < 0) + (offset >= n)


def step_of(base, position):
    return (1 + isqrt(8 * (position - base) + 1)) // 2


def depth(base, top, limit):
    """Bound the descents until every position up to top falls under limit."""
    count = 0
    while top >= limit:
        top = 2 * step_of(base, top) - 2
        count += 1
    return count


def letter_indices(xp, base, start, length):
    """Positions in a literal prefix for every letter, from array operations only.

    A contiguous run of positions inside one block reads a reversed run lower
    down. Split all runs at block boundaries, keeping output order, until every
    run lies inside the prefix. Then rebuild every index from a second
    difference with two scans.
    """
    limit = max(base, min(PREFIX, start - 1 + length))
    # Runs in output order: lowest position, length and reading direction.
    lo, size, step = (xp.array([v], dtype=xp.int64) for v in (start - 1, length, 1))
    # The prefix counts as the step before the one that crosses limit.
    prefix = step_of(base, limit) - 1
    for _ in range(depth(base, start - 2 + length, limit)):
        hi = lo + size - 1
        ends = xp.concatenate((lo, hi))
        block = xp.where(ends < limit, prefix, blocks(xp, xp.maximum(ends - base, 0)))
        first, last = block[: len(lo)], block[len(lo) :]
        count = last - first + 1
        total = xp.cumsum(count)
        piece = xp.arange(int(total[-1]))
        run = xp.searchsorted(total, piece, side="right")
        rank = piece - (total - count)[run]
        lo, hi, d = lo[run], hi[run], step[run]
        m = xp.where(d > 0, first[run] + rank, last[run] - rank)
        own = m == prefix
        begin = xp.where(own, 0, base + before(xp, m))
        # Offsets of each piece within its block, then the mirrored run.
        a = xp.maximum(lo, xp.where(own, 0, xp.maximum(begin, limit))) - begin
        b = xp.minimum(hi - begin, xp.where(own, limit, m) - 1)
        size = b - a + 1
        lo = xp.where(own, a, 2 * m - 2 - b)
        step = xp.where(own, d, -d)
    # The first difference is the jump into each run, then its direction.
    head = xp.where(step > 0, lo, lo + size - 1)
    tail = head + step * (size - 1)
    out = xp.cumsum(size) - size
    jump = head - xp.concatenate((xp.zeros(1, xp.int64), tail[:-1]))
    second = xp.zeros(length + 1, xp.int32)
    xp.add.at(
        second,
        xp.concatenate((out, out + 1, out + size)),
        xp.concatenate((jump, step - jump, -step)).astype(xp.int32),
    )
    index = xp.cumsum(xp.cumsum(second[:length], dtype=xp.int32), dtype=xp.int32)
    return index, limit


def prefix_letters(xp, seed, limit):
    """Point each prefix position at its source, then double the jumps."""
    base = len(seed)
    q = xp.arange(limit - base)
    n = blocks(xp, q)
    index = xp.concatenate((xp.arange(base), 2 * n - 2 - (q - before(xp, n))))
    for _ in range(depth(base, limit - 1, base).bit_length()):
        index = index[index]
    return xp.asarray(np.frombuffer(seed.encode("ascii"), dtype=np.uint8))[index]


def library_solve(seed, start, length, *, frame=False):
    """Compute indices with CuPy array operations, then gather in CuPy or cuDF."""
    import cupy as cp

    index, limit = letter_indices(cp, len(seed), start, length)
    text = prefix_letters(cp, seed, limit)
    if frame:
        import cudf

        return str(cudf.Series(text).take(index).values.get(), "ascii")
    return str(text[index].get(), "ascii")


def benchmark(seed, start, length, expected, args):
    problem = (seed, start, length)
    methods = {
        "numba_runs": lambda: cpu_solve(*problem),
        "numba_parallel": lambda: cpu_solve(*problem, parallel=True),
    }
    if length <= 8192:
        methods["python"] = lambda: python_solve(*problem)
    if args.gpu:
        solver = GpuSolver(*problem)
        methods.update(
            cupy=lambda: solver.solve(seed, start),
            cupy_resident=solver.solve,
            cupy_lib=lambda: library_solve(*problem),
            cudf=lambda: library_solve(*problem, frame=True),
        )
    samples = {}
    for name, method in methods.items():
        values = []
        for _ in range(WARMUPS + args.repeats):
            begin = perf_counter_ns()
            actual = method()
            elapsed = perf_counter_ns() - begin
            if actual != expected:
                raise AssertionError(
                    f"{name} returned {actual[:32]!r}, expected {expected[:32]!r} at {start}"
                )
            del actual
            values.append(elapsed)
        samples[name] = values[WARMUPS:]
    return {
        "median_us": {k: median(v) / 1000 for k, v in samples.items()},
        "samples_ns": samples,
    }


def environment(gpu):
    cpu = platform.processor() or platform.machine()
    if platform.system() == "Linux":
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                cpu = line.partition(":")[2].strip()
                break
    env = {
        "cpu": cpu,
        "python": platform.python_version(),
        "numpy": np.__version__,
        "numba": numba.__version__,
        "cpu_threads": numba.get_num_threads(),
    }
    if gpu:
        import cupy as cp

        env.update(
            gpu=cp.cuda.runtime.getDeviceProperties(cp.cuda.Device().id)[
                "name"
            ].decode(),
            cupy=cp.__version__,
            cudf=version("cudf-cu13"),
            cuda_driver=cp.cuda.runtime.driverGetVersion(),
            cuda_runtime=cp.cuda.runtime.runtimeGetVersion(),
        )
    return env


def workloads(args):
    yield "example", *EXAMPLE
    if args.input:
        yield "input", *parse(args.input.read_text(encoding="ascii"))
    rng = random.Random(args.seed)
    seed = "".join(rng.sample("abcdefghijklmnopqrstuvwxyz", 8))
    for length in args.sizes:
        yield "synthetic", seed, 1500, length


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path)
    parser.add_argument("--part", type=int, choices=(1, 2))
    parser.add_argument(
        "--sizes",
        nargs="*",
        type=int,
        default=DEFAULT_SIZES,
        help="Synthetic output lengths",
    )
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--repeats", type=int, default=11)
    parser.add_argument("--gpu", action="store_true")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.repeats < 1 or args.seed < 0 or any(n < 1 for n in args.sizes):
        parser.error("Expected positive lengths and repeats and a nonnegative seed")
    report = {
        "environment": environment(args.gpu),
        "seed": args.seed,
        "warmups": WARMUPS,
        "repeats": args.repeats,
        "results": [],
    }
    print(report["environment"], flush=True)
    for case, seed, base, length in workloads(args):
        for part in (args.part,) if args.part else (1, 2):
            start = base + (SHIFT if part == 2 else 0)
            if start + length - 1 > 2**63 - 1 or max(length, len(seed)) > 2**31 - 1:
                parser.error("Need signed 64-bit positions and signed 32-bit lengths")
            if case == "example":
                expected = ("dceacbed", "edebcaac")[part - 1]
            elif length <= 8192:
                expected = python_solve(seed, start, length)
            else:
                expected = forward_check(seed, start, length)
            timing = benchmark(seed, start, length, expected, args)
            row = {
                "case": case,
                "part": part,
                "letters": length,
                "start": start,
                "seed_length": len(seed),
                **timing,
            }
            if case != "synthetic":
                row["answer"] = expected
            times = "  ".join(f"{k}={v:.3f}" for k, v in timing["median_us"].items())
            print(
                f"{case} {length} letters Part {part} {row.get('answer', '')} µs: {times}",
                flush=True,
            )
            report["results"].append(row)
    if args.output:
        args.output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
