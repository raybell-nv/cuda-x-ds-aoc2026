# /// script
# requires-python = ">=3.12"
# dependencies = [
#   "numpy>=2,<3",
#   "pandas>=3,<4",
# ]
# ///
"""Advent of Code 2026, Day 2. Run with --gpu in the Day 1 CUDA environment."""

import argparse
import json
import platform
import random
from pathlib import Path
from statistics import median
from time import perf_counter_ns

import numpy as np
import pandas as pd

from day01 import DEFAULT_SIZES, cpu_model

COLORS = b"roygbv"
EXAMPLES = {
    1: {b"obbvb": 16, b"roygbv": 11, b"vbgyor": 30, b"vvvvvv": 35},
    2: {b"rybryb": 32, b"vrvbvg": 33, b"groovyyoyo": 55, b"roygbv" * 3: 103},
}
LOOKUP = np.full(256, 255, dtype=np.uint8)
LOOKUP[list(COLORS)] = np.arange(6, dtype=np.uint8)


def encode(program):
    ranks = LOOKUP[np.frombuffer(program.strip(), dtype=np.uint8)]
    if not ranks.size or ranks.max() > 5:
        raise ValueError("Expected one nonempty line containing only r, o, y, g, b, v")
    return ranks


def distance(ranks, xp=np):
    """Count crossings of red. Equal colors require another full lap."""
    x = xp.asarray(ranks)
    # Fused reductions remove launches for small arrays; keep CuPy's CUB path
    # for larger inputs, where it is substantially faster than fusion.
    if xp is np or len(x) > 4096:
        wraps = int(xp.count_nonzero(x[1:] <= x[:-1]))
    else:
        from gpu_ops import kernels

        wraps = int(kernels().crossings(x[1:], x[:-1])) if len(x) > 1 else 0
    # The endpoints are available on the host even when x is on the GPU.
    return int(ranks[-1]) + 6 * (wraps + int(ranks[0] == 0))


def series_distance(series):
    previous = series.shift(1, fill_value=0)
    return 6 * int((series <= previous).sum()) + int(series.iloc[-1])


def rearranged_distance(ranks, xp=np):
    """Greedy order is r,v,b,g,y,o. Only the last nonempty group matters."""
    x = xp.asarray(ranks)
    # Unsigned subtraction maps red to 255 and the other colors to 0..4.
    # If all instructions are red, the last step contributes a full lap.
    if xp is np or len(x) > 4096:
        last = min(5, int((x - xp.uint8(1)).min())) + 1
    else:
        from gpu_ops import kernels

        last = min(5, int(kernels().last_color(x))) + 1
    return 6 * (ranks.size - 1) + last


def bytes_distance(program):
    """Part 2 on validated ASCII. Stop searching as soon as a color is found."""
    for step, color in enumerate(b"oygbvr", start=1):
        if color in program:
            return 6 * (len(program) - 1) + step
    raise ValueError("Expected at least one waypoint")


def series_rearranged(series):
    return 6 * (len(series) - 1) + int(series.where(series != 0, 6).min())


def reference(ranks, part):
    """Sum individual forward distances using signed arithmetic, outside timing."""
    if part == 2:
        order = [0, 5, 4, 3, 2, 1]
        counts = np.bincount(ranks, minlength=6)
        ranks = np.repeat(np.array(order, np.uint8), counts[order])
    delta = np.diff(ranks.astype(np.int16), prepend=np.int16(0))
    return int(((delta - 1) % 6 + 1).sum(dtype=np.int64))


class FusedDistance:
    """Replay a CuPy reduction with fixed buffers for a program of a given size."""

    def __init__(self, ranks, part):
        import cupy as cp

        if part == 1:
            # One vote per instruction, then one atomic addition per warp.
            # Read the previous color even at block boundaries.
            self.kernel = cp.RawKernel(
                r"""
                extern "C" __global__ void laps(const unsigned char* x,
                      long long n, unsigned long long* total) {
                    unsigned long long count = 0;
                    long long base = blockIdx.x * blockDim.x + (threadIdx.x & ~31);
                    for (; base < n; base += gridDim.x * blockDim.x) {
                        long long i = base + (threadIdx.x & 31);
                        bool wraps = i < n && x[i+1] <= x[i];
                        count += __popc(__ballot_sync(0xffffffffu, wraps));
                    }
                    if ((threadIdx.x & 31) == 0) {
                        count *= 6;
                        if (!blockIdx.x && !threadIdx.x) count += x[n];
                        atomicAdd(total, count);
                    }
                }
                """,
                "laps",
            )
            blocks = min(1024, (ranks.size + 255) // 256)
        else:
            self.kernel = cp.ReductionKernel(
                "uint8 color",
                "int64 last",
                "(long long)(color == 0 ? 6 : color)",
                "a < b ? a : b",
                "last = a",
                "6",
                "last_waypoint_color",
            )
        self.offset = 0 if part == 1 else 6 * (ranks.size - 1)
        self.host = np.frombuffer(
            cp.cuda.alloc_pinned_memory(ranks.nbytes), np.uint8, count=ranks.size
        )
        self.host[:] = ranks
        self.result = np.frombuffer(
            cp.cuda.alloc_pinned_memory(8), np.int64, count=1
        ).reshape(())
        self.stream = cp.cuda.Stream(non_blocking=True)
        with self.stream:
            # Keep the initial red at index 0 for both paths.
            self.data = cp.zeros(ranks.size + 1, dtype=cp.uint8)
            self.total = cp.empty((), dtype=cp.int64)
            current = self.data[1:]
            runtime = cp.cuda.runtime

            def run(upload):
                # Capture explicit asynchronous copies between fixed addresses.
                # CuPy's ndarray.get() cannot be used during stream capture.
                if upload:
                    runtime.memcpyAsync(
                        current.data.ptr,
                        self.host.ctypes.data,
                        current.nbytes,
                        runtime.memcpyHostToDevice,
                        self.stream.ptr,
                    )
                if part == 1:
                    self.total.fill(0)
                    self.kernel(
                        (blocks,), (256,), (self.data, np.int64(ranks.size), self.total)
                    )
                else:
                    self.kernel(current, out=self.total)
                runtime.memcpyAsync(
                    self.result.ctypes.data,
                    self.total.data.ptr,
                    self.total.nbytes,
                    runtime.memcpyDeviceToHost,
                    self.stream.ptr,
                )

            run(True)  # Compile and initialize CuPy's workspace before capture.
            self.stream.synchronize()
            self.graphs = {}
            for upload in (False, True):
                self.stream.begin_capture()
                run(upload)
                self.graphs[upload] = self.stream.end_capture()

    def solve(self, ranks=None):
        """Pass self.host for pinned input or omit ranks to reuse device input."""
        if ranks is not None and ranks is not self.host:
            if ranks.shape != self.host.shape or ranks.dtype != self.host.dtype:
                raise ValueError("Expected a matching uint8 array")
            self.host[:] = ranks
        self.graphs[ranks is not None].launch(self.stream)
        self.stream.synchronize()
        return self.result.item() + self.offset


def solvers(ranks, part, gpu):
    array = distance if part == 1 else rearranged_distance
    frame = series_distance if part == 1 else series_rearranged
    methods = {
        "numpy": lambda: array(ranks),
        "pandas": lambda: frame(pd.Series(ranks, copy=False)),
    }
    if part == 2:
        program = np.frombuffer(COLORS, np.uint8)[ranks].tobytes()
        methods["bytes"] = lambda: bytes_distance(program)
    if gpu:
        import cudf
        import cupy as cp

        fused = FusedDistance(ranks, part)
        series = cudf.Series(ranks)
        methods.update(
            cupy=lambda: array(ranks, cp),
            cudf=lambda: frame(cudf.Series(ranks)),
            cudf_resident=lambda: frame(series),
            cupy_fused=lambda: fused.solve(ranks),
            # Compare the same page-locked host array, including the GPU upload.
            numpy_pinned=lambda: array(fused.host),
            cupy_fused_pinned=lambda: fused.solve(fused.host),
            cupy_fused_resident=fused.solve,
        )
    return methods


def benchmark(ranks, part, expected, repeats, gpu, seed):
    methods = solvers(ranks, part, gpu)
    samples = {key: [] for key in methods}
    order = list(methods)
    rng = random.Random(seed)
    rng.shuffle(order)
    for name in order:
        method = methods[name]
        for trial in range(repeats + 3):
            # Each method waits for its scalar result on the CPU before returning.
            start = perf_counter_ns()
            answer = method()
            elapsed = perf_counter_ns() - start
            if answer != expected:
                raise AssertionError(f"{name} returned {answer}, expected {expected}")
            if trial >= 3:
                samples[name].append(elapsed)
    return samples


def workloads(args, part):
    for program, expected in EXAMPLES[part].items():
        yield program.decode(), encode(program), expected
    if args.input:
        ranks = encode(args.input.read_bytes())
        yield "input", ranks, reference(ranks, part)
    for size in args.sizes:
        ranks = np.random.default_rng(args.seed).integers(0, 6, size, dtype=np.uint8)
        yield "synthetic", ranks, reference(ranks, part)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, help="One line of waypoint colors")
    parser.add_argument("--part", type=int, choices=(1, 2))
    parser.add_argument("--sizes", type=int, nargs="*", default=DEFAULT_SIZES)
    parser.add_argument("--gpu", action="store_true")
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--repeats", type=int, default=21)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.repeats < 1 or args.seed < 0 or any(n < 1 for n in args.sizes):
        parser.error("Use positive sizes and repeat count and a nonnegative seed.")
    env = {
        "cpu": cpu_model(),
        "python": platform.python_version(),
        "numpy": np.__version__,
        "pandas": pd.__version__,
    }
    if args.gpu:
        import cudf
        import cupy as cp

        env.update(
            gpu=cp.cuda.runtime.getDeviceProperties(cp.cuda.Device().id)[
                "name"
            ].decode(),
            cudf=cudf.__version__,
            cupy=cp.__version__,
            cuda_driver=cp.cuda.runtime.driverGetVersion(),
            cuda_runtime=cp.cuda.runtime.runtimeGetVersion(),
        )
    print(env, flush=True)
    results = []
    for part in [args.part] if args.part else (1, 2):
        for label, ranks, expected in workloads(args, part):
            samples = benchmark(
                ranks, part, expected, args.repeats, args.gpu, args.seed
            )
            times = {k: median(v) / 1000 for k, v in samples.items()}
            print(
                f"{label:10} {ranks.size:>10,} steps  Part {part} = {expected}",
                flush=True,
            )
            print("  ".join(f"{k}={v:.3f} µs" for k, v in times.items()), flush=True)
            results.append(
                {
                    "part": part,
                    "case": label,
                    "steps": ranks.size,
                    "answer": expected,
                    "median_us": times,
                    "samples_ns": samples,
                }
            )
    if args.output:
        report = {
            "environment": env,
            "seed": args.seed,
            "warmups": 3,
            "repeats": args.repeats,
            "results": results,
        }
        args.output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
