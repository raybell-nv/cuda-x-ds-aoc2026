# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = [
#   "numpy==2.4.6",
#   "numba==0.64.0",
# ]
# ///
"""Find the shortest repeating patterns. Use uv run benchmarks.py --day 4 for CUDA."""

import argparse
import json
import platform
import random
from pathlib import Path
from statistics import median
from time import perf_counter_ns

import numba
import numpy as np
from numba import njit, prange

EXAMPLES = {
    1: "rgbrgbrgbr\n?rv\no??v???y\n??bg?v??\n??b?????\n???",
    2: "rro??\n?g\n?g???\n??r?????\n??g?\n??\nyy?v?o\n???v\nb?g??\n?y??v?or\n????r?o\n??\n?????\n?r??v?r",
}
COLORS = b"roygbv"
UNKNOWN = ord("?")
DEFAULT_SIZES = (1000, 5000, 10000, 50000, 100000, 500000)
WARMUPS = 3


def parse(text):
    rows = text.splitlines()
    if not rows or not all(rows):
        raise ValueError("Expected a nonempty barcode on each line")
    data = "".join(rows).encode("ascii")
    if data.translate(None, COLORS + b"?"):
        raise ValueError("Expected only r, o, y, g, b, v and ?")
    offsets = np.empty(len(rows) + 1, dtype=np.int32)
    offsets[0] = 0
    np.cumsum(list(map(len, rows)), out=offsets[1:])
    return np.frombuffer(data, dtype=np.uint8), offsets


@njit
def fits(data, start, end, p):
    # Each slot can use the first known color anywhere in its column.
    for i in range(start, min(start + p, end - p)):
        color = data[i]
        for j in range(i + p, end, p):
            other = data[j]
            if other != UNKNOWN:
                if color != UNKNOWN and color != other:
                    return False
                color = other
    return True


@njit
def shortest(data, start, end):
    for p in range(1, end - start):
        if fits(data, start, end, p):
            return p
    return end - start


def _rows(symbols, offsets):
    total = 0
    for row in prange(len(offsets) - 1):
        total += shortest(symbols, offsets[row], offsets[row + 1])
    return total


serial_rows = njit(_rows)
parallel_rows = njit(parallel=True)(_rows)


@njit(parallel=True)
def parallel_period(data):
    # Search in batches so we can stop once the minimum is known.
    n = len(data)
    for start in range(1, n, 1024):
        best = n
        for p in prange(start, min(start + 1024, n)):
            if fits(data, 0, n, p):
                best = min(best, p)
        if best < n:
            return best
    return n


def cpu_solve(symbols, offsets, part, parallel=False):
    if part == 1:
        return (parallel_rows if parallel else serial_rows)(symbols, offsets)
    return parallel_period(symbols) if parallel else shortest(symbols, 0, len(symbols))


@njit
def check_copies(data, p):
    # Contiguous copies let the CPU compare many slots in a single instruction.
    pattern = data[:p].copy()
    for start in range(p, len(data), p):
        ok = True
        for i in range(min(p, len(data) - start)):
            a, b = pattern[i], data[start + i]
            ok &= (a == UNKNOWN) | (b == UNKNOWN) | (a == b)
            pattern[i] = b if a == UNKNOWN else a
        if not ok:
            return False
    return True


@njit
def filtered_period(data):
    """Rule out many periods at once by comparing the first 128 symbols."""
    n = len(data)
    width = min(n, 128)
    possible = np.ones(1024, dtype=np.bool_)
    for start in range(1, n, len(possible)):
        stop = min(start + len(possible), n)
        possible[:] = True
        for i in range(width):
            if data[i] == UNKNOWN:
                continue
            for j in range(min(stop, n - i) - start):
                other = data[start + j + i]
                possible[j] &= (other == UNKNOWN) | (other == data[i])
        for p in range(start, stop):
            if possible[p - start] and check_copies(data, p):
                return p
    return n


# For lag d, the correlation gives the sum of squared color differences over
# known pairs (i, i+d). A period p fits only if ALL its positive multiples
# have zero cost. Zero padding prevents wraparound at an incomplete last copy.
CODES = np.zeros(256, dtype=np.float64)
CODES[list(COLORS)] = (-3, -2, -1, 1, 2, 3)


@njit
def first_period(cost):
    n = len(cost)
    for p in range(1, n):
        for d in range(p, n, p):
            if cost[d] > 0.5:
                break
        else:
            return p
    return n


def lag_cost(symbols, xp=np):
    n = len(symbols)
    size = 1 << (2 * n - 2).bit_length()
    x = xp.asarray(CODES)[xp.asarray(symbols)]
    mask, values, squares = xp.fft.rfft(xp.stack((x != 0, x, x * x)), n=size)
    spectrum = 2 * ((mask.conj() * squares).real - (values.conj() * values).real)
    return xp.fft.irfft(spectrum, n=size)[:n]


def fft_solve(symbols, xp=np):
    n = len(symbols)
    cost = lag_cost(symbols, xp)
    if xp is np:
        return first_period(cost)
    result = xp.full(1, n, dtype=xp.int32)
    kernel = xp.RawKernel(CHECK_LAGS, "check_lags")
    kernel(((n + 127) // 128,), (128,), (cost, np.int32(n), result))
    return result.item()


CHECK_LAGS = r"""
extern "C" __global__ void check_lags(const double* cost, int n, int* best) {
    const int p = blockIdx.x * blockDim.x + threadIdx.x + 1;
    if (p >= n) return;
    for (int d = p; d < n; d += p)
        if (cost[d] > 0.5) return;
    atomicMin(best, p);
}
"""


def library_period(symbols, chunk=1 << 24):
    """Part 2 with CuPy array functions only: check each multiple of each lag."""
    import cupy as cp

    n = len(symbols)
    good = lag_cost(symbols, cp) < 0.5
    # A period fits only if its own lag fits, which leaves few candidates.
    periods = cp.flatnonzero(good[1:]) + 1
    counts = (n - 1) // periods
    ends = cp.cumsum(counts)
    fits = cp.ones(len(periods), dtype=cp.bool_)
    # Expand each candidate p into the lags p, 2p, ... below n, a chunk at a time.
    pairs = int(ends[-1]) if len(periods) else 0
    for start in range(0, pairs, chunk):
        stop = min(start + chunk, pairs)
        pair = cp.arange(start, stop)
        i = cp.searchsorted(ends, pair, side="right")
        lag = (pair - ends[i] + counts[i] + 1) * periods[i]
        fits[i[~good[lag]]] = False
        # All candidates below the first unfinished one are fully checked.
        done = fits[: int(cp.searchsorted(ends, stop, side="right"))]
        if done.any():
            return int(periods[cp.argmax(done)])
    return n


DIRECT = r"""
__device__ bool fits_slot(const unsigned char* data, int i, int n, int p) {
    unsigned char color = data[i];
    for (int j = i + p; j < n; j += p) {
        const unsigned char other = data[j];
        if (other != '?') {
            if (color != '?' && color != other) return false;
            color = other;
        }
    }
    return true;
}

__device__ int shortest(const unsigned char* data, int n) {
    for (int p = 1; p < n; p++) {
        int i = 0;
        while (i < p && fits_slot(data, i, n, p)) i++;
        if (i == p) return p;
    }
    return n;
}

// One thread per row, then one addition for each group of 32 threads.
extern "C" __global__ void rows(const unsigned char* data, const int* offsets,
                                int count, int* result) {
    const int r = blockIdx.x * blockDim.x + threadIdx.x;
    int value = 0;
    if (r < count)
        value = shortest(data + offsets[r], offsets[r + 1] - offsets[r]);
    const int sum = __reduce_add_sync(0xffffffffu, value);
    if ((threadIdx.x & 31) == 0) atomicAdd(result, sum);
}

// Reject most periods using a prefix. Surviving periods still need a full check.
extern "C" __global__ void screen(const unsigned char* data, int n, int* candidates) {
    const int p = (blockIdx.x * blockDim.x + threadIdx.x) / 32 + 1;
    const int lane = threadIdx.x & 31;
    if (p >= n) return;
    for (int i = 0; i < 128 && i < n - p; i += 32) {
        const int j = i + lane;
        bool mismatch = false;
        if (j < n - p) {
            const unsigned char a = data[j], b = data[p + j];
            mismatch = a != '?' && b != '?' && a != b;
        }
        if (__any_sync(0xffffffffu, mismatch)) return;
    }
    if (lane == 0) candidates[1 + atomicAdd(candidates, 1)] = p;
}

extern "C" __global__ void verify(const unsigned char* data, int n,
                                 const int* candidates, int* best) {
    for (int k = blockIdx.x; k < candidates[0]; k += gridDim.x) {
        const int p = candidates[1 + k];
        bool ok = true;
        for (int i = threadIdx.x; i < min(p, n - p); i += blockDim.x) {
            if (!fits_slot(data, i, n, p)) {
                ok = false;
                break;
            }
        }
        if (__syncthreads_and(ok) && threadIdx.x == 0) atomicMin(best, p);
    }
}
"""


class GpuSolver:
    """Replay a CuPy kernel with fresh host data or with the last upload."""

    def __init__(self, symbols, offsets, part):
        import cupy as cp
        import cupyx

        self.part = part
        inputs = (symbols, offsets) if part == 1 else (symbols,)
        self.host = [cupyx.empty_pinned(x.shape, dtype=x.dtype) for x in inputs]
        self.result = cupyx.empty_pinned(1, dtype=np.int32)
        self.stream = cp.cuda.Stream(non_blocking=True)
        self.stage(symbols, offsets)
        with self.stream:
            self.device = [cp.empty(x.shape, dtype=x.dtype) for x in inputs]
            self.total = cp.empty(1, dtype=cp.int32)
            n = len(offsets) - 1 if part == 1 else len(symbols)
            self.kernel = cp.RawKernel(DIRECT, "rows" if part == 1 else "screen")
            if part == 2:
                self.candidates = cp.empty(n, dtype=cp.int32)
                self.verify = cp.RawKernel(DIRECT, "verify")
            runtime = cp.cuda.runtime

            def run(upload):
                if upload:
                    for src, dst in zip(self.host, self.device, strict=True):
                        runtime.memcpyAsync(
                            dst.data.ptr,
                            src.ctypes.data,
                            src.nbytes,
                            runtime.memcpyHostToDevice,
                            self.stream.ptr,
                        )
                self.total.fill(0 if part == 1 else n)
                args = (*self.device, np.int32(n))
                if part == 1:
                    self.kernel(((n + 127) // 128,), (128,), (*args, self.total))
                else:
                    self.candidates[:1].fill(0)
                    self.kernel(((n + 3) // 4,), (128,), (*args, self.candidates))
                    self.verify(
                        (min(n, 256),), (512,), (*args, self.candidates, self.total)
                    )
                runtime.memcpyAsync(
                    self.result.ctypes.data,
                    self.total.data.ptr,
                    self.result.nbytes,
                    runtime.memcpyDeviceToHost,
                    self.stream.ptr,
                )

            run(True)
            self.stream.synchronize()
            self.graphs = {}
            for upload in (False, True):
                self.stream.begin_capture()
                run(upload)
                self.graphs[upload] = self.stream.end_capture()

    def stage(self, symbols, offsets):
        inputs = (symbols, offsets) if self.part == 1 else (symbols,)
        for src, dst in zip(inputs, self.host, strict=True):
            if src is None or src.shape != dst.shape or src.dtype != dst.dtype:
                raise ValueError("Expected the same input dimensions and dtypes")
            dst[:] = src

    def solve(self, symbols=None, offsets=None):
        if symbols is not None:
            self.stage(symbols, offsets)
        self.graphs[symbols is not None].launch(self.stream)
        self.stream.synchronize()
        return self.result.item()


def cudf_solve(symbols, offsets):
    return conflict_solve(symbols, offsets)


def conflict_solve(symbols, offsets, *, use_cudf=True, select=None):
    """A conflict at distance d rules out every period dividing d."""
    import cupy as cp

    width = int(np.diff(offsets).max())
    rows = len(offsets) - 1
    if width > 30 or rows * width >= 2**31:
        return grouped_solve(symbols, offsets)
    data = cp.asarray(symbols)
    starts = cp.asarray(offsets)
    known = cp.flatnonzero(data != UNKNOWN).astype(cp.int32)
    if width == 1 or not known.size:
        return rows
    row = cp.searchsorted(starts[1:], known, side="right").astype(cp.int32)
    d = cp.arange(1, width, dtype=cp.int32)
    pos = known[:, None] + d
    other = data[cp.minimum(pos, len(data) - 1)]
    bad = (
        (pos < starts[row + 1, None])
        & (other != UNKNOWN)
        & (other != data[known, None])
    )
    i, j = cp.nonzero(bad)
    if not i.size:
        return rows
    # Distinct distances per row. Each contributes one bit exactly once.
    keys = row[i] * width + j.astype(cp.int32) + 1
    if use_cudf:
        import cudf

        unique = cudf.Series(keys).unique().values
    else:
        unique = cp.unique(keys)
    codes = cp.zeros(rows, cp.int32)
    cp.add.at(codes, unique // width, cp.int32(1) << (unique % width))
    masks = cp.asarray(
        [sum(1 << d for d in range(p, width, p)) for p in range(1, width + 1)],
        dtype=cp.int32,
    )
    valid = (codes[:, None] & masks) == 0
    if select is not None:
        return select(valid)
    return rows + int(cp.argmax(valid, axis=1).sum())


def grouped_solve(symbols, offsets):
    """Part 1: reject periods whose slots contain conflicting known colors."""
    import cudf
    import cupy as cp

    rows = len(offsets) - 1
    width = int((offsets[1:] - offsets[:-1]).max())
    data, starts = cp.asarray(symbols), cp.asarray(offsets)
    known = cp.flatnonzero(data != ord("?"))
    if width == 1 or known.size < 2:
        return rows

    row = cp.searchsorted(starts[1:], known, side="right")
    length = starts[row + 1] - starts[row]
    # Each full-length period is already valid. Expand only shorter periods.
    i, j = cp.nonzero(cp.arange(1, width)[None, :] < length[:, None])
    if not i.size:
        return rows
    from gpu_ops import kernels

    # Encode (row, period - 1, slot) as a single integer group key.
    key = kernels().barcode_key(row[i], width, j, known[i], starts[row[i]])
    frame = cudf.DataFrame({"key": key, "color": data[known[i]]})
    bounds = frame.groupby("key", sort=False)["color"].agg(["min", "max"])
    conflict = bounds["min"].values != bounds["max"].values
    invalid = bounds.index.values[conflict] // width
    valid = cp.ones((rows, width), dtype=cp.bool_)
    valid.ravel()[invalid] = False
    return rows + int(cp.argmax(valid, axis=1).sum())


def benchmark(symbols, offsets, expected, args, part):
    methods = {
        "numba": lambda: cpu_solve(symbols, offsets, part),
        "numba_parallel": lambda: cpu_solve(symbols, offsets, part, parallel=True),
    }
    if part == 2:
        methods["numba_filtered"] = lambda: filtered_period(symbols)
        methods["numpy_fft"] = lambda: fft_solve(symbols)
    if args.gpu:
        import cupy as cp

        solver = GpuSolver(symbols, offsets, part)
        methods.update(
            cupy=lambda: solver.solve(symbols, offsets),
            cupy_resident=solver.solve,
        )
        if part == 2:
            methods["cupy_fft"] = lambda: fft_solve(symbols, cp)
            device_symbols = cp.asarray(symbols)
            methods["cupy_lib"] = lambda: library_period(symbols)
            methods["cupy_lib_resident"] = lambda: library_period(device_symbols)
        elif np.diff(offsets).max() <= 16:
            # Bound the number of candidate distances per known symbol.
            methods["cudf"] = lambda: cudf_solve(symbols, offsets)
            methods["cupy_lib"] = lambda: conflict_solve(symbols, offsets, use_cudf=False)

    samples = {key: [] for key in methods}
    order = list(methods)
    random.Random(args.seed).shuffle(order)
    for name in order:
        solve = methods[name]
        for trial in range(WARMUPS + args.repeats):
            start = perf_counter_ns()
            result = solve()
            elapsed = perf_counter_ns() - start
            if result != expected:
                raise AssertionError(f"{name} returned {result}, expected {expected}")
            if trial >= WARMUPS:
                samples[name].append(elapsed)
    return samples


def workloads(args, part):
    yield "example", *parse(EXAMPLES[part]), 16
    if args.input:
        data, offsets = parse(args.input.read_text(encoding="ascii"))
        yield "input", data, offsets, cpu_solve(data, offsets, part)
    rng = np.random.default_rng(args.seed)
    for n in DEFAULT_SIZES if args.sizes is None else args.sizes:
        pattern = rng.choice(np.frombuffer(COLORS, dtype=np.uint8), max(1, n // 10))
        data = np.resize(pattern, n)
        data[rng.random(n) < 0.66] = UNKNOWN
        ends = rng.integers(2, 9, size=n // 2, dtype=np.int32).cumsum()
        offsets = np.r_[0, ends[ends < n - 1], n].astype(np.int32)
        if offsets[-1] - offsets[-2] == 9:
            offsets = np.insert(offsets, -1, n - 2)
        yield "synthetic", data, offsets, cpu_solve(data, offsets, part)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, help="One barcode per line")
    parser.add_argument("--part", type=int, choices=(1, 2))
    parser.add_argument("--sizes", type=int, nargs="*", help="Synthetic symbol counts")
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--repeats", type=int, default=11)
    parser.add_argument("--gpu", action="store_true")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.repeats < 1 or args.seed < 0 or any(n < 1 for n in args.sizes or []):
        parser.error("Use positive sizes and repeat count and a nonnegative seed.")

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
    if args.gpu:
        import cudf
        import cupy as cp

        env.update(
            gpu=cp.cuda.runtime.getDeviceProperties(cp.cuda.Device().id)[
                "name"
            ].decode(),
            cupy=cp.__version__,
            cudf=cudf.__version__,
            cuda_driver=cp.cuda.runtime.driverGetVersion(),
            cuda_runtime=cp.cuda.runtime.runtimeGetVersion(),
        )
    print(env, flush=True)
    results = []
    for part in [args.part] if args.part else (1, 2):
        for label, data, offsets, expected in workloads(args, part):
            samples = benchmark(data, offsets, expected, args, part)
            times = {k: median(v) / 1000 for k, v in samples.items()}
            print(f"{label} {len(data)} symbols  Part {part} = {expected}", flush=True)
            print("  ".join(f"{k}={v:.3f} µs" for k, v in times.items()), flush=True)
            results.append(
                {
                    "case": label,
                    "part": part,
                    "rows": len(offsets) - 1,
                    "symbols": len(data),
                    "unknown": int(np.count_nonzero(data == UNKNOWN)),
                    "answer": int(expected),
                    "median_us": times,
                    "samples_ns": samples,
                }
            )
    if args.output:
        report = {
            "environment": env,
            "seed": args.seed,
            "warmups": WARMUPS,
            "repeats": args.repeats,
            "results": results,
        }
        args.output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
