# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = [
#   "numpy==2.4.6",
#   "numba==0.64.0",
# ]
# ///
"""Count aligned and rotated squares. Use uv run benchmarks.py --day 3 for CUDA."""

import argparse
import json
import math
import platform
import random
from pathlib import Path
from statistics import median
from time import perf_counter_ns

import numba
import numpy as np
from numba import njit, prange

EXAMPLE = "#.#.#\n.....\n#.#.#\n.....\n#.#.#"
DEFAULT_SIZES = (32, 64, 128, 256, 512, 1024)
WARMUPS = 3


def parse_grid(text):
    rows = text.splitlines()
    if not rows or not rows[0] or any(len(row) != len(rows[0]) for row in rows):
        raise ValueError("Expected a nonempty rectangular grid")
    cells = np.frombuffer("".join(rows).encode("ascii"), dtype=np.uint8)
    if not ((cells == ord("#")) | (cells == ord("."))).all():
        raise ValueError("Expected only # and . cells")
    return (cells == ord("#")).reshape(len(rows), -1)


def numpy_count(grid, xp=np):
    """Compare four corners for each positive side length."""
    a = xp.asarray(grid)
    total = 0
    for d in range(1, min(a.shape)):
        if xp is np:
            total += xp.count_nonzero(a[:-d, :-d] & a[d:, :-d] & a[:-d, d:] & a[d:, d:])
        else:
            from gpu_ops import kernels

            views = (a[:-d, :-d], a[d:, :-d], a[:-d, d:], a[d:, d:])
            if views[0].size <= 1 << 18:
                total += kernels().squares(*views)
            else:
                total += kernels().square_hits(*views).sum(dtype=xp.int64)
    return int(total)


def rotated_count(grid):
    """For every enclosing box, try each possible top corner exactly once."""
    h, w = grid.shape
    total = 0
    for d in range(1, min(h, w)):
        for b in range(d):
            a = d - b
            total += np.count_nonzero(
                grid[: h - d, b : w - a]
                & grid[b : h - a, d:]
                & grid[d:, a : w - b]
                & grid[a : h - b, : w - d]
            )
    return int(total)


def _rotated_pairs(grid):
    """Use an occupied top and right corner to determine the other two."""
    h, w = grid.shape
    cols = np.empty((h, w), dtype=np.int32)
    lengths = np.zeros(h, dtype=np.int32)
    for y in range(h):
        for x in range(w):
            if grid[y, x]:
                cols[y, lengths[y]] = x
                lengths[y] += 1
    total = 0
    for row in prange(h):
        # Take alternating rows from the top and bottom for a more even load.
        k = np.int64(row)
        y = k // 2 if k % 2 == 0 else h - 1 - k // 2
        subtotal = 0
        for i in range(lengths[y]):
            x = cols[y, i]
            # The clockwise edge goes right by a > 0 and down by b >= 0.
            for b in range(min(x + 1, h - y - 1)):
                for j in range(lengths[y + b]):
                    a = cols[y + b, j] - x
                    if a <= 0:
                        continue
                    if y + a + b >= h:
                        break
                    subtotal += grid[y + a, x - b] & grid[y + a + b, x + a - b]
        total += subtotal
    return total


sparse_rotated = njit(_rotated_pairs)
parallel_rotated = njit(parallel=True)(_rotated_pairs)


def bitset_count(grid):
    """Represent a row by one Python integer. Set bits mark occupied columns."""
    rows = [
        int.from_bytes(r, "little")
        for r in np.packbits(grid, axis=1, bitorder="little")
    ]
    total = 0
    for d in range(1, min(grid.shape)):
        for top, bottom in zip(rows[:-d], rows[d:], strict=True):
            both = top & bottom
            total += (both & (both >> d)).bit_count()
    return total


@njit
def sparse_count(grid):
    """On sparse inputs, try only pairs of occupied cells along a top edge."""
    height, width = grid.shape
    columns = np.empty(width, dtype=np.int64)
    total = 0
    for y in range(height - 1):
        n = 0
        for x in range(width):
            if grid[y, x]:
                columns[n] = x
                n += 1
        for i in range(n):
            left = columns[i]
            for j in range(i + 1, n):
                right = columns[j]
                bottom = y + right - left
                if bottom >= height:
                    break
                total += grid[bottom, left] & grid[bottom, right]
    return total


def pack_rows(grid):
    """Pack 32 columns into each word, zeroing unused bits on the right."""
    raw = np.packbits(grid, axis=1, bitorder="little")
    if raw.shape[1] % 4:
        padded = np.zeros((len(grid), (raw.shape[1] + 3) & ~3), dtype=np.uint8)
        padded[:, : raw.shape[1]] = raw
        raw = padded
    return raw.view("<u4")


@njit
def count_side(words, width, d):
    height, stride = words.shape
    offset, shift = divmod(d, 32)
    count = 0
    for y in range(height - d):
        for x in range((width - d + 31) // 32):
            j = x + offset
            left = words[y, x] & words[y + d, x]
            right = np.int64(words[y, j] & words[y + d, j]) >> shift
            # The right-hand corners may span two adjacent words.
            if shift and j + 1 < stride:
                hi = words[y, j + 1] & words[y + d, j + 1]
                right |= np.int64(hi) << (32 - shift)
            hits = np.int64(left) & right
            # Clear the lowest set bit until none remain.
            while hits:
                hits &= hits - 1
                count += 1
    return count


@njit
def packed_count(words, width):
    total = 0
    for d in range(1, min(words.shape[0], width)):
        total += count_side(words, width, d)
    return total


@njit(parallel=True)
def parallel_count(words, width):
    # Interleave long and short sides to balance the work across CPU threads.
    total = 0
    threads = numba.get_num_threads()
    for i in prange(threads):
        subtotal = 0
        for d in range(1 + np.int64(i), min(words.shape[0], width), threads):
            subtotal += count_side(words, width, d)
        total += subtotal
    return total


PACK = r"""
extern "C" __global__ void pack(const unsigned char* cells, int height, int width,
                                int stride, unsigned* words) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int word = i >> 5;
    const int y = word / stride;
    const int x = i - y * stride * 32;
    const bool marked = y < height && x < width && cells[y * width + x];
    const unsigned bits = __ballot_sync(0xffffffffu, marked);
    if ((i & 31) == 0 && y < height) words[word] = bits;
}
"""


SQUARES = r"""
__device__ unsigned window(const unsigned* row, int x, int shift, int stride) {
    const int j = x + (shift >> 5);
    const unsigned hi = j + 1 < stride ? row[j+1] : 0;
    return __funnelshift_r(row[j], hi, shift & 31);
}

extern "C" __global__ void squares(const unsigned* words, int height, int width,
                                   int stride, unsigned long long* total, int part) {
    const int d = blockIdx.y + 1;
    const int cols = (width - d + 31) / 32;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned count = 0;
    if (i < (height - d) * cols) {
        const int y = i / cols;
        const int x = i - y * cols;
        const unsigned* top = words + y * stride;
        const unsigned* bottom = top + d * stride;
        if (part == 1) {
            count = __popc(top[x] & bottom[x] & window(top, x, d, stride)
                           & window(bottom, x, d, stride));
        } else {
            // Each orientation uses the same four offsets as rotated_count.
            for (int b = blockIdx.z; b < d; b += gridDim.z) {
                const int a = d - b;
                count += __popc(window(top, x, b, stride)
                                & window(top + b * stride, x, d, stride)
                                & window(bottom, x, a, stride)
                                & top[a * stride + x]);
            }
        }
    }
    const unsigned hits = __reduce_add_sync(0xffffffffu, count);
    if ((threadIdx.x & 31) == 0 && hits) atomicAdd(total, (unsigned long long)hits);
}
"""


def library_rotated(grid, tile_words=1 << 25):
    """Part 2 with CuPy array functions only: AND four strided views of bit rows.

    A square with top corner (y, x) has its other corners at (y + b, x + d),
    (y + d, x + a) and (y + a, x), where a + b = d, a > 0 and b >= 0.
    """
    import cupy as cp
    from cupy.lib.stride_tricks import as_strided

    from gpu_ops import kernels

    grid = cp.asarray(grid)
    h, w = grid.shape
    m, k = min(h, w), (w + 63) // 64
    # Tile the (a, b) offsets so each temporary holds at most tile_words words.
    t = max(1, min(-(-m // 8), math.isqrt(tile_words // (h * k))))
    rows, shifts = h + 2 * t, m + 2 * t
    # Zero padding clears every corner below or to the right of the grid.
    bits = cp.zeros((rows, 64 * ((shifts + 63) // 64 + k + 1)), dtype=cp.bool_)
    bits[:h, :w] = grid
    # Rows span whole words, so packing the flat array packs each row.
    words = cp.packbits(bits, bitorder="little").view(cp.uint64).reshape(rows, -1)
    # windows[s, y, i] holds the 64 cells of row y starting at column s + 64i.
    s = cp.arange(shifts)[:, None, None]
    j = s // 64 + cp.arange(k)
    y = cp.arange(rows)[:, None]
    r = (s % 64).astype(cp.uint64)
    # Shift in two steps because a 64-bit shift by 64 is undefined.
    windows = (words[y, j] >> r) | (words[y, j + 1] << 1 << (63 - r))
    ss, rs, ws = windows.strides

    def view(shape, s0, y0, sa, ya, sb, yb):
        """Index windows[s0 + a·sa + b·sb, y0 + a·ya + b·yb + y, i] by (a, b, y, i)."""
        strides = (sa * ss + ya * rs, sb * ss + yb * rs, rs, ws)
        return as_strided(windows[s0, y0:], shape, strides)

    total = cp.zeros((), dtype=cp.int64)
    for a0 in range(1, m, t):
        for b0 in range(0, m - a0, t):
            d = a0 + b0
            n = min(t, m - d)
            shape = (n, n, h - d, (w - d + 63) // 64)
            views = (
                view(shape, b0, 0, 0, 0, 1, 0), view(shape, d, b0, 1, 0, 1, 1),
                view(shape, a0, d, 1, 1, 0, 1), view(shape, 0, a0, 0, 1, 0, 0),
            )
            if m <= 160:
                total += kernels().corners(*views)
            else:
                # CuPy's tuned reduction wins on the larger strided tiles.
                hits = views[0] & views[1]
                hits &= views[2]
                hits &= views[3]
                total += cp.bitwise_count(hits).sum(dtype=cp.int64)
    return int(total)


class GpuCounter:
    """Reuse a CuPy kernel and CUDA graphs for inputs with the same dimensions."""

    def __init__(self, shape, *, pack_on_gpu=False, part=1):
        import cupy as cp
        import cupyx

        self.shape = shape
        height, width = shape
        stride = (width + 31) // 32
        self.stream = cp.cuda.Stream(non_blocking=True)
        self.pack_on_gpu = pack_on_gpu
        if pack_on_gpu:
            self.host = cupyx.zeros_pinned(shape, dtype=np.bool_)
        else:
            self.host = cupyx.zeros_pinned((height, stride), dtype=np.uint32)
            self.packed_bytes = self.host.view(np.uint8)[:, : (width + 7) // 8]
        self.result = cupyx.empty_pinned(1, dtype=np.uint64)
        with self.stream:
            self.data = cp.empty((height, stride), dtype=cp.uint32)
            self.upload = cp.empty(shape, dtype=cp.bool_) if pack_on_gpu else self.data
            self.pack = cp.RawKernel(PACK, "pack")
            self.total = cp.empty(1, dtype=cp.uint64)
            self.kernel = cp.RawKernel(SQUARES, "squares")
            runtime = cp.cuda.runtime
            args = (
                self.data,
                np.int32(height),
                np.int32(width),
                np.int32(stride),
                self.total,
                np.int32(part),
            )
            blocks = (
                (height * stride + 127) // 128,
                min(shape) - 1,
                1 if part == 1 else 8,
            )

            def run(upload):
                if upload:
                    runtime.memcpyAsync(
                        self.upload.data.ptr,
                        self.host.ctypes.data,
                        self.host.nbytes,
                        runtime.memcpyHostToDevice,
                        self.stream.ptr,
                    )
                    if pack_on_gpu:
                        self.pack(
                            ((height * stride + 7) // 8,),
                            (256,),
                            (self.upload, *args[1:4], self.data),
                        )
                self.total.fill(0)
                if blocks[1]:
                    self.kernel(blocks, (128,), args)
                runtime.memcpyAsync(
                    self.result.ctypes.data,
                    self.total.data.ptr,
                    8,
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

    def solve(self, grid=None):
        """Pack and transfer a fresh grid, or reuse the last grid on the device."""
        if grid is not None:
            if grid.shape != self.shape or grid.dtype != np.bool_:
                raise ValueError("Expected a matching Boolean grid")
            if self.pack_on_gpu:
                self.host[:] = grid
            else:
                self.packed_bytes[:] = np.packbits(grid, axis=1, bitorder="little")
        self.graphs[grid is not None].launch(self.stream)
        self.stream.synchronize()
        return self.result.item()


def benchmark(grid, expected, args, part):
    width = grid.shape[1]
    if part == 1:
        methods = {
            "numpy": lambda: numpy_count(grid),
            "python_bitset": lambda: bitset_count(grid),
            "numba_sparse": lambda: sparse_count(grid),
            "numba": lambda: packed_count(pack_rows(grid), width),
            "numba_parallel": lambda: parallel_count(pack_rows(grid), width),
        }
    else:
        methods = {
            "numpy": lambda: rotated_count(grid),
            "numba_sparse": lambda: sparse_rotated(grid),
            "numba_sparse_parallel": lambda: parallel_rotated(grid),
        }
    if args.gpu:
        import cupy as cp

        counter = GpuCounter(grid.shape, part=part)
        device_pack = GpuCounter(grid.shape, pack_on_gpu=True, part=part)
        counter.solve(grid)  # Initialize the resident case regardless of timing order.
        if part == 1:
            methods["cupy"] = lambda: numpy_count(grid, cp)
        else:
            device_grid = cp.asarray(grid)
            methods["cupy_lib"] = lambda: library_rotated(grid)
            methods["cupy_lib_resident"] = lambda: library_rotated(device_grid)
        methods.update(
            cupy_packed=lambda: counter.solve(grid),
            cupy_device_pack=lambda: device_pack.solve(grid),
            cupy_packed_resident=counter.solve,
        )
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
    reference = bitset_count if part == 1 else rotated_count
    yield "example", parse_grid(EXAMPLE), 5 if part == 1 else 6
    if args.input:
        grid = parse_grid(args.input.read_text(encoding="ascii"))
        yield "input", grid, reference(grid)
    rng = np.random.default_rng(args.seed)
    sizes = DEFAULT_SIZES if part == 1 else DEFAULT_SIZES[:4]
    for size in sizes if args.sizes is None else args.sizes:
        grid = rng.random((size, size)) < args.density
        yield "synthetic", grid, reference(grid)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, help="A rectangular grid of # and .")
    parser.add_argument("--part", type=int, choices=(1, 2))
    parser.add_argument("--sizes", type=int, nargs="*")
    parser.add_argument("--density", type=float, default=0.08)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--repeats", type=int, default=11)
    parser.add_argument("--gpu", action="store_true")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.repeats < 1 or args.seed < 0 or any(n < 1 for n in args.sizes or []):
        parser.error("Use positive sizes and repeat count and a nonnegative seed.")
    if not 0 <= args.density <= 1:
        parser.error("Use a density between 0 and 1.")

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
        import cupy as cp

        env.update(
            gpu=cp.cuda.runtime.getDeviceProperties(cp.cuda.Device().id)[
                "name"
            ].decode(),
            cupy=cp.__version__,
            cuda_driver=cp.cuda.runtime.driverGetVersion(),
            cuda_runtime=cp.cuda.runtime.runtimeGetVersion(),
        )
    print(env, flush=True)
    results = []
    for part in [args.part] if args.part else (1, 2):
        for label, grid, expected in workloads(args, part):
            samples = benchmark(grid, expected, args, part)
            times = {k: median(v) / 1000 for k, v in samples.items()}
            h, w = grid.shape
            print(f"{label} {h} × {w}  Part {part} = {expected}", flush=True)
            print("  ".join(f"{k}={v:.3f} µs" for k, v in times.items()), flush=True)
            results.append(
                {
                    "case": label,
                    "part": part,
                    "height": h,
                    "width": w,
                    "occupied": int(np.count_nonzero(grid)),
                    "answer": int(expected),
                    "median_us": times,
                    "samples_ns": samples,
                }
            )
    if args.output:
        report = {
            "environment": env,
            "seed": args.seed,
            "density": args.density,
            "warmups": WARMUPS,
            "repeats": args.repeats,
            "results": results,
        }
        args.output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
