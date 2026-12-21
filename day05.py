# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = [
#   "numpy==2.4.6",
#   "numba==0.64.0",
# ]
# ///
"""Sum distinct keypad displays. For GPU benchmarks, run uv run benchmarks.py --day 5."""

import argparse
import json
import platform
import random
import re
from importlib.metadata import version
from pathlib import Path
from statistics import median
from time import perf_counter_ns

import numba
import numpy as np
from numba import njit, prange

EXAMPLE = "[9] [*9] [/2] [1->9] [oct] [bksp]"
APPEND, MULTIPLY, DIVIDE, REPLACE, OCTAL, BACKSPACE = range(6)
LIMIT = 10_000
WARMUPS = 3
# Part 1 is cheap per keypad, so it needs far larger batches to find where
# library calls overtake the CPU. Part 2 costs ~0.3 ms per keypad on the CPU.
DEFAULT_SIZES = (4, 16, 64, 256, 1024, 4096, 16384, 65536, 262144)
PART2_SIZES = DEFAULT_SIZES[:6]


def parse(text):
    """Return one (operation, operand, scale or replacement) triple per button."""
    keys = re.findall(r"\[([^\[\]]+)\]", text)
    if not keys or "".join(f"[{k}]" for k in keys) != "".join(text.split()):
        raise ValueError("Expected a list of bracketed buttons")
    buttons = []
    for key in keys:
        if key == "oct":
            button = (OCTAL, 0, 0)
        elif key == "bksp":
            button = (BACKSPACE, 0, 0)
        elif re.fullmatch(r"[0-9]->[0-9]", key):
            button = (REPLACE, int(key[0]), int(key[-1]))
        elif re.fullmatch(r"[0-9]{1,4}", key):
            button = (APPEND, int(key), 10 ** len(key))
        elif re.fullmatch(r"[*/][0-9]{1,4}", key) and (key[0] == "*" or int(key[1:])):
            button = (MULTIPLY if key[0] == "*" else DIVIDE, int(key[1:]), 0)
        else:
            raise ValueError(f"Invalid or unsupported button [{key}]")
        buttons.append(button)
    return np.asarray(buttons, dtype=np.int32)


def python_solve(buttons, part):
    """Reference search with Python strings and sets."""
    keys = buttons.tolist()
    seen = {0}
    current = {0}
    depth = 0
    while current and (part == 2 or depth < 3):
        new = set()
        for x in current:
            for op, a, b in keys:
                if op == APPEND:
                    y = x * b + a
                elif op == MULTIPLY:
                    y = x * a
                elif op == DIVIDE:
                    y = x // a
                elif op == REPLACE:
                    y = int(str(x).replace(str(a), str(b)))
                elif op == OCTAL:
                    y = int(format(x, "o"))
                else:
                    y = x // 10
                if (part == 1 or y < LIMIT) and y not in seen:
                    new.add(y)
        seen.update(new)
        current = new
        depth += 1
    return sum(seen)


@njit(inline="always")
def press(x, key):
    op, a, b = key
    if op == APPEND:
        return x * b + a
    if op == MULTIPLY:
        return x * a
    if op == DIVIDE:
        return x // a
    if op == BACKSPACE:
        return x // 10
    if op == REPLACE and x == 0:
        return b if a == 0 else 0
    value = 0
    place = 1
    while x:
        if op == OCTAL:
            digit = x % 8
            x //= 8
        else:
            digit = x % 10
            if digit == a:
                digit = b
            x //= 10
        value += digit * place
        place *= 10
    return value


@njit
def cpu_solve(buttons, part):
    """Breadth-first search. The first visit leaves the most presses available."""
    k = len(buttons)
    queue = np.empty(1 + k + k * k if part == 1 else LIMIT, dtype=np.int64)
    queue[0] = 0
    seen = np.zeros(LIMIT, dtype=np.bool_)
    seen[0] = True
    # Part 1 permits more than four digits. Only those values need a set.
    large = set()
    start, stop, depth, total = 0, 1, 0, 0
    while start < stop:
        depth += 1
        last = part == 1 and depth == 3
        end = stop
        for i in range(start, end):
            for j in range(k):
                y = press(queue[i], buttons[j])
                if y >= LIMIT:
                    if part == 2 or y in large:
                        continue
                    large.add(y)
                else:
                    if seen[y]:
                        continue
                    seen[y] = True
                total += y
                if not last:
                    queue[stop] = y
                    stop += 1
        start = end
    return total


def _batch(keypads, part):
    total = 0
    for i in prange(len(keypads)):
        total += cpu_solve(keypads[i], part)
    return total


serial_batch = njit(_batch)
parallel_batch = njit(parallel=True)(_batch)


CUDA = r"""
using Value = unsigned long long;

// Match the opcode order in parse. The screen holds decimal digits even
// immediately after an octal conversion.
__device__ Value press(Value x, const int* key) {
    const unsigned op = key[0], a = key[1], b = key[2];
    switch (op) {
        case 0: return x * b + a;
        case 1: return x * a;
        case 2: return x / a;
        case 5: return x / 10;
    }
    Value y = 0, place = 1;
    do {
        unsigned d = op == 4 ? x % 8 : x % 10;
        x = op == 4 ? x / 8 : x / 10;
        y += place * (op == 3 && d == a ? b : d);
        place *= 10;
    } while (x);
    return y;
}

// A zero selector means no press. This covers all lengths from zero to three.
__device__ Value triple(const int* keys, int k, int code) {
    Value x = 0;
    for (int step = 0; step < 3; ++step) {
        const int key = code % (k + 1);
        code /= k + 1;
        if (key) x = press(x, keys + 3 * (key - 1));
    }
    return x;
}

// Part 1. Each keypad uses its own open-addressed table. Zero contributes
// nothing to the sum, so it doubles as the empty-slot marker.
extern "C" __global__ void triples(const int* keys, int k, int count, int slots,
                                  Value* scratch, Value* total) {
    extern __shared__ Value shared_table[];
    Value* table = scratch ? scratch + blockIdx.x * slots : shared_table;
    for (int i = threadIdx.x; i < slots; i += blockDim.x) table[i] = 0;
    __syncthreads();
    Value sum = 0;
    for (int i = threadIdx.x; i < count; i += blockDim.x) {
        const Value x = triple(keys + blockIdx.x * k * 3, k, i);
        if (!x) continue;
        unsigned slot = x & (slots - 1);
        while (true) {
            const Value old = atomicCAS(&table[slot], 0ULL, x);
            if (old == 0) sum += x;
            if (old == 0 || old == x) break;
            slot = (slot + 1) & (slots - 1);
        }
    }
    if (sum) atomicAdd(total, sum);
}

// Part 2. Each block explores one keypad. Presses that leave the display
// unchanged, including overflows, cannot discover a new state.
extern "C" __global__ void search(const int* keys, int k, Value* total) {
    __shared__ unsigned visited[313];  // 10,000 bits, rounded up
    __shared__ unsigned short queue[10000];
    __shared__ int tail;
    for (int i = threadIdx.x; i < 313; i += blockDim.x) visited[i] = i == 0 ? 1 : 0;
    if (threadIdx.x == 0) {
        tail = 1;
        queue[0] = 0;
    }
    __syncthreads();
    int start = 0, end = 1;
    unsigned sum = 0;
    while (start < end) {
        const int width = end - start;
        for (int i = threadIdx.x; i < width * k; i += blockDim.x) {
            const int button = i / width;
            const unsigned x = queue[start + i % width];
            const Value y = press(x, keys + 3 * (blockIdx.x * k + button));
            if (y >= 10000) continue;
            const unsigned bit = 1u << (y & 31);
            if (!(atomicOr(&visited[y >> 5], bit) & bit)) {
                queue[atomicAdd(&tail, 1)] = y;
                sum += y;
            }
        }
        __syncthreads();
        start = end;
        end = tail;
        __syncthreads();
    }
    sum = __reduce_add_sync(0xffffffffu, sum);
    if ((threadIdx.x & 31) == 0) atomicAdd(total, (Value)sum);
}
"""


class GpuSolver:
    """Reuse the same CuPy buffers and CUDA graphs for a fixed batch shape."""

    def __init__(self, batch, part):
        import cupy as cp
        import cupyx

        rows, width, _ = batch.shape
        self.host = cupyx.empty_pinned(batch.shape, dtype=np.int32)
        self.host[:] = batch
        self.result = cupyx.empty_pinned(1, dtype=np.uint64)
        self.stream = cp.cuda.Stream(non_blocking=True)
        runtime = cp.cuda.runtime
        with self.stream:
            self.keys = cp.empty(batch.shape, dtype=cp.int32)
            self.total = cp.empty(1, dtype=cp.uint64)
            self.kernel = cp.RawKernel(CUDA, "triples" if part == 1 else "search")
            args = (self.keys, np.int32(width))
            shared = 0
            if part == 1:
                count = (width + 1) ** 3
                slots = 1 << count.bit_length()
                if slots * 8 <= 48 * 1024:
                    shared = slots * 8
                    self.scratch = np.uint64(0)
                else:
                    self.scratch = cp.empty((rows, slots), dtype=cp.uint64)
                args += (np.int32(count), np.int32(slots), self.scratch)

            def run(upload):
                if upload:
                    runtime.memcpyAsync(
                        self.keys.data.ptr,
                        self.host.ctypes.data,
                        self.host.nbytes,
                        runtime.memcpyHostToDevice,
                        self.stream.ptr,
                    )
                self.total.fill(0)
                self.kernel((rows,), (256,), (*args, self.total), shared_mem=shared)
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

    def solve(self, batch=None):
        if batch is not None:
            if batch.shape != self.host.shape or batch.dtype != self.host.dtype:
                raise ValueError("Expected the same batch shape and dtype")
            self.host[:] = batch
        self.graphs[batch is not None].launch(self.stream)
        self.stream.synchronize()
        return self.result.item()


# The library paths below use only CuPy array operations, cuDF and
# pylibcugraph. No custom kernel source is compiled.


def key_tables(keys):
    """Per-key coefficients for press_ids, from an (n, 3) int64 key array."""
    import cupy as cp

    op, a, b = keys.T
    # Arithmetic keys compute (x * mul + add) // div. Others pass x through.
    mul = cp.where(op == APPEND, b, cp.where(op == MULTIPLY, a, 1))
    add = cp.where(op == APPEND, a, 0)
    div = cp.where(op == DIVIDE, a, cp.where(op == BACKSPACE, 10, 1))
    # Digit keys rebuild the display in decimal. Octal never matches a digit.
    digit = (op == OCTAL) | (op == REPLACE)
    base = cp.where(op == OCTAL, 8, 10)
    old = cp.where(op == REPLACE, a, -1)
    return mul, add, div, digit, base, old, b


def press_ids(x, kid, tables):
    """Press key kid[i] on display x[i] for flat int64 arrays."""
    import cupy as cp

    from gpu_ops import kernels

    mul, add, div, digit, base, old, new = tables
    y = kernels().arithmetic(x, mul[kid], add[kid], div[kid])
    # Only digit keys need the per-digit loop. Compact them first.
    i = cp.flatnonzero(digit[kid])
    if i.size:
        x, kid = x[i], kid[i]
        base, old, new = base[kid], old[kid], new[kid]
        z = cp.zeros_like(x)
        place = 1
        # Decimal never needs more digits than octal.
        for step in range(-(-int(x.max()).bit_length() // 3) or 1):
            # A zero display still shows one digit, which [0->b] replaces.
            x, z = kernels().digit_step(x, z, base, old, new, place, bool(step))
            place *= 10
        y[i] = z
    return y


def triples(batch, distinct):
    """Distinct (keypad, display) pairs within three presses.

    Only the distinct displays of each depth are pressed again, which is far
    fewer than all (k + 1)^3 sequences."""
    import cupy as cp

    rows, k, _ = batch.shape
    tables = key_tables(cp.asarray(batch, dtype=cp.int64).reshape(-1, 3))
    row = cp.arange(rows, dtype=cp.int64)
    x = cp.zeros(rows, dtype=cp.int64)
    found = [(row, x)]
    for _ in range(3):
        kid = (row[:, None] * k + cp.arange(k)).ravel()
        row, x = distinct(kid // k, press_ids(cp.repeat(x, k), kid, tables))
        found.append((row, x))
    return distinct(*map(cp.concatenate, zip(*found)))


def cupy_pairs(row, x):
    """Distinct pairs via one sorted int64 code per pair."""
    import cupy as cp

    span, top = (int(v) + 1 for v in cp.stack([x.max(), row.max()]).get())
    if span > np.iinfo(np.int64).max // top:
        raise OverflowError("Display values too large to pack with keypad ids")
    code = cp.unique(row * span + x)
    return code // span, code % span


def cudf_pairs(row, x):
    import cudf

    # Subsequent presses use the keypad column and never read the old index.
    frame = cudf.DataFrame({"row": row, "x": x}).drop_duplicates(ignore_index=True)
    return frame["row"].values, frame["x"].values


def cudf_solve(batch):
    return int(triples(batch, cudf_pairs)[1].sum())


def edges(batch):
    """Each display's destination for each key, in CSR order per keypad."""
    import cupy as cp

    rows, k, _ = batch.shape
    keys = cp.asarray(batch, dtype=cp.int64).reshape(-1, 3)
    # Few distinct buttons recur across keypads. Press each one on all
    # 10,000 displays once, then gather rows of that table per keypad.
    code = (keys[:, 0] * (LIMIT + 1) + keys[:, 1]) * (LIMIT + 1) + keys[:, 2]
    _, first, inverse = cp.unique(code, return_index=True, return_inverse=True)
    x = cp.tile(cp.arange(LIMIT, dtype=cp.int64), len(first))
    kid = cp.repeat(cp.arange(len(first)), LIMIT)
    y = press_ids(x, kid, key_tables(keys[first]))
    # An overflowing press leaves the display unchanged.
    table = cp.where(y < LIMIT, y, x).astype(cp.int32).reshape(-1, LIMIT)
    dst = table[inverse.reshape(rows, k)]
    dst += (cp.arange(rows, dtype=cp.int32) * LIMIT)[:, None, None]
    return dst.transpose(0, 2, 1).ravel()


def cupy_solve(batch, part):
    """Library-only CuPy: sorted pairs for Part 1, frontier BFS for Part 2."""
    import cupy as cp

    if part == 1:
        return int(triples(batch, cupy_pairs)[1].sum())
    rows, k, _ = batch.shape
    dst = edges(batch).reshape(-1, k)
    visited = cp.zeros(rows * LIMIT, dtype=cp.bool_)
    frontier = cp.arange(rows, dtype=cp.int32) * LIMIT
    visited[frontier] = True
    while frontier.size:
        # Scatter into a dense mask, which deduplicates without sorting.
        new = cp.zeros_like(visited)
        new[dst[frontier]] = True
        new &= ~visited
        visited |= new
        frontier = cp.flatnonzero(new)
    return int((cp.flatnonzero(visited) % LIMIT).sum())


class GraphSolver:
    """Build disjoint directed graphs, then start cuGraph BFS at each zero."""

    def __init__(self, batch):
        import cupy as cp
        import pylibcugraph as plc

        rows, k, _ = batch.shape
        dst = edges(batch).reshape(-1, k)
        # Most presses leave the display alone. Dropping those self-loops
        # roughly halves graph construction. Emit CSR directly.
        keep = dst != cp.arange(len(dst), dtype=cp.int32)[:, None]
        offsets = cp.zeros(len(dst) + 1, dtype=cp.int32)
        cp.cumsum(keep.sum(axis=1, dtype=cp.int32), out=offsets[1:])
        dst = dst[keep]
        self.starts = cp.arange(rows, dtype=cp.int32) * LIMIT
        self.handle = plc.ResourceHandle()
        props = plc.GraphProperties(is_symmetric=False, is_multigraph=True)
        self.graph = plc.SGGraph(
            self.handle, props, offsets, dst, input_array_format="CSR"
        )

    def solve(self):
        import cupy as cp
        import pylibcugraph as plc

        distance, _, vertex = plc.bfs(
            self.handle, self.graph, self.starts, False, LIMIT, False, False
        )
        # A reachable vertex has a simple path of at most 9,999 edges.
        reached = (distance >= 0) & (distance < LIMIT)
        return int(cp.where(reached, vertex % LIMIT, 0).sum(dtype=cp.int64))


def synthetic(rows, seed):
    """Vary operands across independent nine-button keypads of the same shape."""
    rng = random.Random(seed)
    result = []
    for _ in range(rows):
        a, b = rng.sample(range(1, 10), 2)
        x, y = rng.sample(range(1, 10), 2)
        u, v = rng.sample(range(2, 10), 2)
        d = rng.randint(2, 9)
        z = rng.randint(1, 9)
        result.append(
            parse(f"[oct] [{x}->{y}] [*{u}] [*{v}] [/{d}] [{a}] [bksp] [{b}] [0->{z}]")
        )
    return np.stack(result)


def benchmark(batch, part, expected, args):
    methods = {
        "numba": lambda: serial_batch(batch, part),
        "numba_parallel": lambda: parallel_batch(batch, part),
    }
    if len(batch) <= 4:
        methods["python"] = lambda: sum(python_solve(row, part) for row in batch)
    if args.gpu:
        solver = GpuSolver(batch, part)
        methods["cupy"] = lambda: solver.solve(batch)
        methods["cupy_resident"] = solver.solve
        methods["cupy_lib"] = lambda: cupy_solve(batch, part)
        if part == 1:
            methods["cudf"] = lambda: cudf_solve(batch)
        else:
            graph = GraphSolver(batch)
            methods["cugraph"] = lambda: GraphSolver(batch).solve()
            methods["cugraph_resident"] = graph.solve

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
    yield "example", parse(EXAMPLE)[None], 4268 if part == 1 else 35332647
    if args.input:
        keys = parse(args.input.read_text(encoding="ascii"))
        yield "input", keys[None], python_solve(keys, part)
    sizes = DEFAULT_SIZES if part == 1 else PART2_SIZES
    for size in sizes if args.sizes is None else args.sizes:
        batch = synthetic(size, args.seed)
        yield "synthetic", batch, serial_batch(batch, part)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, help="One list of bracketed buttons")
    parser.add_argument("--part", type=int, choices=(1, 2))
    parser.add_argument("--sizes", type=int, nargs="*")
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--repeats", type=int, default=11)
    parser.add_argument("--gpu", action="store_true")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.repeats < 1 or args.seed < 0 or any(n < 1 for n in args.sizes or []):
        parser.error(
            "Use positive batch sizes and repeat count and a nonnegative seed."
        )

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
            pylibcugraph=version("pylibcugraph-cu13"),
            cuda_driver=cp.cuda.runtime.driverGetVersion(),
            cuda_runtime=cp.cuda.runtime.runtimeGetVersion(),
        )
    print(env, flush=True)
    results = []
    for part in [args.part] if args.part else (1, 2):
        for label, batch, expected in workloads(args, part):
            samples = benchmark(batch, part, expected, args)
            times = {k: median(v) / 1000 for k, v in samples.items()}
            print(
                f"{label} {len(batch)} keypad(s)  Part {part} = {expected}", flush=True
            )
            print("  ".join(f"{k}={v:.3f} µs" for k, v in times.items()), flush=True)
            results.append(
                {
                    "case": label,
                    "part": part,
                    "keypads": len(batch),
                    "buttons": batch.shape[1],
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
