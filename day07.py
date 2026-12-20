# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["numpy==2.4.6", "numba==0.64.0"]
# ///
"""Isolate a target coordinate in sparse equations. Run benchmarks.py for CUDA."""

import argparse
import json
import platform
import re
from collections import defaultdict
from fractions import Fraction
from importlib.metadata import version
from pathlib import Path
from statistics import median
from time import perf_counter_ns

import numba
import numpy as np
from numba import njit, prange

EXAMPLE = """A is at 10606,13707
B is +17,-161 from A
C is -91,+60 from D
E is at 10379,13888
G is +0,-0 from H
SHOVEL is between F and C
F is at 9960,13817
D is between E and B"""

# The public example has no X. Here two points share a midpoint, so neither
# endpoint has to be determined to recover X.
REVERSE = """K is +9,+9 from X
K is between L and R
P is between L and R
P is at 21,33"""
TARGETS = ("SHOVEL", "X")
WARMUPS = 3
DEFAULT_SIZES = (4, 16, 64, 256, 1024)
PATTERN = (
    r"^([A-Z]+) is (?:at ([+-]?[0-9]+),([+-]?[0-9]+)"
    r"|([+-]?[0-9]+),([+-]?[0-9]+) from ([A-Z]+)"
    r"|between ([A-Z]+) and ([A-Z]+))$"
)


def parse(text, target):
    """Keep all equations connected to target. Give it index 0.

    A row [a, b, c, x, y] describes A = (x,y), A - B = (x,y) or
    2A - B - C = 0. Absent names use -1. Multiple rows may define A.
    """
    rows = []
    links = defaultdict(list)
    for line in text.strip().splitlines():
        match = re.fullmatch(PATTERN, line)
        if not match:
            raise ValueError(f"Invalid instruction: {line!r}")
        a, x, y, dx, dy, parent, left, right = match.groups()
        b, c = parent or left, right
        for name in (a, b, c):
            if name:
                links[name].append(len(rows))
        rows.append((a, b, c, int(x or dx or 0), int(y or dy or 0)))
    if target not in links:
        raise ValueError(f"Unknown target: {target}")
    todo, seen, keep = [target], {target}, set()
    for v in todo:
        for i in links[v]:
            if i not in keep:
                keep.add(i)
                for name in rows[i][:3]:
                    if name and name not in seen:
                        seen.add(name)
                        todo.append(name)
    ids = {name: i for i, name in enumerate([target] + sorted(seen - {target}))}
    packed = [
        (ids[a], ids.get(b, -1), ids.get(c, -1), x, y)
        for i, (a, b, c, x, y) in enumerate(rows)
        if i in keep
    ]
    return np.asarray(packed, dtype=np.int32), len(ids)


def gpu_parse(text, target):
    """cuDF extraction and encoding, then weak connectivity via CuPy/cuGraph."""
    import cudf
    import cupy as cp
    from cupyx.scipy.sparse import csr_matrix
    from cupyx.scipy.sparse.csgraph import connected_components

    data = cudf.Series(text.strip().splitlines()).str.extract(PATTERN)
    a, x, y, dx, dy, parent, left, right = (data[k] for k in data.columns)
    if a.isna().any():
        raise ValueError("Invalid instruction")
    names = cudf.concat([a, parent.fillna(left), right], ignore_index=True)
    ids, labels = cudf.factorize(names, sort=True)
    index = int(labels.get_loc(target))
    a, b, c = ids.astype(cp.int32).reshape(3, -1)
    x = x.fillna(dx).fillna("0").astype("int32").values
    y = y.fillna(dy).fillna("0").astype("int32").values
    # Self-edges keep isolated anchors in the graph.
    src = cp.concatenate([a, a])
    dst = cp.concatenate([cp.where(b < 0, a, b), cp.where(c < 0, a, c)])
    graph = csr_matrix(
        (cp.ones(src.size, cp.float32), (src, dst)), shape=(len(labels),) * 2
    )
    _, groups = connected_components(graph, directed=True, connection="weak")
    keep = groups == groups[index]
    keep[index] = False
    mapping = cp.cumsum(keep, dtype=cp.int32)
    n = int(mapping[-1].item()) + 1
    mapping[index] = 0
    keep[index] = True
    packed = cp.column_stack(
        (
            mapping[a],
            cp.where(b < 0, -1, mapping[b]),
            cp.where(c < 0, -1, mapping[c]),
            x,
            y,
        )
    )
    return packed[keep[a]].get(), n


def exact(rows, n):
    """Sparse rational elimination, pivoting on the requested point last.

    Any remaining free variables need not be assigned. A pivot for column 0
    with no other columns proves that its two coordinates are unique.
    """
    pivots = {}
    for a, b, c, x, y in rows.tolist():
        row = {a: Fraction(2 if c >= 0 else 1)}
        for v in (b, c):
            if v >= 0:
                row[v] = row.get(v, Fraction(0)) - 1
                if not row[v]:
                    del row[v]
        x, y = Fraction(x), Fraction(y)
        while row:
            k = min(row, key=lambda v: v or n)
            f = row[k]
            if k not in pivots:
                pivots[k] = ({v: w / f for v, w in row.items()}, x / f, y / f)
                break
            previous, px, py = pivots[k]
            for v, w in previous.items():
                row[v] = row.get(v, 0) - f * w
                if not row[v]:
                    del row[v]
            x -= f * px
            y -= f * py
        else:
            if x or y:
                raise ValueError("Inconsistent equations")
    if 0 not in pivots:
        raise ValueError("Target coordinates are not uniquely determined")
    return pivots[0][1:]


@njit
def eliminate(rows, n):
    """Find weights w so A.T @ w selects just label 0. Return w @ [x,y]."""
    count = np.zeros(n, np.int32)
    incident = np.zeros(n, np.int32)
    for i in range(len(rows)):
        for j in range(3):
            v = rows[i, j]
            if v >= 0:
                count[v] += 1
                incident[v] ^= i
    queue = np.empty(n, np.int32)
    tail = 0
    for v in range(n):
        if count[v] == 1:
            queue[tail] = v
            tail += 1
    need = np.zeros(n, np.float64)
    need[0] = 1.0
    x = y = 0.0
    head = 0
    while head < tail:
        u = queue[head]
        head += 1
        if count[u] == 0:
            continue
        # XOR cancels each removed row ID. The sole remaining row must
        # provide all of label u's outstanding coefficient.
        i = incident[u]
        factor = 2 if rows[i, 2] >= 0 else 1
        w = need[u] / (factor if rows[i, 0] == u else -1)
        x += w * rows[i, 3]
        y += w * rows[i, 4]
        for j in range(3):
            v = rows[i, j]
            if v >= 0:
                need[v] -= w * (factor if j == 0 else -1)
                count[v] -= 1
                incident[v] ^= i
                if count[v] == 1:
                    queue[tail] = v
                    tail += 1
    for v in range(n):
        if need[v] != 0:
            raise ValueError(
                "Could not isolate target by eliminating single occurrences"
            )
    return x, y


def cpu_solve(rows, n):
    return eliminate(rows, n)


@njit
def serial(batch, n):
    out = np.empty((len(batch), 2), np.float64)
    for i in range(len(batch)):
        out[i, 0], out[i, 1] = eliminate(batch[i], n)
    return out


@njit(parallel=True)
def parallel(batch, n):
    out = np.empty((len(batch), 2), np.float64)
    for i in prange(len(batch)):
        out[i, 0], out[i, 1] = eliminate(batch[i], n)
    return out


CUDA = r"""
// Each block solves one independent system. Each label enters the queue
// at most once. Two singletons can point to the same row, so claim it once.
extern "C" __global__
void isolate(const int *rows, int m, int n, double *out) {
    rows += blockIdx.x * m * 5;
    out += 2 * blockIdx.x;
    extern __shared__ double need[];
    int *count = reinterpret_cast<int *>(need+n);
    int *incident = count+n, *queue = incident+n, *claimed = queue+n;
    __shared__ int tail, failed;
    const int tid = threadIdx.x;
    if (tid == 0) {
        tail = failed = 0;
        out[0] = out[1] = 0;
    }
    for (int v=tid; v<n; v+=blockDim.x) {
        need[v] = (v == 0);
        count[v] = incident[v] = 0;
    }
    __syncthreads();
    for (int i=tid; i<m; i+=blockDim.x) {
        claimed[i] = 0;
        for (int j=0; j<3; ++j) {
            int v = rows[5*i+j];
            if (v < 0) break;
            atomicAdd(count+v, 1);
            atomicXor(incident+v, i+1);
        }
    }
    __syncthreads();
    for (int v=tid; v<n; v+=blockDim.x)
        if (count[v]==1) queue[atomicAdd(&tail,1)] = v;
    double x=0, y=0;
    int start = 0;
    while (true) {
        __syncthreads();
        const int end = tail;
        if (start == end) break;
        __syncthreads();
        for (int k=start+tid; k<end; k+=blockDim.x) {
            const int u = queue[k];
            const int i = atomicAdd(incident+u,0)-1;
            if (i < 0 || atomicCAS(claimed+i,0,1) != 0) continue;
            const int *row = rows + 5*i;
            const int factor = row[2] < 0 ? 1 : 2;
            const double w = need[u] / (row[0]==u ? factor : -1);
            x += w * row[3];
            y += w * row[4];
            for (int j=0; j<3; ++j) {
                const int v = row[j];
                if (v < 0) break;
                atomicAdd(need+v, j==0 ? -factor*w : w);
                atomicXor(incident+v, i+1);
                if (atomicSub(count+v,1)==2) queue[atomicAdd(&tail,1)] = v;
            }
        }
        start = end;
    }
    for (int v=tid; v<n; v+=blockDim.x)
        if (need[v]!=0) atomicExch(&failed,1);
    for (int delta=16; delta>0; delta>>=1) {
        x += __shfl_down_sync(0xffffffff,x,delta);
        y += __shfl_down_sync(0xffffffff,y,delta);
    }
    if ((tid & 31)==0) {
        atomicAdd(out,x);
        atomicAdd(out+1,y);
    }
    __syncthreads();
    if (tid==0 && failed) out[0] = out[1] = __longlong_as_double(0x7ff8000000000000LL);
}
"""


class GpuSolver:
    """Replay one solve per system, including the return of every coordinate."""

    def __init__(self, batch, n):
        import cupy as cp
        import cupyx

        size, m, _ = batch.shape
        shared = 20 * n + 4 * m
        if shared > cp.cuda.Device().attributes["MaxSharedMemoryPerBlock"] - 8:
            raise ValueError("This system exceeds the kernel's shared memory budget")
        self.host = cupyx.empty_pinned(batch.shape, dtype=np.int32)
        self.host[:] = batch
        self.result = cupyx.empty_pinned((size, 2), dtype=np.float64)
        self.stream = cp.cuda.Stream(non_blocking=True)
        self.kernel = cp.RawKernel(CUDA, "isolate")
        with self.stream:
            self.rows = cp.empty(batch.shape, cp.int32)
            self.out = cp.empty(self.result.shape, cp.float64)
            rt = cp.cuda.runtime

            def launch(upload):
                if upload:
                    rt.memcpyAsync(
                        self.rows.data.ptr,
                        self.host.ctypes.data,
                        self.host.nbytes,
                        rt.memcpyHostToDevice,
                        self.stream.ptr,
                    )
                self.kernel(
                    (size,),
                    (64,),
                    (self.rows, np.int32(m), np.int32(n), self.out),
                    shared_mem=shared,
                )
                rt.memcpyAsync(
                    self.result.ctypes.data,
                    self.out.data.ptr,
                    self.result.nbytes,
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

    def solve(self, batch=None):
        if batch is not None:
            if batch.shape != self.host.shape or batch.dtype != self.host.dtype:
                raise ValueError("Expected the same shape and dtype")
            self.host[:] = batch
        self.graphs[batch is not None].launch(self.stream)
        self.stream.synchronize()
        return self.result


class LibrarySolver:
    """Peel all systems at once with CuPy gathers and cupyx.scatter_add.

    Label and row IDs are global across the batch, so each array operation
    covers every system. Each round claims the sole remaining row of every
    label that occurs once, the same wavefronts as the kernel. A label's
    count and the sum of its remaining row IDs replace the kernel's XOR.
    """

    def __init__(self, batch, n):
        import cupy as cp

        self.cp = cp
        self.n = n
        self.rows = cp.asarray(batch)

    def solve(self, batch=None):
        cp = self.cp
        from cupyx import scatter_add

        if batch is not None:
            if batch.shape != self.rows.shape or batch.dtype != self.rows.dtype:
                raise ValueError("Expected the same shape and dtype")
            self.rows.set(batch)
        size, m, _ = self.rows.shape
        rows = self.rows.reshape(-1, 5)
        # Absent names point at one extra sink label. Its count never reaches 1.
        sink = size * self.n
        system = cp.arange(size * m, dtype=cp.int32) // m
        local = rows[:, :3]
        labels = cp.where(local < 0, sink, local + (system * self.n)[:, None])
        coef = cp.where(local < 0, 0.0, -1.0)
        coef[:, 0] = cp.where(local[:, 2] < 0, 1.0, 2.0)
        flat = labels.ravel()
        count = cp.bincount(flat, minlength=sink + 1).astype(cp.int32)
        count[sink] = 1 << 30
        # Float sums of row IDs are exact far beyond any batch that fits.
        ids = cp.arange(size * m, dtype=cp.float64)
        row_sum = cp.bincount(flat, weights=cp.repeat(ids, 3), minlength=sink + 1)
        need = cp.zeros(sink + 1, cp.float64)
        need[:sink : self.n] = 1.0
        weight = cp.zeros(size * m, cp.float64)
        owner = cp.empty(size * m, cp.int32)
        frontier = cp.flatnonzero(count[:sink] == 1)
        while frontier.size:
            row = row_sum[frontier].astype(cp.int32)
            # Two singletons can share a row. One claims it and the other's
            # updates go to the sink.
            order = cp.arange(frontier.size, dtype=cp.int32)
            owner[row] = order
            keep = owner[row] == order
            touched = cp.where(keep[:, None], labels[row], sink)
            c = coef[row]
            pivot = cp.where(labels[row, 0] == frontier, c[:, 0], -1.0)
            w = need[frontier] / pivot
            w *= keep
            scatter_add(weight, row, w)
            scatter_add(need, touched, -w[:, None] * c)
            scatter_add(count, touched, -1)
            scatter_add(row_sum, touched, -(row[:, None] + 0.0))
            touched = touched.ravel()
            frontier = touched[count[touched] == 1]
        xy = (weight.reshape(size, m, 1) * rows[:, 3:].reshape(size, m, 2)).sum(1)
        failed = (need[:sink].reshape(size, self.n) != 0).any(axis=1)
        return cp.where(failed[:, None], cp.nan, xy).get()


def synthetic(part, size, seed):
    """Build shuffled systems from known answers, with fresh coordinates and wiring.

    Part 1 is a binary tree with offsets. For Part 2, insert equal midpoints
    with unknown endpoints and reverse some offsets. The target remains fixed.
    """
    import random

    rng = random.Random(seed)
    depth, offsets, pairs = (6, 26, 0) if part == 1 else (7, 215, 102)
    tree_size = 2 ** (depth + 1) - 1
    m = tree_size + offsets + 2 * pairs
    n = m + pairs
    batch = np.empty((size, m, 5), np.int32)
    answers = np.empty((size, 2), np.int64)
    for k in range(size):
        # Generate outward from the target. Two equal midpoints introduce
        # three new names with just two equations, leaving one free choice.
        x, y = rng.randrange(10000, 16000), rng.randrange(10000, 16000)
        answers[k] = x, y
        shifted = set(rng.sample(range(1, tree_size), offsets - 1))
        shifted.add(0)
        shared = set(rng.sample(range(tree_size), pairs))
        work = [(0, x, y)]
        rows = []
        nxt = 1
        for i, (u, x, y) in enumerate(work):
            if i in shifted:
                dx, dy = rng.randint(-300, 300), rng.randint(-300, 300)
                if part == 2 and (i == 0 or rng.randrange(2)):
                    rows.append((nxt, u, -1, dx, dy))
                else:
                    rows.append((u, nxt, -1, -dx, -dy))
                u = nxt
                nxt += 1
                x += dx
                y += dy
            if i in shared:
                rows.append((u, nxt + 1, nxt + 2, 0, 0))
                rows.append((nxt, nxt + 1, nxt + 2, 0, 0))
                u = nxt
                nxt += 3
            if i < tree_size // 2:
                dx, dy = rng.randint(-300, 300), rng.randint(-300, 300)
                rows.append((u, nxt, nxt + 1, 0, 0))
                work.extend(((nxt, x - dx, y - dy), (nxt + 1, x + dx, y + dy)))
                nxt += 2
            else:
                rows.append((u, -1, -1, x, y))
        assert nxt == n
        rng.shuffle(rows)
        batch[k] = rows
    return batch, n, answers


def timings(methods, check, repeats):
    samples = {}
    for name, fn in methods.items():
        values = []
        for _ in range(repeats + WARMUPS):
            start = perf_counter_ns()
            result = fn()
            elapsed = perf_counter_ns() - start
            check(name, result)
            values.append(elapsed)
        samples[name] = values[WARMUPS:]
    return {
        "median_us": {k: median(v) / 1000 for k, v in samples.items()},
        "samples_ns": samples,
    }


def prepare(text, target, args):
    rows, n = parse(text, target)
    methods = {"python": lambda: parse(text, target)}
    if args.gpu:
        methods["cudf"] = lambda: gpu_parse(text, target)

    def check(name, result):
        packed, count = result
        if count != n or not np.array_equal(packed, rows):
            raise AssertionError(f"{name} produced different equations")

    return rows, n, timings(methods, check, args.repeats)


def benchmark(case, part, batch, n, answers, args):
    methods = {
        "numba": lambda: serial(batch, n),
        "numba_parallel": lambda: parallel(batch, n),
    }
    if args.gpu:
        solver = GpuSolver(batch, n)
        methods["cupy"] = lambda: solver.solve(batch)
        methods["cupy_resident"] = solver.solve
        library = LibrarySolver(batch, n)
        methods["cupy_lib"] = lambda: library.solve(batch)
        methods["cupy_lib_resident"] = library.solve

    def check(name, result):
        if not np.array_equal(result, answers):
            raise AssertionError(
                f"{name} {part=} disagreed with known coordinates: {result[:2]}, {answers[:2]}"
            )

    timing = timings(methods, check, args.repeats)
    row = {
        "case": case,
        "part": part,
        "systems": len(batch),
        "equations": batch.shape[1],
        "locations": n,
        **timing,
    }
    if case != "synthetic":
        row["answer"] = answers[0].tolist()
    else:
        row["coordinate_sums"] = answers.sum(axis=0).tolist()
    times = "  ".join(f"{k}={v:.3f}" for k, v in timing["median_us"].items())
    print(
        f"{case} x{len(batch)} Part {part} {row.get('answer', '')} µs: {times}",
        flush=True,
    )
    return row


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
            pylibcugraph=version("pylibcugraph-cu13"),
            cuda_driver=cp.cuda.runtime.driverGetVersion(),
            cuda_runtime=cp.cuda.runtime.runtimeGetVersion(),
        )
    return env


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path)
    parser.add_argument("--part", type=int, choices=(1, 2))
    parser.add_argument(
        "--sizes",
        nargs="*",
        type=int,
        default=DEFAULT_SIZES,
        help="Independent systems per synthetic batch",
    )
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--gpu", action="store_true")
    parser.add_argument("--repeats", type=int, default=11)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.repeats < 1 or any(s < 1 for s in args.sizes) or args.seed < 0:
        parser.error("Use positive repeats and batch sizes and a nonnegative seed")
    report = {
        "environment": environment(args.gpu),
        "seed": args.seed,
        "warmups": WARMUPS,
        "repeats": args.repeats,
        "results": [],
    }
    print(report["environment"], flush=True)
    parts = (args.part,) if args.part else (1, 2)
    for part in parts:
        example, answer = (
            (EXAMPLE, (10185, 13797)) if part == 1 else (REVERSE, (12, 24))
        )
        rows, n = parse(example, TARGETS[part - 1])
        assert exact(rows, n) == answer
        report["results"].append(
            benchmark("example", part, rows[None], n, np.array([answer]), args)
        )
    if args.input:
        text = args.input.read_text(encoding="ascii")
        for part in parts:
            rows, n, prep = prepare(text, TARGETS[part - 1], args)
            result = exact(rows, n)
            if any(v.denominator != 1 for v in result):
                raise ValueError(f"Expected integer final coordinates, found {result}")
            expected = np.array([[int(v) for v in result]])
            print(f"Input preparation Part {part} µs: {prep['median_us']}", flush=True)
            row = benchmark("input", part, rows[None], n, expected, args)
            row["preparation"] = prep
            report["results"].append(row)
    for size in args.sizes:
        for part in parts:
            batch, n, answers = synthetic(part, size, args.seed)
            report["results"].append(
                benchmark("synthetic", part, batch, n, answers, args)
            )
    if args.output:
        args.output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
