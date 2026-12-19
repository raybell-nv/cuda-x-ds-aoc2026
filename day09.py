# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["numpy==2.4.6", "numba==0.64.0"]
# ///
"""Repair circuit traces. Run benchmarks.py --day 9 for the CUDA comparisons."""

import argparse
import json
import platform
from importlib.metadata import version
from pathlib import Path
from statistics import median
from time import perf_counter_ns

import numba
import numpy as np
from numba import njit, prange

EXAMPLE = "...#..\n......\nF...F.\nL..7..\n......\n...#.."
COMPLETE = "F-7#F7\nL7|FJ|\nFJLJFJ\nL7F7L7\nFJ|L7|\nL-J#LJ"
# Fix the outside of each block so the seams are known before propagation.
BLOCK = "F-7#F7\nL....|\nF...FJ\nL..7.7\nF....|\nL-J#LJ"
BLOCK_PARTIAL = "F-7#F7\nL..FJ|\nF..JFJ\nL..7L7\nF..L7|\nL-J#LJ"
# Bits clockwise from north. Opposite directions differ by two.
MASK = {"#": 0, ".": 15, "|": 5, "-": 10, "F": 6, "7": 12, "L": 3, "J": 9}
COST = np.array([0, 0, 0, 11, 0, 2, 5, 0, 0, 13, 3, 0, 7, 0, 0, 0], np.uint8)
COUNT = np.array([i.bit_count() for i in range(16)], np.uint8)
DEFAULT_SIZES = (24, 48, 96, 192, 384, 768)
WARMUPS = 3


def parse(text):
    lines = text.splitlines()
    if not lines or not lines[0] or any(len(s) != len(lines[0]) for s in lines):
        raise ValueError("Expected a nonempty rectangular board")
    try:
        return np.array([[MASK[c] for c in row] for row in lines], dtype=np.uint8)
    except KeyError as exc:
        raise ValueError(f"Unknown tile {exc}") from exc


@njit(inline="always")
def enqueue(i, possible, required, queued, queue, tail):
    # A tile enters the queue at most once. Its two links cannot change.
    if not queued[i] and (COUNT[possible[i]] <= 2 or COUNT[required[i]] >= 2):
        queue[tail] = i
        queued[i] = True
        return tail + 1
    return tail


@njit
def repair(board, part):
    """Propagate each fixed tile once. Pair the open ends of each forced path."""
    h, w = board.shape
    pitch = w + 2
    delta = (-pitch, 1, pitch, -1)
    n = (h + 2) * pitch
    possible = np.zeros(n, np.uint8)
    possible.reshape(h + 2, pitch)[1:-1, 1:-1] = board
    required = np.zeros(n, np.uint8)
    queued = np.zeros(n, np.bool_)
    done = np.zeros(n, np.bool_)
    queue = np.empty(board.size, np.int32)
    mate = np.arange(n if part == 2 else 0, dtype=np.int32)
    head = tail = total = edges = score = 0

    for y in range(h):
        for x in range(w):
            i = (y + 1) * pitch + x + 1
            if not possible[i]:
                continue
            total += 1
            allowed = int(possible[i])
            for d in range(4):
                if not possible[i + delta[d]]:
                    allowed &= ~(1 << d)
            if COUNT[allowed] < 2:
                raise ValueError("Trace has fewer than two possible neighbors")
            possible[i] = allowed
            tail = enqueue(i, possible, required, queued, queue, tail)

    while head < tail:
        i = queue[head]
        head += 1
        need, allow = required[i], possible[i]
        mask = need if COUNT[need] == 2 else allow
        if COUNT[mask] != 2 or need & ~allow or COUNT[need] > 2:
            raise ValueError("Incompatible trace directions")
        possible[i] = mask
        done[i] = True
        score += int(COST[mask]) * (i // pitch + 1000 * (i % pitch - 1))
        for d in range(4):
            j = i + delta[d]
            if done[j] or not possible[j]:
                continue
            opposite = 1 << (d ^ 2)
            if not mask & (1 << d):
                possible[j] &= ~opposite
            else:
                required[j] |= opposite
                if part == 2:
                    # Joining i to j leaves a and b as the two open ends.
                    a, b = mate[i], mate[j]
                    edges += 1
                    if a == j and edges != total:
                        raise ValueError("A circuit closed too early")
                    mate[a], mate[b] = b, a
                    # A new one-edge path has no optional closing edge.
                    if edges < total - 1 and not done[a] and not done[b]:
                        for k in range(4):
                            if a + delta[k] == b:
                                possible[a] &= ~(1 << k)
                                possible[b] &= ~(1 << (k ^ 2))
                                tail = enqueue(
                                    a, possible, required, queued, queue, tail
                                )
                                tail = enqueue(
                                    b, possible, required, queued, queue, tail
                                )
            tail = enqueue(j, possible, required, queued, queue, tail)
    if part == 2 and (total == 0 or edges != total or head != total):
        raise ValueError("The single-loop deductions did not resolve this board")
    return score, possible.reshape(h + 2, pitch)[1:-1, 1:-1]


def solve(board, part):
    if part not in (1, 2):
        raise ValueError("Expected part 1 or 2")
    return repair(board, part)[0]


@njit(parallel=True)
def parallel_solve(board, part):
    """Resolve local clues by rows on a validated board, then join paths if needed."""
    h, w = board.shape
    a = np.zeros((h + 2, w + 2), np.uint8)
    a[1:-1, 1:-1] = board
    b = np.zeros_like(a)
    while True:
        changed = 0
        for row in prange(h):
            y = row + 1
            for x in range(1, w + 1):
                tile = a[y, x]
                if tile == 15:
                    north, east = a[y - 1, x], a[y, x + 1]
                    south, west = a[y + 1, x], a[y, x - 1]
                    # An unknown neighbor allows a link but never demands one.
                    allowed = ((north & 4) | (east & 8)) >> 2 | (
                        (south & 1) | (west & 2)
                    ) << 2
                    unknown = (
                        (north == 15)
                        | ((east == 15) << 1)
                        | ((south == 15) << 2)
                        | ((west == 15) << 3)
                    )
                    need = allowed & ~unknown
                    if COUNT[need] == 2:
                        tile = need
                    elif COUNT[allowed] == 2:
                        tile = allowed
                    changed += tile != 15
                b[y, x] = tile
        a, b = b, a
        if not changed:
            break
    if part == 2:
        return repair(a[1:-1, 1:-1], 2)[0]
    score = 0
    for row in prange(h):
        for col in range(w):
            score += int(COST[a[row + 1, col + 1]]) * (1 + row + 1000 * col)
    return score


def synthetic(size, rng):
    """Join repaired six-by-six circuits along a tree of neighboring blocks."""
    n = size // 6
    complete = np.tile(parse(COMPLETE), (n, n))
    partial = np.tile(parse(BLOCK_PARTIAL), (n, n))
    damaged = np.tile(parse(BLOCK), (n, n))
    # Toggle all four edges of a square across each seam. Two parallel
    # segments become two bridges, merging the cycles without a junction.
    toggle = np.array([[6, 12], [3, 9]], np.uint8)
    for r in range(n):
        for c in range(n):
            if not (r or c):
                continue
            left = c and (not r or rng.integers(2))
            y, x = (6 * r + 4, 6 * c - 1) if left else (6 * r - 1, 6 * c + 4)
            for b in (damaged, partial, complete):
                b[y : y + 2, x : x + 2] ^= toggle
    return damaged, partial, complete


CUDA = r"""
#include <cooperative_groups.h>
namespace cg = cooperative_groups;
using Byte = unsigned char;
__device__ __constant__ int cost[16] = {0,0,0,11,0,2,5,0,0,13,3,0,7,0,0,0};

// Return -1 for the exterior, including left and right row boundaries.
__device__ int neighbor(int i, int d, int w, int n) {
    if (d == 0) return i < w ? -1 : i-w;
    if (d == 1) return (i+1)%w == 0 ? -1 : i+1;
    if (d == 2) return i+w >= n ? -1 : i+w;
    return i%w == 0 ? -1 : i-1;
}

// One pass reads an immutable snapshot. At convergence both buffers agree.
// Keep the last sweep that changed anything on the device.
extern "C" __global__ void propagate(Byte* src, Byte* dst, int w, int n,
                                     int* status, int* parent) {
    auto grid = cg::this_grid();
    int id = blockIdx.x * blockDim.x + threadIdx.x;
    int step = blockDim.x * gridDim.x;
    for (int i=id; i<n; i+=step) parent[i] = i;
    for (int sweep=1; ; ++sweep) {
        int changed=0;
        for (int i=id; i<n; i+=step) {
            int m=src[i], allowed=m, need=0;
            if (m) {
                #pragma unroll
                for (int d=0; d<4; ++d) {
                    int j=neighbor(i,d,w,n);
                    int v=j<0 ? 0 : src[j];
                    if (!(v & (1<<(d^2)))) allowed &= ~(1<<d);
                    else if (cost[v]) need |= 1<<d;
                }
                if (__popc(allowed)<2 || (need & ~allowed) || __popc(need)>2)
                    atomicOr(status+1, 2);
                if (__popc(need)==2) allowed=need;
            }
            dst[i]=allowed;
            changed |= allowed!=m;
        }
        if (__syncthreads_or(changed) && !threadIdx.x) atomicMax(status, sweep);
        grid.sync();
        __shared__ int again;
        if (!threadIdx.x) again = atomicAdd(status, 0) >= sweep;
        __syncthreads();
        if (!again) break;
        Byte* swap=src; src=dst; dst=swap;
    }
}

__device__ int root(int* p, int a) {
    while (true) {
        int b=atomicAdd(p+a,0);
        if (a==b) return a;
        int c=atomicAdd(p+b,0);
        if (c!=b) atomicCAS(p+a,b,c);
        a=c;
    }
}

// Union the two endpoints of each forced edge. Roots only move down.
extern "C" __global__ void connect(const Byte* board, int w, int n, int* p) {
    for (int i=blockIdx.x*blockDim.x+threadIdx.x; i<n; i+=blockDim.x*gridDim.x) {
        int m=board[i];
        if (!cost[m]) continue;
        for (int bits=m; bits; bits&=bits-1) {
            int j=neighbor(i,__ffs(bits)-1,w,n);
            if (j<0 || (j<i && cost[board[j]])) continue;
            while (true) {
                int a=root(p,i), b=root(p,j);
                if (a==b) break;
                int hi=max(a,b), lo=min(a,b);
                if (atomicCAS(p+hi,hi,lo)==hi) break;
            }
        }
    }
}

// mode 0 scores the partial board. Modes 1 and 2 use union-find and cuGraph.
extern "C" __global__ void finish(const Byte* src, Byte* dst, int w, int n,
                                  int* p, int mode, int* status, unsigned long long* sum) {
    unsigned long long subtotal=0;
    int flags=0, low=n, high=-1;
    for (int i=blockIdx.x*blockDim.x+threadIdx.x; i<n; i+=blockDim.x*gridDim.x) {
        int m=src[i];
        if (!m) continue;
        subtotal += (unsigned long long)cost[m]*(1LL+i/w+1000LL*(i%w));
        if (!mode) continue;
        int a = mode==1 ? root(p,i) : p[i];
        low=min(low,a);
        high=max(high,a);
        if (cost[m]) continue;
        flags |= 4;
        int allowed=m;
        for (int bits=m; bits; bits&=bits-1) {
            int d=__ffs(bits)-1, j=neighbor(i,d,w,n);
            if (j<0 || cost[src[j]]) continue;
            int b = mode==1 ? root(p,j) : p[j];
            if (a==b) allowed &= ~(1<<d);
        }
        if (allowed!=m) flags |= 1;
        if (__popc(allowed)<2) flags |= 2;
        dst[i]=allowed;
    }
    for (int d=16; d; d/=2) subtotal+=__shfl_down_sync(0xffffffff,subtotal,d);
    low=__reduce_min_sync(0xffffffff,low);
    high=__reduce_max_sync(0xffffffff,high);
    flags=__reduce_or_sync(0xffffffff,flags);
    if (!(threadIdx.x%32)) {
        atomicAdd(sum,subtotal);
        if (flags) atomicOr(status+1,flags);
        if (mode) {
            atomicMin(status+2,low);
            atomicMax(status+3,high);
        }
    }
}
"""


class Gpu:
    """Reuse device storage across solves of boards of the same shape."""

    def __init__(self, shape):
        import cupy as cp

        self.cp = cp
        self.shape = shape
        n = int(np.prod(shape))
        self.dims = (np.int32(shape[1]), np.int32(n))
        self.launch = (((n + 127) // 128,), (128,))
        self.original, self.work, self.tmp = (cp.empty(n, cp.uint8) for _ in range(3))
        self.parents = cp.empty(n, cp.int32)
        self.summary = cp.empty(3, cp.uint64)
        self.status = self.summary[:2].view(cp.int32)
        self.init = cp.array([0, 0, n, -1, 0, 0], cp.int32)
        mod = cp.RawModule(
            code=CUDA, options=("-std=c++17",), enable_cooperative_groups=True
        )
        self.local = mod.get_function("propagate")
        self.connect = mod.get_function("connect")
        self.finish = mod.get_function("finish")
        self.handle = None

    def upload(self, board):
        if board.shape != self.shape:
            raise ValueError("Unexpected board dimensions")
        self.original.set(board.ravel())

    def components(self):
        """Construct a symmetric edge list, including both ends of forced links."""
        import pylibcugraph as plc

        cp = self.cp
        if self.handle is None:
            self.handle = plc.ResourceHandle()
            self.props = plc.GraphProperties(is_symmetric=True, is_multigraph=False)
            self.vertices = cp.arange(self.work.size, dtype=cp.int32)
            self.cost = cp.asarray(COST)
        # Interior unknowns can still be endpoints of a known tile's edge.
        fixed = cp.where(self.cost[self.work] > 0, self.work, 0)
        w = self.shape[1]
        x = cp.flatnonzero((fixed[:-1] & 2) | (fixed[1:] & 8)).astype(cp.int32)
        y = cp.flatnonzero((fixed[:-w] & 4) | (fixed[w:] & 1)).astype(cp.int32)
        src = cp.concatenate((x, y, x + 1, y + w))
        dst = cp.concatenate((x + 1, y + w, x, y))
        graph = plc.SGGraph(
            self.handle,
            self.props,
            src,
            dst,
            vertices_array=self.vertices,
            renumber=False,
        )
        vertices, labels = plc.weakly_connected_components(
            self.handle, graph, None, None, None, None, False
        )
        self.parents[vertices] = labels

    def solve(self, board, part, *, cugraph=False):
        if part not in (1, 2):
            raise ValueError("Expected part 1 or 2")
        if board is not None:
            self.upload(board)
        self.work[:] = self.original
        mode = np.int32(0 if part == 1 else 2 if cugraph else 1)
        self.passes = []
        while True:
            self.summary.view(self.cp.int32)[:] = self.init
            self.local(
                *self.launch,
                (self.work, self.tmp, *self.dims, self.status, self.parents),
            )
            if part == 2:
                if cugraph:
                    self.components()
                else:
                    self.connect(*self.launch, (self.tmp, *self.dims, self.parents))
            self.finish(
                *self.launch,
                (
                    self.tmp,
                    self.work,
                    *self.dims,
                    self.parents,
                    mode,
                    self.status,
                    self.summary[2:],
                ),
            )
            result = self.summary.get()
            sweeps, flags, lo, hi = result[:2].view(np.int32)
            self.passes.append(int(sweeps) + 1)
            if flags & 2:
                raise ValueError("Incompatible trace directions")
            if flags & 1:
                continue
            if part == 2 and (flags & 4 or lo != hi):
                raise ValueError("No single circuit deduced")
            return int(result[2])


def check_circuit(masks, original):
    """Walk the entire cycle once, checking reciprocal links and unchanged clues."""
    if not np.all((original == 15) | (original == masks)):
        raise AssertionError("Repair changed a clue")
    if not np.all((original == 0) | (COST[masks] > 0)):
        raise AssertionError("Unresolved traces")
    board = np.pad(masks, 1)
    w = board.shape[1]
    step = (-w, 1, w, -1)
    flat = board.ravel()
    start = int(np.flatnonzero(flat)[0])
    first_mask = int(flat[start])
    pos = start
    entry = 0
    for _ in range(np.count_nonzero(original)):
        m = int(flat[pos])
        if not m or (entry and not m & entry):
            raise AssertionError("Broken path or premature cycle")
        flat[pos] = 0
        d = (m ^ entry).bit_length() - 1
        pos += step[d]
        entry = 1 << (d ^ 2)
    if pos != start or not first_mask & entry:
        raise AssertionError("Circuit does not close")


def benchmark(board, part, gpu, expected, solution, repeats):
    methods = {
        "numba": lambda: solve(board, part),
        "numba_parallel": lambda: parallel_solve(board, part),
    }
    if gpu:
        methods.update(
            cupy=lambda: gpu.solve(board, part),
            cupy_resident=lambda: gpu.solve(None, part),
        )
        if part == 2:
            methods["cugraph"] = lambda: gpu.solve(board, 2, cugraph=True)
    samples = {}
    for name, method in methods.items():
        values = []
        for _ in range(WARMUPS + repeats):
            start = perf_counter_ns()
            actual = method()
            elapsed = perf_counter_ns() - start
            if actual != expected:
                raise AssertionError(f"{name}: {actual} != {expected}")
            values.append(elapsed)
        samples[name] = values[WARMUPS:]
        if not name.startswith("numba"):
            np.testing.assert_array_equal(
                COST[gpu.work.get().reshape(board.shape)], COST[solution]
            )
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
            pylibcugraph=version("pylibcugraph-cu13"),
            cuda_driver=cp.cuda.runtime.driverGetVersion(),
            cuda_runtime=cp.cuda.runtime.runtimeGetVersion(),
        )
    return env


def workloads(args):
    yield "example", parse(EXAMPLE), None, None
    if args.input:
        yield "input", parse(args.input.read_text(encoding="ascii")), None, None
    rng = np.random.default_rng(args.seed)
    for size in args.sizes:
        yield "synthetic", *synthetic(size, rng)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path)
    parser.add_argument("--part", type=int, choices=(1, 2))
    parser.add_argument(
        "--sizes",
        nargs="*",
        type=int,
        default=DEFAULT_SIZES,
        help="Side lengths of synthetic boards, in multiples of six",
    )
    parser.add_argument("--repeats", type=int, default=11)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--gpu", action="store_true")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.repeats < 1 or args.seed < 0 or any(x < 6 or x % 6 for x in args.sizes):
        parser.error(
            "Use positive repeats, a nonnegative seed and positive multiples of six"
        )
    report = {
        "environment": environment(args.gpu),
        "seed": args.seed,
        "warmups": WARMUPS,
        "repeats": args.repeats,
        "results": [],
    }
    print(report["environment"], flush=True)
    for case, board, partial, complete in workloads(args):
        gpu = Gpu(board.shape) if args.gpu else None
        for part in (args.part,) if args.part else (1, 2):
            answer, solution = repair(board, part)
            if case == "example" and answer != (290521, 662985)[part - 1]:
                raise AssertionError("Wrong example answer")
            if case == "synthetic":
                np.testing.assert_array_equal(
                    COST[solution], COST[partial if part == 1 else complete]
                )
            if part == 2:
                check_circuit(solution, board)
            timing = benchmark(board, part, gpu, answer, solution, args.repeats)
            h, w = board.shape
            row = {
                "case": case,
                "height": h,
                "width": w,
                "part": part,
                "answer": answer,
                "traces": int(np.count_nonzero(board)),
                "known": int(np.count_nonzero(COST[solution])),
                **timing,
            }
            if gpu:
                row["sweeps_per_round"] = gpu.passes
            report["results"].append(row)
            print(
                case,
                board.shape,
                part,
                answer,
                row["known"],
                timing["median_us"],
                flush=True,
            )
    if args.output:
        args.output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
