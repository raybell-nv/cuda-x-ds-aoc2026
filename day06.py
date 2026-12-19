# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = [
#   "numpy==2.4.6",
#   "numba==0.64.0",
#   "scipy==1.18.1",
# ]
# ///
"""Recover positions in a square grid. Use uv run benchmarks.py --day 6 for CUDA."""

import argparse
import json
import platform
import random
import re
from importlib.metadata import version
from math import isqrt
from pathlib import Path
from statistics import median
from time import perf_counter_ns

import numba
import numpy as np
from numba import njit

EXAMPLE = "7-8\n6-9,8\n1-4,6\n5-7,6,2\n9-2,4\n3-1\n8-3"
EXAMPLE_ANCHORS = ((11, 20), (10, 22), (12, 20))
ANCHORS = ((47, 30), (29, 59), (56, 35))
DEFAULT_SIZES = (9, 21, 81, 161, 321, 641)
WARMUPS = 3


def parse(text):
    """Pack an odd square grid, removing duplicate wires and densifying IDs.

    Check counts and degrees here. The algorithms assume the promised grid
    topology, as a degree sequence alone cannot determine the wiring.
    """
    wires = {}
    for line in text.strip().splitlines():
        if not re.fullmatch(r"[0-9]+-[0-9]+(,[0-9]+)*", line):
            raise ValueError("Expected one ID followed by a dash and neighbor IDs")
        label, neighbors = line.split("-")
        u = int(label)
        for v in map(int, neighbors.split(",")):
            if u == v:
                raise ValueError("Self-loop in wiring list")
            wires[min(u, v), max(u, v)] = None
    if not wires:
        raise ValueError("Expected a wiring list")
    ids, dense = np.unique(np.asarray(list(wires), dtype=np.int64), return_inverse=True)
    edges = dense.reshape(-1, 2).astype(np.int32)
    side = isqrt(len(ids))
    if side % 2 == 0 or side * side != len(ids) or len(edges) != 2 * side * (side - 1):
        raise ValueError("Expected a complete odd square grid")
    counts = np.bincount(np.bincount(edges.ravel()), minlength=5)
    if counts.tolist() != [0, 0, 4, 4 * (side - 2), (side - 2) ** 2]:
        raise ValueError("Unexpected number of neighbors in a square grid")
    return ids, edges


@njit
def query_indices(ids, target):
    indices = np.empty(4, dtype=np.int32)
    for i in range(4):
        label = i + 1 if i < 3 else target
        j = np.searchsorted(ids, label)
        if j == len(ids) or ids[j] != label:
            raise ValueError("Missing an anchor or target ID")
        indices[i] = j
    return indices


@njit
def align(distances, anchors):
    """Try both axis orders and both signs per axis, relative to ID 1."""
    # Neighboring corners give distances x + y and span - x + y.
    # Subtract the origin first so that span and any translation cancel.
    delta = np.empty((4, 2), dtype=np.int64)
    for i in range(4):
        a = distances[0, i] - distances[0, 0]
        b = distances[1, i] - distances[1, 0]
        delta[i, 0] = (a - b) // 2
        delta[i, 1] = (a + b) // 2
    x, y = anchors[0]
    answer = (0, 0)
    found = False
    for axis in (0, 1):
        for sx in (-1, 1):
            for sy in (-1, 1):
                if (x + sx * delta[1, axis], y + sy * delta[1, 1 - axis]) != anchors[1]:
                    continue
                if (x + sx * delta[2, axis], y + sy * delta[2, 1 - axis]) != anchors[2]:
                    continue
                pos = (x + sx * delta[3, axis], y + sy * delta[3, 1 - axis])
                if found and pos != answer:
                    raise ValueError("Ambiguous orientation")
                found, answer = True, pos
    if not found:
        raise ValueError("The anchors do not fit the wiring")
    return answer


@njit
def adjacency(n, edges):
    neighbors = np.empty((n, 4), dtype=np.int32)
    degree = np.zeros(n, dtype=np.int32)
    for i in range(len(edges)):
        u, v = edges[i]
        neighbors[u, degree[u]] = v
        neighbors[v, degree[v]] = u
        degree[u] += 1
        degree[v] += 1
    return neighbors, degree


@njit
def diagonal(neighbors, degree, steps):
    """Step across a unit square. Exclude its two side vertices on the next step."""
    u = 0
    while degree[u] != 2:
        u += 1
    a = b = -1
    for _ in range(steps):
        left = right = -1
        for i in range(degree[u]):
            v = neighbors[u, i]
            if v != a and v != b:
                left, right = right, v
        a, b = left, right
        if a < 0:
            raise ValueError("Missing forward neighbors")
        nxt = -1
        for i in range(degree[a]):
            v = neighbors[a, i]
            if v != u:
                for j in range(degree[b]):
                    if neighbors[b, j] == v:
                        nxt = v
        if nxt < 0:
            raise ValueError("Missing grid square")
        u = nxt
    return u


@njit
def bfs(neighbors, degree, starts):
    n = len(degree)
    dist = np.full(n, -1, np.int32)
    queue = np.empty(n, np.int32)
    end = len(starts)
    for i in range(end):
        queue[i] = starts[i]
        dist[starts[i]] = 0
    for i in range(n):
        if i == end:
            raise ValueError("Disconnected grid")
        v = queue[i]
        for j in range(degree[v]):
            w = neighbors[v, j]
            if dist[w] == -1:
                dist[w] = dist[v] + 1
                queue[end] = w
                end += 1
    return dist


@njit
def traverse(neighbors, degree, span, query):
    corners = np.flatnonzero(degree == 2)
    first = bfs(neighbors, degree, corners[:1])
    for i in range(1, 4):
        if first[corners[i]] == span:
            second = bfs(neighbors, degree, corners[i : i + 1])
            return np.vstack((first[query], second[query]))
    raise ValueError("No adjacent corner found")


@njit
def project(neighbors, degree, span, query):
    """Number the perimeter and project each query onto it along a grid line."""
    border = np.full(len(degree), -1, dtype=np.int32)
    u = 0
    while degree[u] != 2:
        u += 1
    previous = -1
    for t in range(4 * span):
        if border[u] >= 0:
            raise ValueError("Incomplete perimeter")
        border[u] = t
        for j in range(degree[u]):
            v = neighbors[u, j]
            if v != previous and degree[v] < 4:
                previous, u = u, v
                break

    result = np.empty((2, 4), dtype=np.int32)
    for i in range(4):
        u = query[i]
        previous = -1
        depth = 0
        while degree[u] == 4:
            # A turn closes a square. A straight step shares only u with
            # the previous point, so there is no other common neighbor.
            for v in neighbors[u]:
                if v == previous:
                    continue
                if previous >= 0:
                    turn = False
                    for j in range(degree[v]):
                        w = neighbors[v, j]
                        if w != u and w in neighbors[previous]:
                            turn = True
                            break
                    if turn:
                        continue
                previous, u = u, v
                break
            depth += 1
            if depth > span:
                raise ValueError("No straight path to boundary")
        result[0, i] = border[u]
        result[1, i] = depth
    return result


@njit
def from_border(projection, span, anchors):
    """Convert perimeter offset and distance inward to two corner distances."""
    distances = np.empty((2, 4), dtype=np.int32)
    for i in range(4):
        side, along = divmod(projection[0, i], span)
        depth = projection[1, i]
        if not 0 <= side < 4 or not 0 <= depth < span:
            raise ValueError("No straight path to grid perimeter")
        if side == 0:
            x, y = along, depth
        elif side == 1:
            x, y = span - depth, along
        elif side == 2:
            x, y = span - along, span - depth
        else:
            x, y = depth, span - along
        distances[0, i] = x + y
        distances[1, i] = span - x + y
    return align(distances, anchors)


def cpu_solve(ids, edges, part, anchors=ANCHORS, target=2026, *, walk=True):
    neighbors, degree = adjacency(len(ids), edges)
    side = isqrt(len(ids))
    if part == 1:
        if walk:
            index = diagonal(neighbors, degree, side // 2)
        else:
            index = bfs(neighbors, degree, np.flatnonzero(degree == 2)).argmax()
        return int(ids[index])
    query = query_indices(ids, target)
    if walk:
        projection = project(neighbors, degree, side - 1, query)
        return from_border(projection, side - 1, anchors)
    return align(traverse(neighbors, degree, side - 1, query), anchors)


def scipy_solve(ids, edges, part, anchors=ANCHORS, target=2026):
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import dijkstra

    n = len(ids)
    src = edges.ravel()
    dst = edges[:, ::-1].ravel()
    graph = csr_matrix((np.ones(len(src), np.uint8), (src, dst)), shape=(n, n))
    corners = np.flatnonzero(np.diff(graph.indptr) == 2)
    if part == 1:
        distance = dijkstra(graph, indices=corners, unweighted=True, min_only=True)
        return int(ids[distance.argmax()])
    query = query_indices(ids, target)
    first = dijkstra(graph, indices=corners[0], unweighted=True)
    other = corners[first[corners] == isqrt(n) - 1][0]
    second = dijkstra(graph, indices=other, unweighted=True)
    return align(np.stack((first[query], second[query])).astype(np.int32), anchors)


class GraphSolver:
    """Run cuGraph BFS on the undirected grid, with both directions stored."""

    def __init__(self, ids, edges, part, anchors=ANCHORS, target=2026):
        import cupy as cp
        import pylibcugraph as plc

        self.ids, self.part, self.anchors = ids, part, anchors
        pairs = cp.asarray(edges)
        src = pairs.ravel()
        dst = pairs[:, ::-1].ravel()
        self.corners = cp.flatnonzero(cp.bincount(src) == 2).astype(cp.int32)
        if part == 2:
            self.query = cp.asarray(query_indices(ids, target))
        self.handle = plc.ResourceHandle()
        props = plc.GraphProperties(is_symmetric=True, is_multigraph=False)
        self.graph = plc.SGGraph(self.handle, props, src, dst, renumber=False)

    def distances(self, sources):
        import cupy as cp
        import pylibcugraph as plc

        distance, _, vertex = plc.bfs(
            self.handle,
            self.graph,
            sources,
            False,
            2 * isqrt(len(self.ids)),
            False,
            False,
        )
        ordered = cp.empty_like(distance)
        ordered[vertex] = distance
        return ordered

    def solve(self):
        import cupy as cp

        if self.part == 1:
            return int(self.ids[self.distances(self.corners).argmax().item()])
        first = self.distances(self.corners[:1])
        # Of the other three corners, the two closest are adjacent.
        idx = first[self.corners[1:]].argmin().item() + 1
        second = self.distances(self.corners[idx : idx + 1])
        return align(
            cp.stack((first[self.query], second[self.query])).get(), self.anchors
        )


CUDA = r"""
extern "C" __global__ void connect(const int2* edges, int m, int* degree, int* adj) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= m) return;
    const int2 e = edges[i];
    adj[4*e.x + atomicAdd(&degree[e.x], 1)] = e.y;
    adj[4*e.y + atomicAdd(&degree[e.y], 1)] = e.x;
}

extern "C" __global__ void corners(int n, const int* degree, int* c) {
    const int v = blockIdx.x * blockDim.x + threadIdx.x;
    if (v < n && degree[v] == 2) c[1 + atomicAdd(c, 1)] = v;
}

// The two forward neighbors of a diagonal point share exactly one other
// neighbor. Step onto it, excluding the two vertices just used.
extern "C" __global__ void diagonal(const int* adj, const int* c, int steps, int* out) {
    int u = c[1], a = -1, b = -1;
    for (int i = 0; i < steps; ++i) {
        int left = -1, right = -1;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int v = adj[4*u + j];
            if (v >= 0 && v != a && v != b) { left = right; right = v; }
        }
        a = left; b = right;
        if (a < 0) { u = -1; break; }
        int next = -1;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int v = adj[4*a + j];
            #pragma unroll
            for (int k = 0; k < 4; ++k)
                if (v >= 0 && v != u && adj[4*b + k] == v) next = v;
        }
        u = next;
        if (u < 0) break;
    }
    out[0] = u;
}

// Walk both halves of the perimeter, starting from the same corner. Four
// other warps concurrently project the four query points onto the boundary.
extern "C" __global__ void project(const int* adj, const int* c, int span,
                                   const int* query, int* border, int* out) {
    const int task = threadIdx.x / 32;
    int u = 0, depth = 0;
    if ((threadIdx.x & 31) == 0 && task < 2) {
        int prev = c[1];
        u = adj[4 * prev + task];
        if (task == 0) border[prev] = 0;
        for (int t = 1; u >= 0 && t < 2 * span + task; ++t) {
            border[u] = task == 0 ? t : 4 * span - t;
            int next = -1;
            #pragma unroll
            for (int j = 0; j < 3; ++j) {
                const int v = adj[4*u + j];
                if (v >= 0 && v != prev && adj[4*v+3] < 0) next = v;
            }
            prev = u;
            u = next;
        }
    } else if ((threadIdx.x & 31) == 0) {
        u = query[task - 2];
        int prev = -1;
        while (u >= 0 && depth < span && adj[4*u + 3] >= 0) {
            int next = -1;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int v = adj[4*u + j];
                if (v == prev) continue;
                bool turn = false;
                if (prev >= 0) {
                    #pragma unroll
                    for (int k = 0; k < 4; ++k) {
                        const int w = adj[4*v + k];
                        #pragma unroll
                        for (int m = 0; m < 4; ++m)
                            turn |= w != u && w == adj[4*prev + m];
                    }
                }
                if (!turn) next = v;
            }
            prev = u;
            u = next;
            ++depth;
        }
    }
    __syncthreads();
    if ((threadIdx.x & 31) == 0 && task >= 2) {
        out[task - 2] = u >= 0 ? border[u] : -1;
        out[task + 2] = depth;
    }
}

// Three corners suffice: one of the other two must be adjacent to the first.
// Each block traverses a separate graph distance array, one layer at a time.
extern "C" __global__ void traverse(const int* adj, const int* c, int n,
                                    int* distances, int* queues) {
    int* dist = distances + blockIdx.x * n;
    int* queue = queues + blockIdx.x * n;
    __shared__ int tail;
    if (threadIdx.x == 0) {
        tail = 1;
        queue[0] = c[1 + blockIdx.x];
        dist[queue[0]] = 0;
    }
    __syncthreads();
    int start = 0, end = 1, depth = 0;
    while (start < end) {
        ++depth;
        for (int i = threadIdx.x; i < 4*(end-start); i += blockDim.x) {
            const int u = queue[start + i/4];
            const int v = adj[4*u + (i & 3)];
            if (v >= 0 && atomicCAS(dist + v, -1, depth) == -1)
                queue[atomicAdd(&tail, 1)] = v;
        }
        __syncthreads();
        start = end;
        end = tail;
        __syncthreads();
    }
}

extern "C" __global__ void gather(const int* dist, const int* c, int n, int span,
                                  const int* query, int* out) {
    const int i = threadIdx.x;
    const int second = dist[c[2]] == span ? 1 : 2;
    out[i] = dist[query[i]];
    out[4+i] = dist[n*second + query[i]];
}
"""


class GpuSolver:
    """Replay a CuPy graph for fresh edge lists or the last built adjacency."""

    def __init__(self, ids, edges, part, anchors=ANCHORS, target=2026, *, walk=True):
        import cupy as cp
        import cupyx

        self.walk = walk
        self.part, self.anchors, self.target = part, anchors, target
        self.host = cupyx.empty_pinned(edges.shape, dtype=np.int32)
        self.query = cupyx.empty_pinned(4, dtype=np.int32)
        self.result = cupyx.empty_pinned((2, 4) if part == 2 else (1,), dtype=np.int32)
        self.stage(ids, edges)
        n, m = len(ids), len(edges)
        size, side = np.int32(n), isqrt(n)
        self.stream = cp.cuda.Stream(non_blocking=True)
        runtime = cp.cuda.runtime
        with self.stream:
            self.edges = cp.empty(edges.shape, dtype=cp.int32)
            self.degree = cp.empty(n, dtype=cp.int32)
            self.adj = cp.empty((n, 4), dtype=cp.int32)
            self.corners = cp.empty(5, dtype=cp.int32)
            self.indices = cp.empty(4, dtype=cp.int32)
            self.out = cp.empty(self.result.shape, dtype=cp.int32)
            if part == 2 and walk:
                self.border = cp.empty(n, dtype=cp.int32)
            elif part == 2:
                self.dist = cp.empty((3, n), dtype=cp.int32)
                self.queues = cp.empty_like(self.dist)
            self.kernels = {
                name: cp.RawKernel(CUDA, name)
                for name in (
                    "connect",
                    "corners",
                    "diagonal",
                    "project",
                    "traverse",
                    "gather",
                )
            }

            def upload(src, dst):
                runtime.memcpyAsync(
                    dst.data.ptr,
                    src.ctypes.data,
                    src.nbytes,
                    runtime.memcpyHostToDevice,
                    self.stream.ptr,
                )

            def run(build):
                if build:
                    upload(self.host, self.edges)
                    if part == 2:
                        upload(self.query, self.indices)
                    self.degree.fill(0)
                    self.adj.fill(-1)
                    self.corners.fill(0)
                    self.kernels["connect"](
                        ((m + 127) // 128,),
                        (128,),
                        (self.edges, np.int32(m), self.degree, self.adj),
                    )
                    self.kernels["corners"](
                        ((n + 127) // 128,), (128,), (size, self.degree, self.corners)
                    )
                if part == 1:
                    self.kernels["diagonal"](
                        (1,),
                        (1,),
                        (self.adj, self.corners, np.int32(side // 2), self.out),
                    )
                elif walk:
                    self.border.fill(-1)
                    self.kernels["project"](
                        (1,),
                        (192,),
                        (
                            self.adj,
                            self.corners,
                            np.int32(side - 1),
                            self.indices,
                            self.border,
                            self.out,
                        ),
                    )
                else:
                    self.dist.fill(-1)
                    self.kernels["traverse"](
                        (3,),
                        (256,),
                        (self.adj, self.corners, size, self.dist, self.queues),
                    )
                    self.kernels["gather"](
                        (1,),
                        (4,),
                        (
                            self.dist,
                            self.corners,
                            size,
                            np.int32(side - 1),
                            self.indices,
                            self.out,
                        ),
                    )
                runtime.memcpyAsync(
                    self.result.ctypes.data,
                    self.out.data.ptr,
                    self.result.nbytes,
                    runtime.memcpyDeviceToHost,
                    self.stream.ptr,
                )

            run(True)
            self.stream.synchronize()
            self.graphs = {}
            for build in (False, True):
                self.stream.begin_capture()
                run(build)
                self.graphs[build] = self.stream.end_capture()

    def stage(self, ids, edges):
        if edges.shape != self.host.shape or edges.dtype != self.host.dtype:
            raise ValueError("Expected the same edge array shape and dtype")
        self.ids = ids
        self.host[:] = edges
        if self.part == 2:
            self.query[:] = query_indices(ids, self.target)

    def solve(self, ids=None, edges=None):
        if ids is not None:
            self.stage(ids, edges)
        self.graphs[ids is not None].launch(self.stream)
        self.stream.synchronize()
        if self.part == 1:
            if self.result[0] < 0:
                raise ValueError("Missing grid square")
            return int(self.ids[self.result[0]])
        if self.walk:
            return from_border(self.result, isqrt(len(self.ids)) - 1, self.anchors)
        return align(self.result, self.anchors)


def synthetic(side, seed):
    """Shuffle both the point labels and wires. Retain ground truth for validation."""
    rng = np.random.default_rng(seed)
    ids = np.arange(1, side * side + 1, dtype=np.int64)
    ids[-1] = max(ids[-1], 2026)
    points = query_indices(ids, 2026)
    while True:
        grid = rng.permutation(len(ids)).astype(np.int32).reshape(side, side)
        # Rotate and translate the original grid before recording the anchors.
        inverse = np.argsort(grid.ravel())
        coords = [(17 - int(i // side), 29 + int(i % side)) for i in inverse[points]]
        (x, y), (a, b), (u, v) = coords[:3]
        if (a - x) * (v - y) != (u - x) * (b - y):
            break
    src = np.concatenate((grid[:, :-1].ravel(), grid[:-1].ravel()))
    dst = np.concatenate((grid[:, 1:].ravel(), grid[1:].ravel()))
    edges = np.column_stack((src, dst))
    edges.sort(axis=1)
    rng.shuffle(edges)
    center = int(ids[grid[side // 2, side // 2]])
    return ids, edges, tuple(coords[:3]), 2026, (center, coords[3])


def workloads(args):
    yield "example", *parse(EXAMPLE), EXAMPLE_ANCHORS, 7, (6, (12, 22))
    if args.input:
        ids, edges = parse(args.input.read_text(encoding="ascii"))
        expected = tuple(
            scipy_solve(ids, edges, p) if p in args.parts else None for p in (1, 2)
        )
        yield "input", ids, edges, ANCHORS, 2026, expected
    for side in args.sizes:
        yield "synthetic", *synthetic(side, args.seed)


def benchmark(ids, edges, part, anchors, target, expected, args):
    problem = (ids, edges, part, anchors, target)
    methods = {
        "scipy": lambda: scipy_solve(*problem),
        "numba_bfs": lambda: cpu_solve(*problem, walk=False),
    }
    methods["numba_walk"] = lambda: cpu_solve(*problem)
    if args.gpu:
        solver = GpuSolver(*problem)
        graph = GraphSolver(*problem)
        methods.update(
            cupy=lambda: solver.solve(ids, edges),
            cupy_resident=solver.solve,
            cugraph=lambda: GraphSolver(*problem).solve(),
            cugraph_resident=graph.solve,
        )
        if part == 2:
            direct = GpuSolver(*problem, walk=False)
            methods["cupy_bfs"] = lambda: direct.solve(ids, edges)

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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, help="An undirected wiring list")
    parser.add_argument("--part", type=int, choices=(1, 2))
    parser.add_argument("--sizes", type=int, nargs="*", default=DEFAULT_SIZES)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--repeats", type=int, default=11)
    parser.add_argument("--gpu", action="store_true")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    args.parts = (args.part,) if args.part else (1, 2)
    if (
        args.repeats < 1
        or args.seed < 0
        or any(n < 3 or n % 2 == 0 for n in args.sizes)
    ):
        parser.error("Use odd grid sizes ≥ 3, positive repeats and a nonnegative seed.")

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
        "scipy": version("scipy"),
        "cpu_threads": numba.get_num_threads(),
    }
    if args.gpu:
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
    print(env, flush=True)
    results = []
    for label, ids, edges, anchors, target, expected in workloads(args):
        side = isqrt(len(ids))
        for part in args.parts:
            answer = expected[part - 1]
            samples = benchmark(ids, edges, part, anchors, target, answer, args)
            times = {k: median(v) / 1000 for k, v in samples.items()}
            print(f"{label} {side} × {side}  Part {part} = {answer}", flush=True)
            print("  ".join(f"{k}={v:.3f} µs" for k, v in times.items()), flush=True)
            results.append(
                {
                    "case": label,
                    "part": part,
                    "height": side,
                    "width": side,
                    "vertices": len(ids),
                    "edges": len(edges),
                    "answer": answer,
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
