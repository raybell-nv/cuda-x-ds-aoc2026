# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["numpy==2.4.6", "numba==0.64.0", "scipy==1.18.1"]
# ///
"""Cross a recursively tiled maze using the routes between its doorways."""

import argparse
import json
import platform
import re
from importlib.metadata import version
from pathlib import Path
from statistics import median
from time import perf_counter_ns

import numba
import numpy as np
from numba import njit, prange

EXAMPLE = """Room "T":

92tt9
2929t
TTt2T
ttt29
99t9t

##.##
##..#
..#..
#...#
##.##


Room "t":

t9tt9
9t2tt
t9t9t
tt22t
9tt29

##.##
##..#
..#..
#..##
##.##


Room "9":

92229
ttt9t
t2ttt
t9t29
9tt9t

##.##
###.#
..#..
#.###
##.##


Room "2":

92299
222t2
222t2
9t222
29229

##.##
#..##
..#..
##..#
##.##"""
LEVELS = 9  # The initial T template, followed by eight recursive expansions.
SIZES = (1, 8, 64, 512, 4096, 32768)
WARMUPS = 3


def parse(text):
    """Number T first. Check the centered doors required by the compression."""
    rooms = {}
    for block in re.split(r"\n{3,}", text.replace("\r\n", "\n").strip()):
        name, layout, floor = block.split("\n\n")
        match = re.fullmatch(r'Room "(.)":', name)
        if not match or match[1] in rooms:
            raise ValueError("Expected unique room names")
        rooms[match[1]] = layout.splitlines(), floor.splitlines()
    if "T" not in rooms:
        raise ValueError("Missing room T")
    names = ["T", *sorted(rooms.keys() - {"T"})]
    ids = {c: i for i, c in enumerate(names)}
    n = len(rooms["T"][0])
    if n < 3 or n % 2 == 0:
        raise ValueError("Expected odd room width")
    tiles = np.empty((len(names), n, n), np.int32)
    floors = np.empty_like(tiles, dtype=np.bool_)
    wall = "#" * (n // 2) + "." + "#" * (n // 2)
    for i, c in enumerate(names):
        layout, floor = rooms[c]
        for grid in (layout, floor):
            if len(grid) != n or any(len(row) != n for row in grid):
                raise ValueError("Expected square diagrams of equal size")
        if set("".join(layout)) - ids.keys():
            raise ValueError("Unknown child room")
        if set("".join(floor)) - set("#."):
            raise ValueError("Expected walls and floors")
        for edge in (
            floor[0],
            floor[-1],
            "".join(row[0] for row in floor),
            "".join(row[-1] for row in floor),
        ):
            if edge != wall:
                raise ValueError("Expected one centered opening on each wall")
        tiles[i] = [[ids[ch] for ch in row] for row in layout]
        floors[i] = [[ch == "." for ch in row] for row in floor]
    return tiles, floors


@njit
def _boundary(n, side, offset):
    # N, E, S, W. Opposite sides differ by two.
    return (offset, offset * n + n - 1, n * (n - 1) + offset, offset * n)[side]


@njit
def _neighbor(n, cell, side):
    y, x = divmod(cell, n)
    if (y == 0, x == n - 1, y == n - 1, x == 0)[side]:
        return -1
    return cell + (-n, 1, n, -1)[side]


@njit
def floor_distances(floors):
    """Shortest walking distances between the four doors of each base room."""
    rooms, n, _ = floors.shape
    out = np.full((rooms, 4, 4), -1, np.int64)
    queue = np.empty(n * n, np.int32)
    dist = np.empty(n * n, np.int32)
    for r in range(rooms):
        grid = floors[r].ravel()
        for a in range(4):
            dist.fill(-1)
            queue[0] = _boundary(n, a, n // 2)
            dist[queue[0]] = 0
            head, tail = 0, 1
            while head < tail:
                u = queue[head]
                head += 1
                for b in range(4):
                    v = _neighbor(n, u, b)
                    if v >= 0 and grid[v] and dist[v] < 0:
                        dist[v] = dist[u] + 1
                        queue[tail] = v
                        tail += 1
            for b in range(4):
                out[r, a, b] = dist[_boundary(n, b, n // 2)]
    return out


@njit
def _routes(tiles, distances):
    """Trace each exterior port through a tree of connected child components.

    A state records the cell and incoming side. From there we can take any
    reachable exit except the incoming door. A revisit means this compression
    cannot guarantee a unique route. Check even the off-center exterior ports.
    """
    rooms, n, _ = tiles.shape
    # Allocate one row per connected pair. Row 1 is always T east-west.
    ids = np.zeros((rooms, 4, 4), np.int32)
    if distances[0, 1, 3] < 0:
        raise ValueError("Missing base T crossing")
    ids[0, 1, 3] = ids[0, 3, 1] = 1
    count = 1
    for r in range(rooms):
        for a in range(4):
            for b in range(a + 1, 4):
                if distances[r, a, b] >= 0 and not ids[r, a, b]:
                    count += 1
                    ids[r, a, b] = ids[r, b, a] = count

    paths = np.zeros((count + 1, 4 * n * n), np.int32)
    lengths = np.zeros(count + 1, np.int32)
    prev = np.empty(4 * n * n, np.int32)
    queue = np.empty_like(prev)
    for r in range(rooms):
        grid = tiles[r].ravel()
        for start in range(4):
            for offset in range(n):
                prev.fill(-1)
                root = _boundary(n, start, offset) * 4 + start
                prev[root] = root
                queue[0] = root
                head, tail = 0, 1
                while head < tail:
                    state = queue[head]
                    head += 1
                    u, entry = divmod(state, 4)
                    for exit_side in range(4):
                        if not ids[grid[u], entry, exit_side]:
                            continue
                        v = _neighbor(n, u, exit_side)
                        if v >= 0:
                            nxt = 4 * v + (exit_side ^ 2)
                            if prev[nxt] >= 0:
                                raise ValueError(
                                    "Cycle reachable from an exterior door"
                                )
                            prev[nxt] = state
                            queue[tail] = nxt
                            tail += 1
                            continue

                        if offset != n // 2 or u != _boundary(n, exit_side, n // 2):
                            raise ValueError(
                                "A noncentral doorway connects to another opening"
                            )
                        if start >= exit_side:
                            continue
                        row = ids[r, start, exit_side]
                        if not row or lengths[row]:
                            raise ValueError("New or ambiguous doorway connection")
                        cur, side = state, exit_side
                        while True:
                            p, incoming = divmod(cur, 4)
                            paths[row, lengths[row]] = ids[grid[p], incoming, side]
                            lengths[row] += 1
                            if cur == root:
                                break
                            side = incoming ^ 2
                            cur = prev[cur]
    if not lengths[1]:
        raise ValueError("Room T has no crossing")

    # A connection can disappear (e.g. the example's T loses its north
    # door). If no surviving path uses it, the same routes work forever.
    active = np.cumsum(lengths > 0)
    if active[-1] > 255:
        raise ValueError("More than 255 active doorway pairs")
    routes = np.zeros((active[-1], lengths.max()), np.uint8)
    costs = np.zeros(active[-1] + 1, np.int64)
    for r in range(rooms):
        for a in range(4):
            for b in range(a + 1, 4):
                row = ids[r, a, b]
                if not lengths[row]:
                    continue
                costs[active[row]] = distances[r, a, b] + 1
                for i in range(lengths[row]):
                    child = paths[row, i]
                    if not lengths[child]:
                        raise ValueError("A child route changes on the next expansion")
                    routes[active[row] - 1, i] = active[child]
    return routes, costs


def prepare(tiles, floors):
    distances = floor_distances(floors)
    routes, costs = _routes(tiles, distances)
    return distances, routes[None], costs[None]


def check_range(routes, costs, levels):
    if levels < 1 or int(costs.max()) * routes.shape[2] ** levels >= 2**63:
        raise OverflowError("Cannot guarantee signed 64-bit distances")


def reference(routes, costs, levels):
    """Evaluate with unbounded Python integers."""
    paths = routes.tolist()
    x = costs.tolist()
    for _ in range(levels):
        x = [0] + [sum(x[j] for j in row) for row in paths]
    return x[1] - 1


def _batch(routes, costs, levels):
    batch, rows, width = routes.shape
    out = np.empty(batch, np.int64)
    for i in prange(batch):
        x = costs[i].copy()
        y = np.empty_like(x)
        y[0] = 0
        for level in range(levels):
            # The outermost template only needs T's east-west crossing.
            for a in range(1 if level == levels - 1 else rows):
                total = 0
                for j in range(width):
                    total += x[routes[i, a, j]]
                y[a + 1] = total
            x, y = y, x
        out[i] = x[1] - 1
    return out


serial = njit(_batch)
parallel = njit(parallel=True)(_batch)


def solve(text, expansions=8):
    if expansions < 0:
        raise ValueError("Expected a nonnegative expansion count")
    _, routes, costs = prepare(*parse(text))
    check_range(routes, costs, expansions + 1)
    return int(serial(routes, costs, expansions + 1)[0])


def synthetic(size, seed):
    """Independent route tables matching the scale of the input, no room text."""
    rng = np.random.default_rng(seed)
    lengths = rng.integers(19, 40, (size, 72, 1), dtype=np.uint8)
    routes = rng.integers(1, 73, (size, 72, 39), dtype=np.uint8)
    routes[np.arange(39, dtype=np.uint8) >= lengths] = 0
    costs = 2 * rng.integers(9, 36, (size, 73), dtype=np.int64) + 1
    costs[:, 0] = 0
    return routes, costs


def array_solve(xp, routes, costs, levels):
    """Gather the child lengths for each route, then sum its steps."""
    batch = xp.arange(len(costs), dtype=xp.int32)[:, None, None]
    indices = None
    if xp is not np:
        dtype = xp.int32 if costs.size < 1 << 31 else xp.int64
        indices = routes.astype(dtype) + batch.astype(dtype, copy=False) * costs.shape[1]
    for level in range(levels):
        rows = routes[:, :1] if level == levels - 1 else routes
        if indices is None:
            total = costs[batch, rows].sum(axis=2)
        else:
            gather = indices[:, :1] if level == levels - 1 else indices
            total = xp.take(costs.ravel(), gather).sum(axis=2)
        if level == levels - 1:
            return total[:, 0] - 1
        costs = xp.concatenate((costs[:, :1], total), axis=1)


CUDA = r"""
extern "C" __global__
void cross_maze(const unsigned char* routes, const long long* costs,
                int rows, int width, int levels, long long* answers) {
    // One block per table. Each warp handles one route at a time.
    int i=blockIdx.x, tid=threadIdx.x, lane=tid%32;
    routes+=i*rows*width;
    costs+=i*(rows+1);
    extern __shared__ long long buf[];
    long long *x=buf, *y=buf+rows+1;
    for (int j=tid;j<=rows;j+=blockDim.x) x[j]=costs[j];
    if (tid==0) y[0]=0;
    __syncthreads();
    for (int level=0;level<levels;level++) {
        int limit=(level+1==levels) ? 1 : rows;
        for (int r=tid/32;r<limit;r+=blockDim.x/32) {
            long long sum=0;
            for (int j=lane;j<width;j+=32)
                sum+=x[routes[r*width+j]];
            for (int k=16;k;k/=2) {
                long long other=__shfl_down_sync(0xffffffff,sum,k);
                if (lane<k) sum+=other;
            }
            if (lane==0) y[r+1]=sum;
        }
        __syncthreads();
        long long* temp=x;
        x=y;
        y=temp;
    }
    if (!tid) answers[i]=x[1]-1;
}
"""


class Gpu:
    def __init__(self, routes, costs):
        import cupy as cp

        self.cp = cp
        self.routes = cp.empty(routes.shape, cp.uint8)
        self.costs = cp.empty(costs.shape, cp.int64)
        self.output = cp.empty(len(routes), cp.int64)
        self.kernel = cp.RawKernel(CUDA, "cross_maze")
        self.staged = False

    def solve(self, routes, costs, levels, *, columns=False):
        if routes is not None:
            self.routes.set(routes)
            self.costs.set(costs)
            self.staged = True
        if not self.staged:
            raise ValueError("Upload a batch before reusing it")
        if columns:
            return array_solve(self.cp, self.routes, self.costs, levels).get()
        batch, rows, width = self.routes.shape
        self.kernel(
            (batch,),
            (256,),
            (
                self.routes,
                self.costs,
                np.int32(rows),
                np.int32(width),
                np.int32(levels),
                self.output,
            ),
            shared_mem=16 * (rows + 1),
        )
        return self.output.get()


def timings(methods, expected, repeats):
    samples = {}
    for name, fn in methods.items():
        times = []
        for _ in range(WARMUPS + repeats):
            start = perf_counter_ns()
            answer = fn()
            elapsed = perf_counter_ns() - start
            if isinstance(expected, tuple):
                for a, b in zip(answer, expected, strict=True):
                    np.testing.assert_array_equal(a, b)
            else:
                np.testing.assert_array_equal(answer, expected)
            times.append(elapsed)
        samples[name] = times[WARMUPS:]
    return {
        "median_us": {k: median(v) / 1000 for k, v in samples.items()},
        "samples_ns": samples,
    }


def benchmark(routes, costs, gpu, repeats):
    check_range(routes, costs, LEVELS)
    expected = serial(routes, costs, LEVELS)
    for i in {0, len(routes) // 2, len(routes) - 1}:
        if expected[i] != reference(routes[i], costs[i], LEVELS):
            raise AssertionError("Integer reference disagrees")
    methods = {
        "numba": lambda: serial(routes, costs, LEVELS),
        "numba_parallel": lambda: parallel(routes, costs, LEVELS),
        "numpy": lambda: array_solve(np, routes, costs, LEVELS),
    }
    if gpu:
        device = Gpu(routes, costs)
        methods.update(
            cupy=lambda: device.solve(routes, costs, LEVELS),
            cupy_resident=lambda: device.solve(None, None, LEVELS),
            cupy_columns=lambda: device.solve(routes, costs, LEVELS, columns=True),
        )
    return int(expected[0]), timings(methods, expected, repeats)


def schematic(text, case, gpu, repeats):
    from day12_graph import graph_benchmark

    tiles, floors = parse(text)
    distances, routes, costs = prepare(tiles, floors)
    answer, measurements = benchmark(routes, costs, gpu, repeats)
    if case == "example" and answer != 19472200:
        raise AssertionError("Incorrect example")

    # Measure preparation and the complete CPU solve separately, so the
    # short route summation cannot be mistaken for a whole-maze timing.
    def complete(device=None):
        _, r, c = prepare(tiles, floors)
        check_range(r, c, LEVELS)
        if device is not None:
            return device.solve(r, c, LEVELS)[0]
        return serial(r, c, LEVELS)[0]

    floor = timings({"numba": lambda: floor_distances(floors)}, distances, repeats)
    prep = timings(
        {"numba": lambda: _routes(tiles, distances)}, (routes[0], costs[0]), repeats
    )
    methods = {"numba": complete}
    if gpu:
        device = Gpu(routes, costs)
        methods["cupy"] = lambda: complete(device)
    full = timings(methods, answer, repeats)
    graph = graph_benchmark(tiles, distances, LEVELS, repeats, gpu)
    if graph["answer"] != answer:
        raise AssertionError("Weighted searches disagree with the route sum")
    return {
        "case": case,
        "part": 1,
        "tables": 1,
        "rooms": len(tiles),
        "side": tiles.shape[1],
        "pairs": routes.shape[1],
        "width": routes.shape[2],
        "visits": int(np.count_nonzero(routes)),
        "answer": answer,
        **measurements,
        "floor": floor,
        "preparation": prep,
        "complete": full,
        "graph": graph,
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
        "scipy": version("scipy"),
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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path)
    parser.add_argument("--sizes", type=int, nargs="*", default=SIZES)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--repeats", type=int, default=11)
    parser.add_argument("--gpu", action="store_true")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.repeats < 1 or any(n < 1 for n in args.sizes):
        parser.error("Expected positive repeats and table counts")
    report = {
        "environment": environment(args.gpu),
        "levels": LEVELS,
        "seed": args.seed,
        "warmups": WARMUPS,
        "repeats": args.repeats,
        "results": [],
    }
    print(report["environment"], flush=True)
    inputs = {"example": EXAMPLE}
    if args.input:
        inputs["input"] = args.input.read_text()
    for case, text in inputs.items():
        row = schematic(text, case, args.gpu, args.repeats)
        print(
            case,
            row["answer"],
            row["median_us"],
            "full CPU",
            row["complete"]["median_us"],
            "graph",
            row["graph"]["median_us"],
            flush=True,
        )
        report["results"].append(row)
    for size in args.sizes:
        routes, costs = synthetic(size, args.seed)
        _, timing = benchmark(routes, costs, args.gpu, args.repeats)
        print("synthetic", size, timing["median_us"], flush=True)
        report["results"].append(
            {
                "case": "synthetic",
                "part": 1,
                "tables": size,
                "pairs": routes.shape[1],
                "width": routes.shape[2],
                **timing,
            }
        )
    if args.output:
        args.output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
