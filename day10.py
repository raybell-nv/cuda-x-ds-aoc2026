# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["numpy==2.4.6", "numba==0.64.0"]
# ///
"""Route independent robots and search for a shortest shared command string."""

import argparse
import heapq
import json
import platform
import random
import re
from importlib.metadata import version
from math import prod
from pathlib import Path
from statistics import median
from time import perf_counter_ns
from typing import NamedTuple

import numba
import numpy as np
from numba import njit, prange

EXAMPLE = """###################
#@#...#@....#@....#
#.#.#.#.###.#.#####
#...#.#.#.#.#.#...#
#.#####.#.#.#.#.#.#
#....S#...#S#...#S#
###################

#########################
#@..#.#@....#@..#.#@....#
#.###.#.#####.#.#.#####.#
#.....#.#...#.#.#.#.#...#
#####.#.#.###.###.#.#.###
#....S#....S#....S#....S#
#########################

#########################
#@..#...#@....#.#@......#
#.#.#.#.#.#####.#.#.#####
#.#...#.#.#.....#.#.....#
#.#######.#.###.#.#####.#
#...#...#.#...#.#.#...#.#
#.#.#.###.###.#.#.###.#.#
#.#....S#.....#S#...#..S#
#########################"""
DEFAULT_SIZES = (1, 4, 16, 64, 256, 1024)
WARMUPS = 3
DENSE = 1 << 26  # largest broadcast state count searched with a direct table


class Problem(NamedTuple):
    moves: np.ndarray  # compact cell ID -> four neighbor IDs, self if blocked
    robots: np.ndarray  # first cell, start, shelter, bits per position
    regions: np.ndarray  # half-open ranges of robot IDs


def parse(text):
    """Check the isolated-room property before treating robot paths independently."""
    if not text.strip():
        raise ValueError("Empty map")
    moves, robots, regions = [], [], []
    for raw in re.split(r"\n[ \t]*\n+", text.replace("\r\n", "\n").strip("\n")):
        rows = raw.splitlines()
        if not rows or not rows[0] or any(len(r) != len(rows[0]) for r in rows):
            raise ValueError("Each map must be rectangular")
        if set("".join(rows)) - set("@S.#"):
            raise ValueError("Unknown map symbol")
        w = len(rows[0]) + 2
        grid = "#" * w + "".join("#" + r + "#" for r in rows) + "#" * w
        directions = (1, w, -1, -w)
        first = len(robots)
        seen = set()
        bits = 0
        for start, c in enumerate(grid):
            if c != "@":
                continue
            if start in seen:
                raise ValueError("Expected one robot per connected room")
            todo = [start]
            seen.add(start)
            cells = []
            goals = []
            while todo:
                i = todo.pop()
                cells.append(i)
                if grid[i] == "S":
                    goals.append(i)
                for d in directions:
                    if grid[i + d] != "#" and i + d not in seen:
                        seen.add(i + d)
                        todo.append(i + d)
            if len(goals) != 1:
                raise ValueError("Each robot must reach exactly one shelter")
            base = len(moves)
            ids = {v: base + k for k, v in enumerate(sorted(cells))}
            for v, index in ids.items():
                moves.append([ids.get(v + d, index) for d in directions])
            bits = max(bits, (len(cells) - 1).bit_length())
            robots.append([base, ids[start], ids[goals[0]], 0])
        if first == len(robots) or grid.count("S") != len(robots) - first:
            raise ValueError("Expected one shelter per robot")
        if (len(robots) - first) * bits > 63:
            raise ValueError("Region does not fit in a signed 64-bit state")
        for robot in robots[first:]:
            robot[3] = bits
        regions.append((first, len(robots)))
    return Problem(*(np.asarray(v, dtype=np.int32) for v in (moves, robots, regions)))


@njit
def distances(moves, robots):
    """One search from all shelters. The rooms are disjoint and moves reversible."""
    dist = np.full(len(moves), -1, np.int32)
    q = np.empty(len(moves), np.int32)
    tail = len(robots)
    for r in range(tail):
        v = robots[r, 2]
        q[r] = v
        dist[v] = 0
    for head in range(len(moves)):
        v = q[head]
        for d in range(4):
            u = moves[v, d]
            if dist[u] < 0:
                dist[u] = dist[v] + 1
                q[tail] = u
                tail += 1
    return dist


@njit
def astar(moves, robots, dist, first, stop):
    """A broadcast moves each robot by at most one step toward its shelter."""
    bits = robots[first, 3]
    mask = (1 << bits) - 1
    start = bound = 0
    for r in range(first, stop):
        base, p = robots[r, 0], robots[r, 1]
        start |= (p - base) << ((r - first) * bits)
        bound = max(bound, int(dist[p]))
    # Order by lower bound on the final length, then prefer deeper paths.
    queue = [(np.int64(bound), np.int64(0), np.int64(start))]
    best = {np.int64(start): np.int64(0)}
    while queue:
        estimate, neg_depth, state = heapq.heappop(queue)
        depth = -neg_depth
        if best[state] != depth:
            continue
        if depth == estimate:
            return depth
        for d in range(4):
            new = remaining = 0
            for r in range(first, stop):
                shift = (r - first) * bits
                base = robots[r, 0]
                pos = base + ((state >> shift) & mask)
                to = moves[pos, d]
                new |= (to - base) << shift
                remaining = max(remaining, int(dist[to]))
            g = depth + 1
            if g < best.get(new, 1 << 60):
                best[new] = g
                heapq.heappush(queue, (g + remaining, -g, new))
    return -1


@njit
def bounded(moves, robots, dist, first, stop):
    """Compare the same bounded breadth-first search as the GPU on the CPU."""
    bits = robots[first, 3]
    mask = (1 << bits) - 1
    width = bits * (stop - first)
    start = lower = 0
    for r in range(first, stop):
        p = robots[r, 1]
        start |= (p - robots[r, 0]) << ((r - first) * bits)
        lower = max(lower, int(dist[p]))
    step = max(8, lower // 8)
    limit = (lower // step + 1) * step
    while True:
        # Use a bitset for small products and an exact set for larger keys.
        dense = width <= 26
        visited = np.zeros(1 << max(0, width - 3) if dense else 0, np.uint8)
        seen = {start}
        if dense:
            visited[start >> 3] |= 1 << (start & 7)
        q = [start]
        lo = depth = 0
        cut = False
        while lo < len(q):
            hi = len(q)
            depth += 1
            for i in range(lo, hi):
                state = q[i]
                for d in range(4):
                    new = h = 0
                    for r in range(first, stop):
                        shift = (r - first) * bits
                        base = robots[r, 0]
                        to = moves[base + ((state >> shift) & mask), d]
                        new |= (to - base) << shift
                        h = max(h, int(dist[to]))
                    if h == 0:
                        return depth
                    if depth + h > limit:
                        cut = True
                        continue
                    if dense:
                        bit = 1 << (new & 7)
                        if visited[new >> 3] & bit:
                            continue
                        visited[new >> 3] |= bit
                    else:
                        if new in seen:
                            continue
                        seen.add(new)
                    q.append(new)
            lo = hi
        if not cut:
            return -1
        limit += step


@njit(parallel=True)
def search_bounded(moves, robots, regions, dist):
    out = np.empty(len(regions), np.int64)
    for r in prange(len(regions)):
        out[r] = bounded(moves, robots, dist, regions[r, 0], regions[r, 1])
    return out


def bounded_solve(p):
    return checked(search_bounded(*p, distances(p.moves, p.robots)))


def _search(moves, robots, regions, dist):
    out = np.empty(len(regions), np.int64)
    for r in prange(len(regions)):
        out[r] = astar(moves, robots, dist, regions[r, 0], regions[r, 1])
    return out


search = njit(_search)
search_parallel = njit(parallel=True)(_search)


def totals(dist, problem):
    return np.add.reduceat(
        dist[problem.robots[:, 1]], problem.regions[:, 0], dtype=np.int64
    )


def checked(values):
    if np.any(values < 0):
        raise ValueError("No common instruction sequence reaches all shelters")
    return tuple(map(int, values))


def solve(problem, part, parallel=False):
    if part not in (1, 2):
        raise ValueError("Expected part 1 or 2")
    dist = distances(problem.moves, problem.robots)
    if part == 1:
        return checked(totals(dist, problem))
    fn = search_parallel if parallel else search
    return checked(fn(*problem, dist))


CUDA = r"""
using Key = unsigned long long;

// Each block owns one room. The shared tail counts positions inserted so far.
extern "C" __global__ void distance_map(const int* moves, const int4* robots,
            int nr, int ncells, int* queue, int* dist) {
    int r=blockIdx.x, t=threadIdx.x;
    int base=robots[r].x, goal=robots[r].z;
    int end=(r+1==nr ? ncells : robots[r+1].x);
    for (int i=base+t; i<end; i+=blockDim.x) dist[i]=-1;
    __syncthreads();
    __shared__ int tail;
    if (!t) { queue[base]=goal; tail=base+1; dist[goal]=0; }
    __syncthreads();
    int lo=base, hi=base+1;
    for (int depth=1; lo<hi; ++depth) {
        for (int k=t;k<4*(hi-lo);k+=blockDim.x) {
            int j=moves[4*queue[lo+k/4]+k%4];
            if (atomicCAS(dist+j,-1,depth)==-1) queue[atomicAdd(&tail,1)]=j;
        }
        __syncthreads();
        lo=hi; hi=tail;
        __syncthreads();
    }
}

extern "C" __global__ void sums(const int* dist, const int4* robots,
                                const int2* regions, int n, int* out) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i>=n) return;
    int ans=0;
    for (int r=regions[i].x;r<regions[i].y;r++) ans+=dist[robots[r].y];
    out[i]=ans;
}

// Packed keys with few bits index a bitset directly. For large products,
// use open addressing and retain the full key to distinguish collisions.
__device__ bool claim(Key s, Key* seen, int slots, bool sparse) {
    if (!sparse) {
        unsigned bit = 1u << (s%32);
        return !(atomicOr(((unsigned*)seen)+s/32,bit)&bit);
    }
    unsigned i = ((s ^ (s>>32))*2654435761u) & (slots-1);
    while (true) {
        Key old=atomicCAS(seen+i,0ULL,s+1);
        if (old==0) return true;
        if (old==s+1) return false;
        i=(i+1)&(slots-1);
    }
}

// A breadth-first layer represents one broadcast to the entire region.
// Reject a state only if one robot cannot arrive before the current bound.
extern "C" __global__ void broadcasts(const int* moves, const int4* robots,
            const int2* regions, const int* dist, const longlong4* layout,
            Key* work, Key* memory, int* out) {
    int id=blockIdx.x, t=threadIdx.x;
    int first=regions[id].x, stop=regions[id].y, bits=robots[first].w;
    Key mask=(1ULL<<bits)-1, start=0;
    int lower=0;
    for (int r=first;r<stop;r++) {
        int4 robot=robots[r];
        lower=max(lower,dist[robot.y]);
        start|=Key(robot.y-robot.x)<<((r-first)*bits);
    }
    longlong4 a=layout[id];
    Key* q=work+a.x;
    Key* seen=memory+a.y;
    int capacity=a.z, slots=a.w;
    bool sparse=(stop-first)*bits>26;
    int step=max(8,lower/8);
    __shared__ int tail,cut,found,overflow;
    for (int limit=(lower/step+1)*step; ; limit+=step) {
        for (int i=t;i<slots;i+=blockDim.x) seen[i]=0;
        __syncthreads();
        if (!t) {
            q[0]=start; tail=1; cut=0; found=0; overflow=0;
            claim(start,seen,slots,sparse);
        }
        __syncthreads();
        int lo=0, hi=1;
        for (int depth=1;lo<hi;depth++) {
            for (int k=t;k<4*(hi-lo);k+=blockDim.x) {
                Key old=q[lo+k/4], next=0;
                int h=0;
                for (int r=first;r<stop;r++) {
                    int shift=(r-first)*bits, base=robots[r].x;
                    int u=base+int((old>>shift)&mask);
                    int v=moves[4*u+k%4];
                    h=max(h,dist[v]);
                    next|=Key(v-base)<<shift;
                }
                if (h==0) { atomicExch(&found,1); continue; }
                if (depth+h>limit) { atomicExch(&cut,1); continue; }
                if (atomicAdd(&overflow,0)) break;
                if (claim(next,seen,slots,sparse)) {
                    int j=atomicAdd(&tail,1);
                    if (j<capacity) q[j]=next;
                    else atomicExch(&overflow,1);
                }
            }
            __syncthreads();
            if (overflow || found) {
                if (!t) out[id]=overflow ? -2 : depth;
                return;
            }
            lo=hi; hi=tail;
            __syncthreads();
        }
        if (!cut) { if (!t) out[id]=-1; return; }
        __syncthreads();
    }
}
"""


class Gpu:
    """Reuse allocations, refreshing distances and visited states on every call."""

    def __init__(self, problem):
        import cupy as cp

        self.cp = cp
        module = cp.RawModule(code=CUDA)
        self.distance_map = module.get_function("distance_map")
        self.sums = module.get_function("sums")
        self.broadcasts = module.get_function("broadcasts")
        self.device = Problem(*(cp.empty(a.shape, cp.int32) for a in problem))
        self.dist = cp.empty(len(problem.moves), cp.int32)
        self.queue = cp.empty_like(self.dist)
        self.out = cp.empty(len(problem.regions), cp.int32)
        self.structure = problem
        self.staged = False
        self.allocate(1 << 18)

    def allocate(self, capacity):
        p = self.structure
        sizes = np.diff(np.append(p.robots[:, 0], len(p.moves)))
        layout = []
        words = states = 0
        for a, b in p.regions:
            bits = int(p.robots[a, 3]) * int(b - a)
            cap = min(prod(map(int, sizes[a:b])), capacity)
            slots = 2 * capacity if bits > 26 else ((1 << bits) + 63) // 64
            layout.append((states, words, cap, slots))
            states += cap
            words += slots
        cp = self.cp
        self.layout = cp.asarray(layout, dtype=cp.int64)
        self.work = cp.empty(states, cp.uint64)
        self.seen = cp.empty(words, cp.uint64)
        self.capacity = capacity

    def solve(self, problem, part):
        if part not in (1, 2):
            raise ValueError("Expected part 1 or 2")
        if problem is not None:
            base = self.structure
            if problem is not base and (
                problem.moves.shape != base.moves.shape
                or not np.array_equal(problem.robots[:, ::3], base.robots[:, ::3])
                or not np.array_equal(problem.regions, base.regions)
            ):
                raise ValueError("Expected the original room sizes and grouping")
            for buf, src in zip(self.device, problem, strict=True):
                buf.set(src)
            self.staged = True
        if not self.staged:
            raise ValueError("Upload the problem first")
        moves, robots, regions = self.device
        n = len(regions)
        self.distance_map(
            (len(robots),),
            (64,),
            (
                moves,
                robots,
                np.int32(len(robots)),
                np.int32(len(moves)),
                self.queue,
                self.dist,
            ),
        )
        if part == 1:
            self.sums(
                ((n + 127) // 128,),
                (128,),
                (self.dist, robots, regions, np.int32(n), self.out),
            )
            return checked(self.out.get())
        while True:
            self.broadcasts(
                (n,),
                (128,),
                (
                    moves,
                    robots,
                    regions,
                    self.dist,
                    self.layout,
                    self.work,
                    self.seen,
                    self.out,
                ),
            )
            values = self.out.get()
            if -2 not in values:
                return checked(values)
            self.allocate(2 * self.capacity)


def host(a):
    return a if isinstance(a, np.ndarray) else a.get()


def room_distances(xp, moves, goals, check_every=1):
    """Breadth-first layers from every shelter at once. Each cell pulls from its
    neighbors, so a layer is a few whole-array operations without compaction."""
    dist = xp.full(len(moves), -1, xp.int32)
    dist[goals] = 0
    if check_every > 1:
        # Once a layer reaches no cells, subsequent layers also reach none.
        # Checking in small groups cuts synchronizations without many extra layers.
        level = 0
        while True:
            for _ in range(check_every):
                reach = (dist < 0) & (dist[moves] == level).any(axis=1)
                level += 1
                dist = xp.where(reach, level, dist)
            if not reach.any():
                return dist
    level = 0
    while True:
        reach = (dist < 0) & (dist[moves] == level).any(axis=1)
        if not reach.any():
            return dist
        level += 1
        dist = xp.where(reach, level, dist)


def graph_distances(moves, goals):
    """One multi-source cuGraph BFS over the disjoint rooms of every region."""
    import cupy as cp
    import pylibcugraph as plc

    handle = plc.ResourceHandle()
    source = cp.repeat(cp.arange(len(moves), dtype=cp.int32), 4)
    target = moves.ravel()
    keep = source != target
    graph = plc.SGGraph(
        handle,
        plc.GraphProperties(is_symmetric=True, is_multigraph=False),
        source[keep],
        target[keep],
        renumber=False,
    )
    dist, _, vertex = plc.bfs(handle, graph, goals, False, len(moves), False, False)
    out = cp.empty(len(moves), cp.int32)
    out[vertex] = dist
    return out


def region_sums(xp, dist, robots, regions):
    total = xp.concatenate((xp.zeros(1, xp.int64), xp.cumsum(dist[robots[:, 1]])))
    return total[regions[:, 1]] - total[regions[:, 0]]


def region_broadcasts(xp, moves, robots, regions, dist):
    """Search every region at once, one broadcast layer per pass.

    Each row holds one robot position per slot. Padding slots sit on an extra
    cell that maps to itself at distance zero. A mixed-radix key over room sizes
    names a state. Regions with few states get a direct visited table and a
    plain breadth-first search, deduplicated by letting one writer win per
    slot. Larger regions keep a sorted key set and the bounded search of
    `bounded`, which restarts with a higher limit when pruning cut it short.
    """
    cells, n, count = len(moves), len(robots), len(regions)
    ways = xp.concatenate((moves, xp.full((1, 4), cells, xp.int32))).T.copy()
    dist = xp.concatenate((dist, xp.zeros(1, xp.int32)))
    owner = xp.searchsorted(regions[:, 0], xp.arange(n), side="right") - 1
    slot = xp.arange(n) - regions[owner, 0]
    slots = int((regions[:, 1] - regions[:, 0]).max())
    start = xp.full((count, slots), cells, xp.int32)
    start[owner, slot] = robots[:, 1]
    radix = xp.ones((count, slots), xp.int64)
    radix[owner, slot] = xp.diff(robots[:, 0], append=cells)
    stride = xp.cumprod(radix, axis=1) // radix
    states = host(stride[:, -1] * radix[:, -1])
    dense = states <= DENSE
    sparse = not dense.all()
    if sum(map(int, states[~dense])) >= 1 << 63:
        raise ValueError("Too many broadcast states for 64-bit keys")
    # Key offsets within the table, or within the sorted set for large regions.
    first = np.where(dense, np.cumsum(np.where(dense, states, 0)) - states, 0)
    if sparse:
        first[~dense] = np.cumsum(states[~dense]) - states[~dense]
    origin = xp.full((count, slots), cells, xp.int64)
    origin[owner, slot] = robots[:, 0]
    shift = xp.asarray(first) - (origin * stride).sum(axis=1)
    table = int(states[dense].sum())
    visited = xp.zeros(table + 1, bool)  # the last slot absorbs masked writes
    winner = xp.empty(table + 1, xp.int64)
    is_dense = xp.asarray(dense)
    known = xp.empty(0, xp.int64)
    lower = dist[start].max(axis=1)
    step = xp.maximum(8, lower // 8)
    limit = xp.where(is_dense, 1 << 30, (lower // step + 1) * step)
    budget = limit.copy()

    def admit(key, reg, ok):
        """Mark and keep the first candidate to reach each unvisited state."""
        nonlocal known
        if sparse:
            near = is_dense[reg]
            ok, far = ok & near, ok & ~near
        place = xp.where(ok, key, table)
        ok &= ~visited[place]
        ids = xp.arange(key.size)
        winner[xp.where(ok, place, table)] = ids
        ok &= winner[place] == ids
        visited[xp.where(ok, place, table)] = True
        if sparse:
            rows = xp.flatnonzero(far)
            unique, index = xp.unique(key[rows], return_index=True)
            at = xp.minimum(xp.searchsorted(known, unique), max(known.size - 1, 0))
            new = known[at] != unique if known.size else xp.ones(unique.size, bool)
            known = xp.sort(xp.concatenate((known, unique[new])))
            ok[rows[index[new]]] = True
        return ok

    def keys(pos, reg):
        return (pos * stride[reg]).sum(axis=-1) + shift[reg]

    reg = xp.arange(count, dtype=xp.int32)
    admit(keys(start, reg), reg, xp.ones(count, bool))
    pos = start
    answer = np.full(count, -2, np.int64)
    depth = np.zeros(count, np.int64)
    cut = np.zeros(count, bool)
    while (answer == -2).any():
        budget -= 1
        depth += 1
        to = ways[:, pos]  # directions, rows, slots
        h = dist[to].max(axis=2)
        # 0 reaches every shelter, 1 stays within the bound, 2 is pruned.
        kind = (h > 0).astype(xp.int32) + (h > budget[reg])
        key = keys(to, reg).ravel()
        kind, reg = kind.ravel(), xp.tile(reg, 4)
        tally = xp.bincount(kind * count + reg, minlength=3 * count)
        tally = tally.reshape(3, count) > 0
        keep = xp.flatnonzero(admit(key, reg, (kind == 1) & ~tally[0][reg]))
        pos, reg = to.reshape(-1, slots)[keep], reg[keep]
        alive = xp.bincount(reg, minlength=count) > 0
        found, over, alive = host(xp.stack((tally[0], tally[2], alive)))
        cut |= over
        pending = answer == -2
        answer[pending & found] = depth[pending & found]
        stuck = pending & ~found & ~alive
        answer[stuck & ~cut] = -1
        again = np.flatnonzero(stuck & cut)
        if again.size:
            # Raise the bound and search these large regions again.
            cut[again] = False
            depth[again] = 0
            r = xp.asarray(again, dtype=xp.int32)
            limit[r] += step[r]
            budget[r] = limit[r]
            lo = shift[r] + (origin[r] * stride[r]).sum(axis=1)
            hi = lo + xp.asarray(states[again])
            inside = (known[:, None] >= lo) & (known[:, None] < hi)
            known = known[~inside.any(axis=1)]
            admit(keys(start[r], r), r, xp.ones(r.size, bool))
            pos = xp.concatenate((pos, start[r]))
            reg = xp.concatenate((reg, r))
    return answer


def library_solve(problem, part, *, graph=False):
    """CuPy array operations throughout, with cuGraph BFS for distances if asked."""
    import cupy as cp

    moves, robots, regions = map(cp.asarray, problem)
    goals = cp.ascontiguousarray(robots[:, 2])
    if graph:
        dist = graph_distances(moves, goals)
    else:
        dist = room_distances(cp, moves, goals, check_every=4)
    if part == 1:
        return checked(region_sums(cp, dist, robots, regions).get())
    return checked(region_broadcasts(cp, moves, robots, regions, dist))


def maze(rng):
    """Cut a random spanning tree between nine rooms on a 5 × 5 lattice."""
    cells = [list("#####") for _ in range(5)]
    cells[0][0] = "."
    stack = [(0, 0)]
    while stack:
        y, x = stack[-1]
        choices = [
            (a, b)
            for a, b in ((y, x - 2), (y, x + 2), (y - 2, x), (y + 2, x))
            if 0 <= a < 5 and 0 <= b < 5 and cells[a][b] == "#"
        ]
        if not choices:
            stack.pop()
            continue
        a, b = rng.choice(choices)
        cells[(a + y) // 2][(b + x) // 2] = cells[a][b] = "."
        stack.append((a, b))
    cells[0][0], cells[4][4] = "@", "S"
    return ["".join(row) for row in cells]


def synthetic(n, rng):
    blocks = []
    for _ in range(n):
        rooms = [maze(rng) for _ in range(3)]
        middle = ["#" + "#".join(row) + "#" for row in zip(*rooms, strict=True)]
        blocks.append("\n".join(["#" * 19, *middle, "#" * 19]))
    return parse("\n\n".join(blocks))


def benchmark(p, part, expected, gpu, repeats):
    methods = {"numba": lambda: solve(p, part)}
    if part == 2:
        methods.update(
            numba_parallel=lambda: solve(p, part, parallel=True),
            numba_bounded=lambda: bounded_solve(p),
        )
    if gpu is not None:
        import cupy as cp

        resident = Problem(*map(cp.asarray, p))
        methods.update(
            cupy=lambda: gpu.solve(p, part),
            cupy_resident=lambda: gpu.solve(None, part),
            cupy_lib=lambda: library_solve(p, part),
            cupy_lib_resident=lambda: library_solve(resident, part),
            cugraph=lambda: library_solve(p, part, graph=True),
        )
    samples = {}
    answer = prod(expected)
    for name, fn in methods.items():
        values = []
        for _ in range(WARMUPS + repeats):
            start = perf_counter_ns()
            counts = fn()
            actual = prod(counts)
            elapsed = perf_counter_ns() - start
            if actual != answer or counts != expected:
                raise AssertionError(f"Incorrect regional counts from {name}")
            values.append(elapsed)
        samples[name] = values[WARMUPS:]
    return {
        "median_us": {k: median(v) / 1000 for k, v in samples.items()},
        "samples_ns": samples,
    }


def workloads(args):
    yield "example", parse(EXAMPLE)
    if args.input:
        yield "input", parse(args.input.read_text(encoding="ascii"))
    rng = random.Random(args.seed)
    for n in args.sizes:
        yield "synthetic", synthetic(n, rng)


def graph_paths(repeats):
    """Time cuGraph BFS on prebuilt paths while holding vertex count fixed."""
    import cupy as cp
    import pylibcugraph as plc

    handle = plc.ResourceHandle()
    props = plc.GraphProperties(is_symmetric=True, is_multigraph=False)
    n = 3072
    v = cp.arange(n, dtype=cp.int32)
    rows = []
    for width in (16, 64, 256, 512, 1024):
        a = v[v % width != width - 1]
        graph = plc.SGGraph(
            handle,
            props,
            cp.concatenate((a, a + 1)),
            cp.concatenate((a + 1, a)),
            renumber=False,
        )
        # Move the sources without changing graph size or component count.
        for offset in (0, width // 2):
            starts = v[offset::width].copy()
            times = []
            for _ in range(WARMUPS + repeats):
                cp.cuda.runtime.deviceSynchronize()
                start = perf_counter_ns()
                dist, _, ids = plc.bfs(handle, graph, starts, False, n, False, False)
                cp.cuda.runtime.deviceSynchronize()
                times.append(perf_counter_ns() - start)
                if len(ids) != n or not bool(cp.all(dist == abs(ids % width - offset))):
                    raise AssertionError("Wrong BFS distances on disjoint paths")
            samples = times[WARMUPS:]
            rows.append(
                {
                    "paths": n // width,
                    "vertices_per_path": width,
                    "source_offset": offset,
                    "median_us": median(samples) / 1000,
                    "samples_ns": samples,
                }
            )
    return rows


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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path)
    parser.add_argument("--part", type=int, choices=(1, 2))
    parser.add_argument(
        "--sizes",
        nargs="*",
        type=int,
        default=DEFAULT_SIZES,
        help="Synthetic region counts",
    )
    parser.add_argument("--repeats", type=int, default=11)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--gpu", action="store_true")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.repeats < 1 or any(x < 1 for x in args.sizes):
        parser.error("Expected positive repeats and region counts")
    report = {
        "environment": environment(args.gpu),
        "seed": args.seed,
        "warmups": WARMUPS,
        "repeats": args.repeats,
        "results": [],
    }
    print(report["environment"], flush=True)
    for case, p in workloads(args):
        gpu = Gpu(p) if args.gpu else None
        for part in (args.part,) if args.part else (1, 2):
            expected = solve(p, part)
            if case == "example" and expected != ((28, 36, 48), (21, 16, 34))[part - 1]:
                raise AssertionError("Wrong example answer")
            timing = benchmark(p, part, expected, gpu, args.repeats)
            row = {
                "case": case,
                "regions": len(p.regions),
                "robots": len(p.robots),
                "cells": len(p.moves),
                "part": part,
                **timing,
            }
            if case != "synthetic":
                row.update(answer=prod(expected), counts=expected)
            report["results"].append(row)
            print(
                case,
                len(p.regions),
                part,
                row.get("answer", ""),
                timing["median_us"],
                flush=True,
            )
    if args.gpu:
        report["graph_paths"] = graph_paths(args.repeats)
    if args.output:
        args.output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
