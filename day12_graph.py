"""Weighted-search control for Day 12, starting from the four floor doors."""

from statistics import median
from time import perf_counter_ns

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra

# Unordered pairs in N, E, S, W order. Only the first three need searches.
A, B = np.triu_indices(4, 1)
EAST_WEST = 4


def _scipy(size, src, dst, weight):
    graph = csr_matrix((weight, (src, dst)), shape=(size, size))
    return dijkstra(graph, indices=[0, 1, 2])


def _cugraph(profile=None):
    import cupy as cp
    import pylibcugraph as plc

    handle = plc.ResourceHandle()
    props = plc.GraphProperties(is_symmetric=False, is_multigraph=False)

    def search(size, src, dst, weight):
        if profile is not None:
            cp.cuda.runtime.deviceSynchronize()
            start = perf_counter_ns()
        graph = plc.SGGraph(
            handle,
            props,
            src,
            dst,
            weight_array=weight,
            vertices_array=cp.arange(size, dtype=cp.int32),
            renumber=False,
        )
        if profile is not None:
            cp.cuda.runtime.deviceSynchronize()
            built = perf_counter_ns()
        out = cp.empty((3, size), dtype=cp.float64)
        for side in range(3):
            vertices, distances, _ = plc.sssp(
                handle, graph, side, np.finfo(np.float64).max, True, False
            )
            out[side, vertices] = distances
        if profile is not None:
            cp.cuda.runtime.deviceSynchronize()
            profile.append((built - start, perf_counter_ns() - built))
        return out

    return search


def _solve(tiles, distances, levels, xp, search):
    # Adjacent tile doors share a vertex. Each edge pays one extra step
    # for the seam crossing. Keep that extra step through all levels.
    rooms, n, _ = tiles.shape
    size = 3 + rooms * 2 * n * (n + 1)
    ids = np.arange(3, size, dtype=np.int32).reshape(rooms, 2, n + 1, n)
    h, v = ids[:, 0], ids[:, 1].transpose(0, 2, 1)
    doors = np.stack((h[:, :-1], v[:, :, 1:], h[:, 1:], v[:, :, :-1]), axis=-1)
    mid = n // 2
    centers = np.stack(
        (h[:, 0, mid], v[:, mid, -1], h[:, -1, mid], v[:, mid, 0]), axis=1
    )

    # A one-way edge from each super-source to the same side of each
    # room lets one search cover every room without paths between them.
    u, w = doors[..., A].ravel(), doors[..., B].ravel()
    sources = np.tile(np.arange(3, dtype=np.int32), rooms)
    src = xp.asarray(np.concatenate((u, w, sources)))
    dst = xp.asarray(np.concatenate((w, u, centers[:, :3].ravel())))
    unit = xp.ones(len(sources), dtype=xp.float64)
    tiles = xp.asarray(tiles)
    start, stop = xp.asarray(A), xp.asarray(centers[:, B])
    cost = xp.asarray(distances[:, A, B], dtype=xp.float64) + 1
    history = xp.empty((levels, rooms, len(A)), dtype=xp.float64)
    for i in range(levels):
        edges = cost[tiles].ravel()
        weights = xp.concatenate((edges, edges, unit))
        keep = xp.flatnonzero(weights)
        dist = search(size, src[keep], dst[keep], weights[keep])
        total = dist[start, stop]
        # Drop the super-source step. SciPy marks unreachable vertices
        # with infinity, cuGraph with the largest value of the weight type.
        cost = xp.where(total < np.finfo(np.float64).max, total - 1, 0)
        history[i] = cost - 1
    return history if xp is np else history.get()


def profile_cugraph(tiles, distances, levels, repeats):
    """Separate synchronized passes keep the barriers out of the main timings."""
    import cupy as cp

    expected = _solve(tiles, distances, levels, np, _scipy)
    profile = []
    search = _cugraph(profile)
    samples = {"build": [], "search_and_index": []}
    for _ in range(3 + repeats):
        profile.clear()
        result = _solve(tiles, distances, levels, cp, search)
        np.testing.assert_array_equal(result, expected)
        for name, times in zip(samples, zip(*profile), strict=True):
            samples[name].append(sum(times))
    samples = {k: v[3:] for k, v in samples.items()}
    return {
        "median_us": {k: median(v) / 1000 for k, v in samples.items()},
        "samples_ns": samples,
    }


def graph_benchmark(tiles, distances, levels, repeats, gpu):
    """Time graph construction, all searches and the return of all pairs."""
    expected = _solve(tiles, distances, levels, np, _scipy)
    if max(distances.max(), expected.max()) >= 2**53 - 1:
        raise OverflowError("Weighted searches require exact float64 distances")
    methods = {"scipy": (np, _scipy)}
    if gpu:
        import cupy as cp

        methods["cugraph"] = (cp, _cugraph())
    samples = {}
    for name, (xp, search) in methods.items():
        times = []
        for _ in range(3 + repeats):
            start = perf_counter_ns()
            actual = _solve(tiles, distances, levels, xp, search)
            elapsed = perf_counter_ns() - start
            np.testing.assert_array_equal(actual, expected)
            times.append(elapsed)
        samples[name] = times[3:]
    rooms, n, _ = tiles.shape
    return {
        "answer": int(expected[-1, 0, EAST_WEST]),
        **(
            {"profile": profile_cugraph(tiles, distances, levels, repeats)}
            if gpu
            else {}
        ),
        "vertices": 3 + rooms * 2 * n * (n + 1),
        "directed_edges": [
            3 * rooms + 2 * int(np.count_nonzero(costs[tiles] >= 0))
            for costs in (distances[:, A, B], *expected[:-1])
        ],
        "graphs": levels,
        "searches": 3 * levels,
        "median_us": {k: median(v) / 1000 for k, v in samples.items()},
        "samples_ns": samples,
    }
