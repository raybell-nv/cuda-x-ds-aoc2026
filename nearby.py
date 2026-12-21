# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = [
#   "numpy==2.4.6", "numba==0.64.0", "pandas==3.0.6", "scipy==1.18.1",
#   "cupy-cuda13x[ctk]==14.3.0", "cudf-cu13==26.12.0",
#   "pylibcugraph-cu13==26.12.0", "cuda-toolkit==13.4.3",
# ]
# ///
"""Measure warm L4 crossover on individual puzzles and independent batches."""

import importlib
import json
import sys
from math import prod
from pathlib import Path
from statistics import median
from time import perf_counter_ns

import cupy as cp
import numba
import numpy as np

from prepared_gpu import SHARED_ROOMS, SMALL_HISTOGRAM, MappedCall, Plan

BATCH = [1, 2, 3, 4, 5, 6, 8, 10, 12, 16, 24, 32, 48, 64, 96, 128, 256]
SIZES = {
    1: [
        1993,
        2200,
        2500,
        3000,
        3500,
        4000,
        5000,
        6000,
        8000,
        12000,
        16000,
        32000,
        64000,
    ],
    2: [
        994,
        1250,
        1500,
        2000,
        4000,
        8000,
        16000,
        32000,
        64000,
        96000,
        128000,
        256000,
        512000,
        1000000,
    ],
    6: [41, 45, 49, 53, 57, 61, 65, 73, 81, 97, 113, 129, 161, 241, 321],
    8: [
        16,
        20,
        24,
        32,
        64,
        128,
        256,
        512,
        1024,
        2048,
        4096,
        8192,
        16384,
        32768,
        65536,
        131072,
        262144,
    ],
    10: BATCH + [512, 1024],
    11: BATCH + [512, 1024],
}


def staged(fn, shape, dtype, *pairs):
    import cupyx

    rt = cp.cuda.runtime
    buffers = [cupyx.empty_pinned(a.shape, a.dtype) for a, _ in pairs]

    def stage():
        for host, (a, _) in zip(buffers, pairs, strict=True):
            np.copyto(host, a)

    def compute(out):
        for host, (_, device) in zip(buffers, pairs, strict=True):
            rt.memcpyAsync(
                device.data.ptr,
                host.ctypes.data,
                host.nbytes,
                rt.memcpyHostToDevice,
                cp.cuda.get_current_stream().ptr,
            )
        fn(out)

    stage()
    plan = Plan(MappedCall(compute, shape, dtype))

    def solve():
        stage()
        return plan.solve()

    return solve


def case(day, part, n, seed):
    m = importlib.import_module(f"day{day:02}")
    rng = np.random.default_rng(seed)
    text = Path(f"inputs/day{day:02}.txt").read_text()

    def mapped(fn, shape, dtype):
        return Plan(MappedCall(fn, shape, dtype)).solve

    if day == 1:
        base = np.loadtxt(text.splitlines(), dtype=np.int64)
        while True:
            a = np.concatenate((base, rng.choice(base, n - len(base))))
            try:
                m.reference(a)
                break
            except ValueError:
                continue
        x = cp.asarray(a)
        k = cp.RawKernel(SMALL_HISTOGRAM, "top_ids")
        run = mapped(lambda out: k((1,), (256,), (x, np.int32(n), out)), (3,), np.int64)
        return {
            "cpu": lambda: prod(m.dense_top_three(a)),
            "old": lambda: prod(m.dense_top_three(x, cp)),
            "resident": lambda: prod(run().tolist()),
            "upload": lambda: (
                x.set(a),
                cp.cuda.get_current_stream().synchronize(),
                prod(run().tolist()),
            )[2],
        }
    if day == 2:
        raw = text.strip().encode()
        raw += rng.choice(np.frombuffer(m.COLORS, np.uint8), n - len(raw)).tobytes()
        a = m.encode(raw)
        g = m.FusedDistance(a, part)
        return {
            "cpu": (lambda: m.distance(a))
            if part == 1
            else (lambda: m.bytes_distance(raw)),
            "resident": g.solve,
            "upload": lambda: g.solve(a),
        }
    if day == 6:
        if n == 41:
            ids, e = m.parse(text)
            args = (ids, e, part, m.ANCHORS, 2026)
        else:
            ids, e, anchors, target, _ = m.synthetic(n, seed)
            args = (ids, e, part, anchors, target)
        g = m.GpuSolver(*args)
        return {"cpu": lambda: m.cpu_solve(*args), "upload": lambda: g.solve(ids, e)}
    if day == 8:
        s, start, _ = m.parse(text)
        start += m.SHIFT * (part - 1)
        g = m.GpuSolver(s, start, n)

        def letters(out):
            g.kernel(
                ((n + 127) // 128,),
                (128,),
                (g.input, np.int32(len(s)), np.int32(n), out),
            )

        run = mapped(letters, (n,), np.uint8)
        full = staged(letters, (n,), np.uint8, (g.packet, g.input))
        return {
            "cpu": lambda: m.cpu_solve(s, start, n),
            "parallel": lambda: m.cpu_solve(s, start, n, parallel=True),
            "old": g.solve,
            "resident": lambda: bytes(run()).decode(),
            "upload": lambda: g.solve(s, start),
            "staged": lambda: bytes(full()).decode(),
        }
    if day == 5:
        a = m.synthetic(n, seed)
        g = m.GpuSolver(a, 1)
        return {
            "cpu": lambda: m.serial_batch(a, 1),
            "parallel": lambda: m.parallel_batch(a, 1),
            "resident": g.solve,
            "upload": lambda: g.solve(a),
        }
    if day == 7:
        a, b, _ = m.synthetic(part, n, seed)
        g = m.GpuSolver(a, b)
        return {
            "cpu": lambda: m.serial(a, b),
            "parallel": lambda: m.parallel(a, b),
            "resident": g.solve,
            "upload": lambda: g.solve(a),
        }
    if day == 10:
        p = m.synthetic(n, rng)
        g = m.Gpu(p)
        g.solve(p, 1)
        moves, robots, regions = g.device
        size = int(np.diff(np.append(p.robots[:, 0], len(moves))).max())
        k = cp.RawKernel(SHARED_ROOMS, "shared_rooms")

        def rooms(out):
            k(
                (len(robots),),
                (32,),
                (moves, robots, np.int32(len(robots)), np.int32(len(moves)), g.dist),
                shared_mem=24 * size,
            )
            g.sums(
                ((n + 127) // 128,), (128,), (g.dist, robots, regions, np.int32(n), out)
            )

        run = mapped(rooms, (n,), np.int32)
        full = staged(rooms, (n,), np.int32, *zip(p, g.device, strict=True))
        return {
            "cpu": lambda: prod(m.solve(p, 1)),
            "old": lambda: prod(g.solve(None, 1)),
            "resident": lambda: prod(m.checked(run())),
            "staged": lambda: prod(m.checked(full())),
            "upload": lambda: prod(g.solve(p, 1)),
        }
    if day == 11:
        a = m.synthetic(n, seed)
        g = m.Gpu(a)
        g.solve(a, part)

        def program(out):
            args = (np.int32(a.shape[1]), np.int64(m.TARGET), out)
            if part == 1:
                g.forward(((n + 127) // 128,), (128,), (g.codes, np.int32(n), *args))
            else:
                g.count(
                    (n,), (32,), (g.codes, *args), shared_mem=(2 * a.shape[1] + 2) * 16
                )

        run = mapped(program, (n,), np.int64)
        full = staged(program, (n,), np.int64, (a, g.codes))
        return {
            "cpu": lambda: m.cpu(a, part),
            "parallel": lambda: m.cpu(a, part, True),
            "old": lambda: g.solve(None, part),
            "resident": run,
            "staged": full,
            "upload": lambda: g.solve(a, part),
        }
    routes, costs = m.synthetic(n, seed)
    g = m.Gpu(routes, costs)
    g.solve(routes, costs, m.LEVELS)

    def maze(out):
        g.kernel(
            (n,),
            (256,),
            (
                g.routes,
                g.costs,
                np.int32(routes.shape[1]),
                np.int32(routes.shape[2]),
                np.int32(m.LEVELS),
                out,
            ),
            shared_mem=16 * (routes.shape[1] + 1),
        )

    full = staged(maze, (n,), np.int64, (routes, g.routes), (costs, g.costs))
    return {
        "cpu": lambda: m.serial(routes, costs, m.LEVELS),
        "parallel": lambda: m.parallel(routes, costs, m.LEVELS),
        "old": lambda: g.solve(None, None, m.LEVELS),
        "resident": mapped(maze, (n,), np.int64),
        "staged": full,
        "upload": lambda: g.solve(routes, costs, m.LEVELS),
    }


def sweep(day):
    numba.set_num_threads(4)
    rows = []
    for seed in (2026, 2027, 2028):
        for part in [1, 2] if day in (2, 6, 7, 8, 11) else [1]:
            for n in SIZES.get(day, BATCH):
                methods = case(day, part, n, seed)
                expected = methods["cpu"]()
                samples = {}
                for name, fn in methods.items():
                    times = []
                    for i in range(24):
                        start = perf_counter_ns()
                        result = fn()
                        times.append(perf_counter_ns() - start)
                        np.testing.assert_array_equal(
                            result, expected, err_msg=str((day, part, n, name))
                        )
                    samples[name] = times[3:]
                rows.append({"part": part, "size": n, "seed": seed, "ns": samples})
                print(
                    part,
                    n,
                    seed,
                    {k: median(v) for k, v in samples.items()},
                    flush=True,
                )
    Path("near.json").write_text(json.dumps({"day": day, "rows": rows}))


if __name__ == "__main__":
    sweep(int(sys.argv[1]))
