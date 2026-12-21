# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = [
#   "numpy==2.4.6", "numba==0.64.0", "pandas==3.0.6", "scipy==1.18.1",
#   "cupy-cuda13x[ctk]==14.3.0", "cudf-cu13==26.12.0",
#   "pylibcugraph-cu13==26.12.0", "cuda-toolkit==13.4.3",
# ]
# ///
"""Prepared-input L4 experiments. No answers are cached by the captured plans.

Run one day per host: uv run prepared_gpu.py --day 11 --output report.json.
Setup, graph capture and uploads are reported separately. Wall times return
host answers, while CUDA event times measure repeated device graph execution.
"""

import argparse
import importlib
import json
import traceback
from pathlib import Path
from statistics import median
from time import perf_counter_ns

import numpy as np


class MappedCall:
    """A kernel writes a small answer directly into mapped pinned host memory."""

    def __init__(self, callback, shape, dtype):
        import cupy as cp

        self.callback = callback
        size = int(np.prod(shape))
        memory = cp.cuda.alloc_pinned_memory(size * np.dtype(dtype).itemsize)
        pointer = cp.cuda.runtime.pointerGetAttributes(memory.ptr).devicePointer
        if not pointer:
            raise RuntimeError("Mapped host buffers are unavailable")
        owner = cp.cuda.UnownedMemory(pointer, size * np.dtype(dtype).itemsize, memory)
        self.output = cp.ndarray(shape, dtype, memptr=cp.cuda.MemoryPointer(owner, 0))
        self.host_output = np.frombuffer(memory, dtype, count=size).reshape(shape)

    def __call__(self):
        self.callback(self.output)
        return self.output


class Plan:
    """Capture fresh computation and its result copy into persistent buffers."""

    def __init__(self, compute):
        import cupy as cp
        import cupyx

        self.cp = cp
        self.compute = compute  # Keep every borrowed input alive.
        self.stream = cp.cuda.Stream(non_blocking=True)
        cp.cuda.get_current_stream().synchronize()
        with self.stream:
            for _ in range(3):
                out = compute()
            self.stream.synchronize()
            self.host = getattr(compute, "host_output", None)
            mapped = self.host is not None
            if not mapped:
                self.host = cupyx.empty_pinned(out.shape, out.dtype)
            self.stream.begin_capture()
            self.device_output = compute()
            self.device_graph = self.stream.end_capture()
            self.stream.begin_capture()
            self.output = compute()
            if not mapped:
                cp.cuda.runtime.memcpyAsync(
                    self.host.ctypes.data,
                    self.output.data.ptr,
                    self.host.nbytes,
                    cp.cuda.runtime.memcpyDeviceToHost,
                    self.stream.ptr,
                )
            self.host_graph = self.stream.end_capture()
        self.stream.synchronize()

    def solve(self):
        self.host_graph.launch(self.stream)
        self.stream.synchronize()
        return self.host

    def device_us(self, launches=100):
        cp = self.cp
        a, b = cp.cuda.Event(), cp.cuda.Event()
        a.record(self.stream)
        for _ in range(launches):
            self.device_graph.launch(self.stream)
        b.record(self.stream)
        b.synchronize()
        return cp.cuda.get_elapsed_time(a, b) * 1000 / launches


SERIAL_ROOMS = r"""
extern "C" __global__ void serial_rooms(const int* moves, const int4* robots,
        int nr, int cells, int* queue, int* dist) {
    int r=blockIdx.x*blockDim.x+threadIdx.x;
    if (r>=nr) return;
    int base=robots[r].x, end=(r+1==nr ? cells : robots[r+1].x);
    for (int i=base;i<end;i++) dist[i]=-1;
    int tail=base+1;
    queue[base]=robots[r].z; dist[robots[r].z]=0;
    for (int head=base;head<tail;head++) {
        int v=queue[head];
        for (int k=0;k<4;k++) {
            int w=moves[4*v+k];
            if (dist[w]<0) { dist[w]=dist[v]+1; queue[tail++]=w; }
        }
    }
}
"""

SERIAL_EQUATIONS = r"""
extern "C" __global__ void serial_equations(const int* rows, int m, int n,
                                            double* out) {
    extern __shared__ double need[];
    int* count=(int*)(need+n), *incident=count+n, *queue=incident+n;
    int t=threadIdx.x;
    for (int v=t;v<n;v+=blockDim.x) { need[v]=(v==0); count[v]=incident[v]=0; }
    __syncthreads();
    // A small dependency chain favors one queue owner over repeated barriers.
    if (t) return;
    for (int i=0;i<m;i++) for (int j=0;j<3;j++) {
        int v=rows[5*i+j]; if (v>=0) { count[v]++; incident[v]^=i; }
    }
    int tail=0;
    for (int v=0;v<n;v++) if (count[v]==1) queue[tail++]=v;
    double x=0,y=0;
    for (int head=0;head<tail;head++) {
        int u=queue[head]; if (!count[u]) continue;
        int i=incident[u]; const int* row=rows+5*i;
        int f=(row[2]<0 ? 1 : 2);
        double w=need[u]/(row[0]==u ? f : -1);
        x+=w*row[3]; y+=w*row[4];
        for (int j=0;j<3;j++) { int v=row[j]; if (v<0) continue;
            need[v]-=w*(j==0 ? f : -1); incident[v]^=i;
            if (--count[v]==1) queue[tail++]=v;
        }
    }
    for (int v=0;v<n;v++) if (need[v]!=0) {
        x=y=__longlong_as_double(0x7ff8000000000000LL); break;
    }
    out[0]=x; out[1]=y;
}
"""

SMALL_HISTOGRAM = r"""
extern "C" __global__ void top_ids(const long long* ids, int n, long long* out) {
    __shared__ unsigned count[1024], warpbest[8], winner, top[3];
    int t=threadIdx.x;
    for (int i=t;i<1024;i+=256) count[i]=0;
    __syncthreads();
    for (int i=t;i<n;i+=256) atomicAdd(count+ids[i],1u);
    __syncthreads();
    for (int rank=0;rank<3;rank++) {
        unsigned key=0;
        for (int i=t;i<1024;i+=256) key=max(key,(count[i]<<10)|(1023-i));
        key=__reduce_max_sync(0xffffffffu,key);
        if (!(t%32)) warpbest[t/32]=key;
        __syncthreads();
        if (t<32) {
            key=t<8 ? warpbest[t] : 0;
            key=__reduce_max_sync(0xffffffffu,key);
            if (!t) { winner=1023-(key&1023); top[rank]=winner; count[winner]=0; }
        }
        __syncthreads();
    }
    if (!t) {
        if (top[0]>top[1]) {unsigned z=top[0];top[0]=top[1];top[1]=z;}
        if (top[1]>top[2]) {unsigned z=top[1];top[1]=top[2];top[2]=z;}
        if (top[0]>top[1]) {unsigned z=top[0];top[0]=top[1];top[1]=z;}
        for (int i=0;i<3;i++) out[i]=top[i];
    }
}
"""

WAYPOINTS = r"""
extern "C" __global__ void waypoints(const unsigned char* x, int n, int part,
                                     long long* out) {
    unsigned value=part==1 ? 0 : 6;
    for (int i=threadIdx.x;i<n;i+=32) {
        if (part==1) value+=(i==0 ? x[0]==0 : x[i]<=x[i-1]);
        else value=min(value, (unsigned)(x[i]==0 ? 6 : x[i]));
    }
    value=part==1 ? __reduce_add_sync(0xffffffffu,value)
                  : __reduce_min_sync(0xffffffffu,value);
    if (!threadIdx.x) *out=part==1 ? 6LL*value+x[n-1] : 6LL*(n-1)+value;
}
"""

SHARED_ROOMS = r"""
extern "C" __global__ void shared_rooms(const int* moves, const int4* robots,
        int nr, int cells, int* dist) {
    int r=blockIdx.x, lane=threadIdx.x, base=robots[r].x;
    int size=(r+1==nr ? cells : robots[r+1].x)-base;
    extern __shared__ int buf[];
    int* edges=buf, *d=edges+4*size, *q=d+size;
    __shared__ int tail;
    for (int i=lane;i<4*size;i+=32) edges[i]=moves[4*base+i]-base;
    for (int i=lane;i<size;i+=32) d[i]=-1;
    __syncwarp();
    if (!lane) { int goal=robots[r].z-base; q[0]=goal; d[goal]=0; tail=1; }
    __syncwarp();
    int lo=0,hi=1;
    for(int depth=1;lo<hi;depth++) {
        for(int k=lane;k<4*(hi-lo);k+=32) {
            int w=edges[4*q[lo+k/4]+k%4];
            if (atomicCAS(d+w,-1,depth)==-1) q[atomicAdd(&tail,1)]=w;
        }
        __syncwarp();
        lo=hi; hi=tail;
    }
    for(int i=lane;i<size;i+=32) dist[base+i]=d[i];
}
"""


def day_cases(day):
    """Yield part, CPU, previous resident GPU, candidate factories, preparation."""
    import cupy as cp

    m = importlib.import_module(f"day{day:02d}")
    text = (Path(__file__).parent / "inputs" / f"day{day:02d}.txt").read_text()
    if day == 1:
        ids = np.loadtxt(text.splitlines(), dtype=np.int64)
        x = cp.asarray(ids)
        if ids.min() < 0 or ids.max() >= 1024 or len(ids) >= 1 << 22:
            raise ValueError(
                "The fused histogram needs 10-bit IDs and fewer than 2^22 rows"
            )

        import cudf

        series = cudf.Series(x)
        small = cp.RawKernel(SMALL_HISTOGRAM, "top_ids")
        yield (
            1,
            lambda: sorted(m.dense_top_three(ids)),
            lambda: sorted(m.top_three(series)),
            {
                "cupy_histogram_mapped_graph": MappedCall(
                    lambda out: small((1,), (256,), (x, np.int32(len(ids)), out)),
                    (3,),
                    np.int64,
                ),
            },
            "Dense ID buffers only; histogram and selection execute on every replay.",
        )
    elif day == 2:
        ranks = m.encode(text.encode())
        program = text.strip().encode()
        x = cp.asarray(ranks)
        waypoint_kernel = cp.RawKernel(WAYPOINTS, "waypoints")
        for part in (1, 2):
            cpu = (
                (lambda: m.distance(ranks))
                if part == 1
                else (lambda: m.bytes_distance(program))
            )
            gpu = m.FusedDistance(ranks, part)
            if part == 1:

                def compute():
                    return (
                        6 * (cp.sum(x[1:] <= x[:-1], dtype=cp.int64) + (x[0] == 0))
                        + x[-1]
                    )
            else:

                def compute():
                    return (
                        6 * (x.size - 1)
                        + cp.minimum((x - cp.uint8(1)).min(), 5).astype(cp.int64)
                        + 1
                    )

            yield (
                part,
                cpu,
                gpu.solve,
                {
                    "cupy_reduction_graph": compute,
                    "cupy_waypoints_mapped_graph": MappedCall(
                        lambda out, part=part: waypoint_kernel(
                            (1,), (32,), (x, np.int32(len(ranks)), np.int32(part), out)
                        ),
                        (),
                        np.int64,
                    ),
                },
                "Rank array uploaded; reductions recompute from all ranks.",
            )
    elif day == 5:
        batch = m.parse(text)[None]
        fast = m.GpuSolver(batch, 1)
        # Fixed-width enumeration avoids unique()/flatnonzero() synchronizations.
        keys = batch[0]
        device = cp.asarray(keys, dtype=cp.int64)
        total_values = sum(len(keys) ** k for k in range(4))
        padded = 1 << (total_values - 1).bit_length()
        sorting = []
        index = np.arange(padded)
        width = 2
        while width <= padded:
            stride = width // 2
            while stride:
                sorting.append(
                    (
                        cp.asarray(index ^ stride),
                        cp.asarray(((index & width) == 0) == ((index & stride) == 0)),
                    )
                )
                stride //= 2
            width *= 2

        def press(x, k):
            op = int(keys[k, 0])
            a, b = device[k, 1], device[k, 2]
            if op == m.APPEND:
                return x * b + a
            if op == m.MULTIPLY:
                return x * a
            if op == m.DIVIDE:
                return x // a
            if op == m.BACKSPACE:
                return x // 10
            z = cp.zeros_like(x)
            for digit in range(16):
                d = x % (8 if op == m.OCTAL else 10)
                d = d if op == m.OCTAL else cp.where(d == a, b, d)
                active = (x > 0) | (digit == 0)
                z += cp.where(active, d, 0) * (10**digit)
                x = x // (8 if op == m.OCTAL else 10)
            return z

        def compute():
            x = cp.zeros(1, cp.int64)
            found = [x]
            for _ in range(3):
                expanded = cp.empty((len(keys), x.size), cp.int64)
                for k in range(len(keys)):
                    expanded[k] = press(x, k)
                x = expanded.ravel()
                found.append(x)
            ordered = cp.full(padded, np.iinfo(np.int64).max, cp.int64)
            start = 0
            for values in found:
                ordered[start : start + values.size] = values
                start += values.size
            for partner, minimum in sorting:
                other = ordered[partner]
                ordered = cp.where(
                    minimum, cp.minimum(ordered, other), cp.maximum(ordered, other)
                )
            ordered = ordered[:total_values]
            keep = cp.concatenate((cp.ones(1, bool), ordered[1:] != ordered[:-1]))
            return cp.sum(cp.where(keep, ordered, 0), dtype=cp.int64)

        source = m.CUDA.replace(
            "if (sum) atomicAdd(total, sum);",
            """
            for (int d=16;d;d/=2) sum+=__shfl_down_sync(0xffffffffu,sum,d);
            __syncthreads();
            if (!(threadIdx.x%32)) table[threadIdx.x/32]=sum;
            __syncthreads();
            if (!threadIdx.x) { Value all=0; for(int w=0;w<blockDim.x/32;w++) all+=table[w]; *total=all; }
        """,
        )
        single = cp.RawKernel(source, "triples")
        width = len(keys)
        count = (width + 1) ** 3
        slots = 1 << count.bit_length()

        def single_keypad(out):
            single(
                (1,),
                (256,),
                (
                    fast.keys,
                    np.int32(width),
                    np.int32(count),
                    np.int32(slots),
                    np.uint64(0),
                    out,
                ),
                shared_mem=slots * 8,
            )

        yield (
            1,
            lambda: m.serial_batch(batch, 1),
            fast.solve,
            {
                "cupy_fixed_enumeration_graph": compute,
                "cupy_keypad_mapped_graph": MappedCall(single_keypad, (1,), np.uint64),
            },
            "Button opcode specialization only; all display values and deduplication recompute.",
        )
    elif day == 6:
        ids, edges = m.parse(text)
        neighbors, degree = m.adjacency(len(ids), edges)
        device_ids = cp.asarray(ids)
        for part in (1, 2):
            gpu = m.GpuSolver(ids, edges, part)
            if part == 1:
                cpu = lambda: int(
                    ids[m.diagonal(neighbors, degree, int(np.sqrt(len(ids))) // 2)]
                )

                def compute(out=None, gpu=gpu):
                    out = gpu.out if out is None else out
                    gpu.kernels["diagonal"](
                        (1,),
                        (1,),
                        (
                            gpu.adj,
                            gpu.corners,
                            np.int32(int(np.sqrt(len(ids))) // 2),
                            out,
                        ),
                    )
                    # Return the label itself, to share the same result type.
                    return device_ids[out]
            else:
                query = m.query_indices(ids, 2026)
                cpu = lambda query=query: m.from_border(
                    m.project(neighbors, degree, int(np.sqrt(len(ids))) - 1, query),
                    int(np.sqrt(len(ids))) - 1,
                    m.ANCHORS,
                )

                # Projection remains inside timing. Host alignment is applied by
                # the benchmark adapter after the captured result is returned.
                def compute(out=None, gpu=gpu):
                    out = gpu.out if out is None else out
                    gpu.border.fill(-1)
                    gpu.kernels["project"](
                        (1,),
                        (192,),
                        (
                            gpu.adj,
                            gpu.corners,
                            np.int32(int(np.sqrt(len(ids))) - 1),
                            gpu.indices,
                            gpu.border,
                            out,
                        ),
                    )
                    return out

            yield (
                part,
                cpu,
                gpu.solve,
                {
                    "cupy_prepared_walk_graph": compute,
                    **(
                        {
                            "cupy_projection_mapped_graph": MappedCall(
                                compute, (2, 4), np.int32
                            )
                        }
                        if part == 2
                        else {}
                    ),
                },
                "Both CPU and GPU start with adjacency; no distances are precomputed.",
            )
    elif day == 7:
        for part in (1, 2):
            rows, n = m.parse(text, m.TARGETS[part - 1])
            gpu = m.GpuSolver(rows[None], n)
            funcs = {}
            warp_kernel = cp.RawKernel(
                m.CUDA.replace("__syncthreads()", "__syncwarp()"), "isolate"
            )

            def warp_call(out, gpu=gpu, rows=rows, n=n, warp_kernel=warp_kernel):
                warp_kernel(
                    (1,),
                    (32,),
                    (gpu.rows, np.int32(len(rows)), np.int32(n), out),
                    shared_mem=20 * n + 4 * len(rows),
                )

            funcs["cupy_warp_elimination_mapped_graph"] = MappedCall(
                warp_call, (1, 2), np.float64
            )
            serial_equations = cp.RawKernel(SERIAL_EQUATIONS, "serial_equations")

            def serial_call(
                out, gpu=gpu, rows=rows, n=n, serial_equations=serial_equations
            ):
                serial_equations(
                    (1,),
                    (32,),
                    (gpu.rows, np.int32(len(rows)), np.int32(n), out),
                    shared_mem=20 * n,
                )

            funcs["cupy_serial_elimination_mapped_graph"] = MappedCall(
                serial_call, (1, 2), np.float64
            )
            for block in (32, 64, 128):

                def compute(block=block, gpu=gpu, rows=rows, n=n):
                    gpu.kernel(
                        (1,),
                        (block,),
                        (gpu.rows, np.int32(len(rows)), np.int32(n), gpu.out),
                        shared_mem=20 * n + 4 * len(rows),
                    )
                    return gpu.out

                funcs[f"cupy_elimination_graph_{block}"] = compute
            yield (
                part,
                lambda rows=rows, n=n: m.cpu_solve(rows, n),
                gpu.solve,
                funcs,
                "Parsed equation buffer; every elimination and coordinate calculation remains timed.",
            )
    elif day == 8:
        seed, start, length = m.parse(text)
        for part in (1, 2):
            begin = start + (m.SHIFT if part == 2 else 0)
            gpu = m.GpuSolver(seed, begin, length)
            source = cp.asarray(np.frombuffer(seed.encode(), np.uint8))
            positions = cp.arange(length, dtype=cp.int64) + begin - 1
            # A conservative depth bound based on the interval maximum, with
            # all per-letter reverse mappings still performed on the GPU.
            bound, rounds = begin - 1 + length - 1, 0
            from math import isqrt

            while bound >= len(seed):
                bound = 2 * ((1 + isqrt(8 * max(0, bound - len(seed)) + 1)) // 2)
                rounds += 1

            def compute(positions=positions, rounds=rounds, source=source):
                p = positions.copy()
                for _ in range(rounds + 2):
                    q = cp.maximum(p - len(seed), 0)
                    n = m.blocks(cp, q)
                    mapped = 2 * n - 2 - (q - m.before(cp, n))
                    p = cp.where(p >= len(seed), mapped, p)
                return source[p]

            def mapped_letters(out, gpu=gpu):
                gpu.kernel(
                    ((length + 31) // 32,),
                    (32,),
                    (gpu.input, np.int32(len(seed)), np.int32(length), out),
                )

            yield (
                part,
                lambda begin=begin: m.cpu_solve(seed, begin, length),
                gpu.solve,
                {
                    "cupy_letter_graph": compute,
                    "cupy_letters_mapped_graph": MappedCall(
                        mapped_letters, (length,), np.uint8
                    ),
                },
                "Seed and requested positions uploaded; reverse tracing executes each replay.",
            )
    elif day == 10:
        problem = m.parse(text)
        gpu = m.Gpu(problem)
        gpu.solve(problem, 1)
        serial_rooms = cp.RawKernel(SERIAL_ROOMS, "serial_rooms")
        shared_rooms = cp.RawKernel(SHARED_ROOMS, "shared_rooms")
        moves, robots, regions = gpu.device
        max_room = int(
            np.diff(np.append(problem.robots[:, 0], len(problem.moves))).max()
        )

        def shared_compute(out):
            shared_rooms(
                (len(robots),),
                (32,),
                (moves, robots, np.int32(len(robots)), np.int32(len(moves)), gpu.dist),
                shared_mem=24 * max_room,
            )
            gpu.sums(
                ((len(regions) + 127) // 128,),
                (128,),
                (gpu.dist, robots, regions, np.int32(len(regions)), out),
            )

        def compute(out=None):
            out = gpu.out if out is None else out
            serial_rooms(
                ((len(robots) + 31) // 32,),
                (32,),
                (
                    moves,
                    robots,
                    np.int32(len(robots)),
                    np.int32(len(moves)),
                    gpu.queue,
                    gpu.dist,
                ),
            )
            gpu.sums(
                ((len(regions) + 127) // 128,),
                (128,),
                (gpu.dist, robots, regions, np.int32(len(regions)), out),
            )
            return out

        yield (
            1,
            lambda: m.solve(problem, 1),
            lambda: gpu.solve(None, 1),
            {
                "cupy_serial_rooms_graph": compute,
                "cupy_serial_rooms_mapped_graph": MappedCall(
                    compute, gpu.out.shape, np.int32
                ),
                "cupy_shared_rooms_mapped_graph": MappedCall(
                    shared_compute, gpu.out.shape, np.int32
                ),
            },
            "Move table uploaded; BFS distances and regional sums recompute every replay.",
        )
    elif day == 11:
        batch = m.parse(text)[None]
        gpu = m.Gpu(batch)
        for part in (1, 2):
            gpu.solve(batch, part)

            def compute(out=None, part=part):
                out = gpu.out if out is None else out
                args = (np.int32(batch.shape[1]), np.int64(m.TARGET), out)
                if part == 1:
                    gpu.forward((1,), (32,), (gpu.codes, np.int32(len(batch)), *args))
                else:
                    gpu.count(
                        (len(batch),),
                        (32,),
                        (gpu.codes, *args),
                        shared_mem=(2 * batch.shape[1] + 2) * 16,
                    )
                return out

            yield (
                part,
                lambda part=part: m.cpu(batch, part),
                lambda part=part: gpu.solve(None, part),
                {
                    "cupy_program_graph": compute,
                    "cupy_program_mapped_graph": MappedCall(
                        compute, gpu.out.shape, np.int64
                    ),
                },
                "Parsed instructions uploaded; all instructions and event propagation remain timed.",
            )
    elif day == 12:
        _, routes, costs = m.prepare(*m.parse(text))
        gpu = m.Gpu(routes, costs)
        gpu.solve(routes, costs, m.LEVELS)

        def kernel(out=None):
            out = gpu.output if out is None else out
            gpu.kernel(
                (len(routes),),
                (256,),
                (
                    gpu.routes,
                    gpu.costs,
                    np.int32(routes.shape[1]),
                    np.int32(routes.shape[2]),
                    np.int32(m.LEVELS),
                    out,
                ),
                shared_mem=16 * (routes.shape[1] + 1),
            )
            return out

        yield (
            1,
            lambda: m.serial(routes, costs, m.LEVELS),
            lambda: gpu.solve(None, None, m.LEVELS),
            {
                "cupy_route_kernel_graph": kernel,
                "cupy_route_mapped_graph": MappedCall(
                    kernel, gpu.output.shape, np.int64
                ),
                "cupy_route_library_graph": lambda: m.array_solve(
                    cp, gpu.routes, gpu.costs, m.LEVELS
                ),
            },
            "Both methods start from prepared routes, as in the existing route benchmark; full maze preparation excluded.",
        )


def normalize(day, part, value):
    if day == 6 and part == 2 and np.asarray(value).shape == (2, 4):
        import day06

        # The numerical projection is a fresh result, never a cached answer.
        ids, _ = day06.parse((Path(__file__).parent / "inputs/day06.txt").read_text())
        return day06.from_border(value, int(np.sqrt(len(ids))) - 1, day06.ANCHORS)
    if day == 1:
        return np.sort(np.asarray(value))
    if isinstance(value, str):
        return np.frombuffer(value.encode(), np.uint8)
    return np.asarray(value)


def measure(methods, expected, repeats, normalize_result):
    samples = {k: [] for k in methods}
    names = list(methods)
    for trial in range(5 + repeats):
        for name in names:
            start = perf_counter_ns()
            value = methods[name]()
            elapsed = perf_counter_ns() - start
            np.testing.assert_array_equal(
                np.asarray(normalize_result(value)).ravel(),
                np.asarray(expected).ravel(),
                err_msg=name,
            )
            if trial >= 5:
                samples[name].append(elapsed)
        names.reverse()
    return {
        "median_us": {k: median(v) / 1000 for k, v in samples.items()},
        "samples_ns": samples,
    }


def run(args):
    import numba

    import day11

    numba.set_num_threads(4)
    report = {
        "environment": day11.environment(True),
        "day": args.day,
        "timing": "Prepared resident input to host answer; setup excluded and separately recorded",
        "warmups": 5,
        "device_timing_note": "CUDA event interval over 100 Python-submitted graph launches; includes submission gaps. Mapped variants also write host memory.",
        "repeats": args.repeats,
        "results": [],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    setup_start = perf_counter_ns()
    for part, cpu, previous, factories, preparation in day_cases(args.day):
        expected = normalize(args.day, part, cpu())
        methods = {"cpu_prepared": cpu, "previous_gpu": previous}
        row = {
            "part": part,
            "preparation": preparation,
            "case_setup_ms": (perf_counter_ns() - setup_start) / 1e6,
            "candidates": {},
            "errors": {},
        }
        for name, compute in factories.items():
            start = perf_counter_ns()
            try:
                plan = Plan(compute)
                transform = lambda value: value
                if args.day == 8:
                    transform = lambda value: bytes(value).decode("ascii")
                if args.day == 6 and part == 2:
                    import day06

                    ids, _ = day06.parse(
                        (Path(__file__).parent / "inputs/day06.txt").read_text()
                    )
                    span = int(np.sqrt(len(ids))) - 1
                    transform = lambda value, span=span: day06.from_border(
                        value, span, day06.ANCHORS
                    )
                methods[name] = lambda plan=plan, transform=transform: transform(
                    plan.solve()
                )
                np.testing.assert_array_equal(
                    np.asarray(normalize(args.day, part, methods[name]())).ravel(),
                    expected.ravel(),
                )
                row["candidates"][name] = {
                    "capture_setup_ms": (perf_counter_ns() - start) / 1e6,
                    "device_graph_us": plan.device_us(),
                }
            except (
                RuntimeError,
                ValueError,
                TypeError,
                AssertionError,
                MemoryError,
            ) as exc:
                methods.pop(name, None)
                row["errors"][name] = repr(exc)
                print(traceback.format_exc(), flush=True)
        row.update(
            measure(
                methods,
                expected,
                args.repeats,
                lambda value, part=part: normalize(args.day, part, value),
            )
        )
        isolated = []
        for trial in range(5 + args.repeats):
            start = perf_counter_ns()
            value = cpu()
            elapsed = perf_counter_ns() - start
            np.testing.assert_array_equal(
                np.asarray(normalize(args.day, part, value)).ravel(), expected.ravel()
            )
            if trial >= 5:
                isolated.append(elapsed)
        row["cpu_isolated_us"] = median(isolated) / 1000
        row["cpu_isolated_samples_ns"] = isolated
        row["answer"] = expected.tolist()
        report["results"].append(row)
        args.output.write_text(json.dumps(report, indent=2) + "\n")
        print(
            json.dumps({k: v for k, v in row.items() if k != "samples_ns"}), flush=True
        )
        setup_start = perf_counter_ns()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--day", type=int, choices=(1, 2, 5, 6, 7, 8, 10, 11, 12))
    p.add_argument("--output", type=Path)
    p.add_argument("--self-test", action="store_true")
    p.add_argument("--repeats", type=int, default=31)
    args = p.parse_args()
    if args.self_test:
        import os
        import unittest

        os.environ["PREPARED_TEST_GPU"] = "1"
        suite = unittest.defaultTestLoader.discover(
            "tests", pattern="test_prepared_gpu.py"
        )
        if not unittest.TextTestRunner(verbosity=2).run(suite).wasSuccessful():
            raise SystemExit(1)
    else:
        if args.day is None or args.output is None:
            p.error("--day and --output are required unless --self-test is set")
        if args.repeats < 1:
            p.error("--repeats must be positive")
        run(args)
