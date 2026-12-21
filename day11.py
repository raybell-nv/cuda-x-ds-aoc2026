# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["numpy==2.4.6", "numba==0.64.0"]
# ///
"""Run conditional arithmetic and count all integer inputs for a target."""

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

EXAMPLE = """acc = acc + 48 if acc < 460
acc = 1538 - acc
acc = 2109 - acc if acc > 1055
acc = acc + 513
acc = acc + -8 if acc > 1554
acc = 3937 - acc
acc = 4773 - acc if acc > 2385
acc = acc + 1 if acc > 2380
acc = 4765 - acc if acc < 2382
acc = acc + -1 if acc < 2384
acc = 4769 - acc if acc < 2385
acc = acc + -359"""
TARGET = 2026
WARMUPS = 3
SIZES = (1, 8, 64, 512, 4096, 32768)
LINE = re.compile(r"acc = (?:acc \+ (-?\d+)|(-?\d+) - acc)(?: if acc ([<>]) (-?\d+))?")


def parse(text):
    """Rows encode (s, b, test, h). Apply s*x+b on x<h, x>=h or everywhere."""
    rows = []
    radius = TARGET
    conditions = 0
    for number, line in enumerate(text.strip().splitlines(), 1):
        match = LINE.fullmatch(line)
        if not match:
            raise ValueError(f"Invalid instruction on line {number}")
        add, reflect, condition, value = match.groups()
        s = 1 if add is not None else -1
        b = int(add if add is not None else reflect)
        test = {None: 0, "<": -1, ">": 1}[condition]
        h = int(value or 0) + (test == 1)
        rows.append((s, b, test, h))
        radius += abs(b)
        conditions += bool(test)
    if not rows:
        raise ValueError("Empty program")
    # Guard all mapped endpoints (including a reflection's +1) and
    # intermediate sums of jumps. Each condition at most doubles a count.
    max_pos = max(radius + 1, max(abs(r[3]) for r in rows))
    mass = min(1 << conditions, 2 * radius + 1)
    if (
        max(max_pos + radius - TARGET + len(rows), 2 * (conditions + 1) * mass)
        >= 1 << 63
    ):
        raise OverflowError("Signed 64-bit arithmetic cannot be guaranteed")
    return np.asarray(rows, dtype=np.int64)


def reference(program, part):
    """Independent Python check using ranks in the set of valid suffix inputs."""
    ops = program.tolist()
    if part == 1:
        x = TARGET
        for s, b, test, h in ops:
            if not test or (x < h) == (test < 0):
                x = s * x + b
        return x
    totals = [1] * (len(ops) + 1)

    def below(start, t):
        # Count values strictly below t. A reflection turns a prefix into
        # a suffix. Iteratively carry the sign and offset of the result.
        offset, sign = 0, 1
        for j in range(start, len(ops)):
            s, b, test, h = ops[j]
            if test and t > h:
                offset += sign * (totals[j] - totals[j + 1])
            if not test or (t <= h) == (test < 0):
                if s < 0:
                    offset += sign * totals[j + 1]
                    sign = -sign
                t = s * t + b + (s < 0)
        return offset + sign * (TARGET < t)

    for i in reversed(range(len(ops))):
        s, b, test, h = ops[i]
        total = totals[i + 1]
        if test:
            left = below(i + 1, h)
            mapped = below(i + 1, s * h + b + (s < 0))
            if s < 0:
                mapped = total - mapped
            total += test * (left - mapped)
        totals[i] = total
    return totals[0]


@njit
def forward(program):
    x = TARGET
    for s, b, test, h in program:
        if not test or (x < h) == (test < 0):
            x = s * x + b
    return x


@njit
def count(program):
    """Move signed interval boundaries without enumerating starting IDs."""
    # Each inverse step increases |x| by at most |b|, even on a reflection.
    radius = TARGET
    for i in range(len(program)):
        radius += abs(program[i, 1])
    events = np.empty((2 * len(program) + 2, 2), np.int64)
    events[0, 0], events[0, 1] = -radius, 1
    events[1, 0], events[1, 1] = radius + 1, -1
    n = 2
    for s, b, test, h in program:
        # An integer interval [lo, hi) reflects to [b+1-hi, b+1-lo).
        shift = b + (s < 0)
        left = 0
        for j in range(n):
            pos, delta = events[j, 0], events[j, 1]
            if pos < h:
                left += delta
            if not test or (pos < h) == (test < 0):
                events[j, 0] = s * pos + shift
                events[j, 1] = s * delta
        if test:
            # Old events at h belong to the right half. Close the left
            # half at h and reopen the right with the same multiplicity.
            events[n, 0], events[n, 1] = h, -test * left
            events[n + 1, 0], events[n + 1, 1] = s * h + shift, s * test * left
            n += 2
    answer = 0
    for j in range(n):
        if events[j, 0] <= TARGET:
            answer += events[j, 1]
    return answer


def solve(program, part):
    if part not in (1, 2):
        raise ValueError("Expected part 1 or 2")
    return int(forward(program) if part == 1 else count(program))


def _batch(batch, part):
    out = np.empty(len(batch), np.int64)
    for i in prange(len(batch)):
        out[i] = forward(batch[i]) if part == 1 else count(batch[i])
    return out


serial = njit(_batch)
parallel_cpu = njit(parallel=True)(_batch)


def cpu(batch, part, parallel=False):
    if part not in (1, 2):
        raise ValueError("Expected part 1 or 2")
    return (parallel_cpu if parallel else serial)(batch, part)


def synthetic(n, seed):
    """Distinct 64-instruction programs. Each has at least one valid start."""
    rng = np.random.default_rng(seed)
    batch = np.zeros((n, 64, 4), dtype=np.int64)
    batch[:, :, 0] = rng.choice([-1, 1], (n, 64))
    batch[:, :, 1] = rng.integers(-10000, 10001, (n, 64))
    batch[:, ::2, 2] = rng.choice([-1, 1], (n, 32))
    batch[:, ::2, 3] = rng.integers(-30000, 30001, (n, 32))
    x = rng.integers(-50000, 50001, n)
    for s, b, test, h in batch.transpose(1, 2, 0)[:-1]:
        x = np.where((test == 0) | ((x < h) == (test < 0)), s * x + b, x)
    batch[:, -1, 0] = 1
    batch[:, -1, 1] = TARGET - x
    return batch


CUDA = r"""
using I = long long;
extern "C" __global__ void run(const longlong4* in, int n, int steps, I target, I* out) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i>=n) return;
    I x=target;
    for (int k=0;k<steps;k++) {
        longlong4 op=in[i*steps+k];
        if (!op.z || (x<op.w)==(op.z<0)) x=op.x*x+op.y;
    }
    out[i]=x;
}

__device__ I sum_warp(I value) {
    for (int delta=16;delta;delta/=2) {
        I other=__shfl_down_sync(0xffffffff,value,delta);
        // Lanes without a partner would add their own value and could overflow.
        if (threadIdx.x<delta) value+=other;
    }
    return value;
}

extern "C" __global__ void count_ids(const longlong4* in, int steps, I target, I* out) {
    // One warp per program. Signed jumps can share positions.
    int i=blockIdx.x, lane=threadIdx.x;
    in+=i*steps;
    extern __shared__ longlong2 events[];
    I r=0;
    for (int j=lane;j<steps;j+=32) {
        I b=in[j].y;
        r+=b<0 ? -b : b;
    }
    r=sum_warp(r)+target;
    if (!lane) {
        events[0]=make_longlong2(-r,1);
        events[1]=make_longlong2(r+1,-1);
    }
    __syncwarp();
    int n=2;
    for (int k=0;k<steps;k++) {
        longlong4 op=in[k];
        I s=op.x, b=op.y+(s<0), test=op.z, h=op.w;
        I left=0;
        for (int j=lane;j<n;j+=32) {
            longlong2 e=events[j];
            if (e.x<h) left+=e.y;
            if (!test || (e.x<h)==(test<0))
                events[j]=make_longlong2(s*e.x+b,s*e.y);
        }
        if (test) {
            I weight=test*sum_warp(left);
            if (!lane) {
                events[n]=make_longlong2(h,-weight);
                events[n+1]=make_longlong2(s*h+b,s*weight);
            }
            n+=2;
        }
        __syncwarp();
    }
    I answer=0;
    for (int j=lane;j<n;j+=32)
        if (events[j].x<=target) answer+=events[j].y;
    answer=sum_warp(answer);
    if (!lane) out[i]=answer;
}
"""


class Gpu:
    """Upload parsed program batches, with a separate resident timing."""

    def __init__(self, batch):
        import cupy as cp

        self.cp = cp

        # Let CuPy fuse the column expressions; no hand-written CUDA is needed.
        @cp.fuse()
        def column_step(x, s, b, test, h):
            return cp.where((test == 0) | ((x < h) == (test < 0)), s * x + b, x)

        self.column_step = column_step

        @cp.fuse()
        def event_step(position, weight, limit, flip, sign, shift):
            below = position < limit
            apply = below != flip
            return (cp.where(apply, sign * position + shift, position),
                    cp.where(apply, sign * weight, weight), weight * below)

        self.event_step = event_step
        self.codes = cp.empty(batch.shape, dtype=cp.int64)
        self.out = cp.empty(len(batch), dtype=cp.int64)
        self.staged = False
        self.max_shared = cp.cuda.Device().attributes["MaxSharedMemoryPerBlock"]
        mod = cp.RawModule(code=CUDA)
        self.forward = mod.get_function("run")
        self.count = mod.get_function("count_ids")

    def solve(self, batch, part, *, columns=None):
        if batch is not None:
            self.codes.set(batch)
            self.staged = True
        if not self.staged:
            raise ValueError("Upload a batch first")
        n, steps, _ = self.codes.shape
        if part == 1 and columns:
            return self.column_solve(columns)
        if part == 2 and columns == "cupy":
            return self.column_count()
        args = (np.int32(steps), np.int64(TARGET), self.out)
        if part == 1:
            self.forward(((n + 127) // 128,), (128,), (self.codes, np.int32(n), *args))
        elif part == 2:
            shared = (2 * steps + 2) * 16
            if shared > self.max_shared:
                raise ValueError("Program exceeds shared memory per block")
            self.count((n,), (32,), (self.codes, *args), shared_mem=shared)
        else:
            raise ValueError("Expected part 1 or 2")
        return self.out.get()

    def column_solve(self, backend):
        """Apply the same Part 1 operations as columns in CuPy and cuDF."""
        cp = self.cp
        columns = cp.ascontiguousarray(self.codes.transpose(1, 2, 0))
        x = cp.full(len(self.codes), TARGET, dtype=cp.int64)
        if backend == "cudf":
            import cudf

            x = cudf.Series(x)
            for row in columns:
                s, b, test, h = map(cudf.Series, row)
                mask = (test == 0) | ((x < h) == (test < 0))
                x = (s * x + b).where(mask, x)
            return x.to_numpy()
        for s, b, test, h in columns:
            x = self.column_step(x, s, b, test, h)
        return x.get()

    def column_count(self):
        """Part 2 as count(), with each event slot a row across all programs.

        ev[0] holds positions and ev[1] signed multiplicities, shaped
        (2, slots, programs). Unused slots carry zero weight, so programs
        with different conditions share one layout.
        """
        cp = self.cp
        columns = cp.ascontiguousarray(self.codes.transpose(2, 1, 0))
        _, b, test, h = columns
        # The parse() guard per program. If every bound fits 32 bits, so do
        # all events and partial sums, and the loop moves half the bytes.
        radius = TARGET + cp.abs(b).sum(axis=0)
        conditions = cp.count_nonzero(test, axis=0).astype(cp.int64)
        mass = cp.minimum(cp.left_shift(1, cp.minimum(conditions, 62)), 2 * radius + 1)
        reach = cp.maximum(radius + 1, cp.abs(h).max(axis=0)) + radius - TARGET
        bound = cp.maximum(reach + len(h), 2 * (conditions + 1) * mass).max()
        # Only instructions conditional in some program open new slots.
        # This is the one host synchronization before the loop.
        flags = cp.concatenate((test.any(axis=1), (bound < 1 << 31)[None])).get()
        conditional = set(np.flatnonzero(flags[:-1]).tolist())
        index = sorted(conditional)
        dtype = cp.int32 if flags[-1] else cp.int64
        s, b, test, h = columns.astype(dtype, copy=False)
        shift = b + (s < 0)
        ev = cp.zeros((2, 2 * len(index) + 2, len(self.codes)), dtype)
        ev[0, 0], ev[0, 1] = -radius, radius + 1
        ev[1, 0], ev[1, 1] = 1, -1
        # New event positions do not depend on the counts, so place them now.
        ev[0, 2::2], ev[0, 3::2] = h[index], (s * h + shift)[index]
        gain = cp.stack((-test, s * test), axis=1)[index]
        offset = cp.stack((shift, cp.zeros_like(shift)))[:, :, None, :]
        # An unconditional instruction (test 0) applies everywhere: every
        # position is below the maximum and nothing is flipped.
        limit = cp.where(test == 0, cp.iinfo(dtype).max, h)
        flip = test > 0
        # Fuse the event transforms while keeping the persistent event table.
        left = cp.empty(ev.shape[2], dtype)
        live = 2
        for k in range(len(s)):
            events = ev[:, :live]
            if k not in conditional:
                events *= s[k]
                events += offset[:, k]
                continue
            position, weight, product = self.event_step(
                events[0], events[1], limit[k], flip[k], s[k], shift[k]
            )
            cp.sum(product, axis=0, out=left)
            events[0], events[1] = position, weight
            cp.multiply(gain[(live - 2) // 2], left, out=ev[1, live : live + 2])
            live += 2
        return (ev[1] * (ev[0] <= TARGET)).sum(axis=0, dtype=cp.int64).get()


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
            cuda_driver=cp.cuda.runtime.driverGetVersion(),
            cuda_runtime=cp.cuda.runtime.runtimeGetVersion(),
        )
    return env


def workloads(args):
    yield "example", parse(EXAMPLE)[None, :, :]
    if args.input:
        yield "input", parse(args.input.read_text(encoding="ascii"))[None, :, :]
    for n in args.sizes:
        yield "synthetic", synthetic(n, args.seed)


def benchmark(batch, part, gpu, repeats):
    expected = cpu(batch, part)
    for i in {0, len(batch) // 2, len(batch) - 1}:
        if reference(batch[i], part) != expected[i]:
            raise AssertionError("Reference check failed")
    methods = {
        "numba": lambda: cpu(batch, part),
        "numba_parallel": lambda: cpu(batch, part, parallel=True),
    }
    if part == 1:
        methods["python"] = lambda: [reference(p, 1) for p in batch]
    if gpu is not None:
        methods["cupy"] = lambda: gpu.solve(batch, part)
        methods["cupy_resident"] = lambda: gpu.solve(None, part)
        methods["cupy_columns"] = lambda: gpu.solve(batch, part, columns="cupy")
        methods["cupy_columns_resident"] = lambda: gpu.solve(None, part, columns="cupy")
        if part == 1:
            methods["cudf"] = lambda: gpu.solve(batch, 1, columns="cudf")
    samples = {}
    for name, fn in methods.items():
        values = []
        for _ in range(WARMUPS + repeats):
            start = perf_counter_ns()
            output = fn()
            elapsed = perf_counter_ns() - start
            if not np.array_equal(expected, output):
                raise AssertionError(f"Incorrect Part {part} results from {name}")
            values.append(elapsed)
        samples[name] = values[WARMUPS:]
    return int(expected[0]), {
        "median_us": {k: median(v) / 1000 for k, v in samples.items()},
        "samples_ns": samples,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path)
    parser.add_argument("--sizes", nargs="*", type=int, default=SIZES)
    parser.add_argument("--repeats", type=int, default=11)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--gpu", action="store_true")
    parser.add_argument("--part", type=int, choices=(1, 2))
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.repeats < 1 or any(n < 1 for n in args.sizes):
        parser.error("Expected positive repeats and program counts")
    report = {
        "environment": environment(args.gpu),
        "seed": args.seed,
        "warmups": WARMUPS,
        "repeats": args.repeats,
        "results": [],
    }
    print(report["environment"], flush=True)
    for case, batch in workloads(args):
        gpu = Gpu(batch) if args.gpu else None
        for part in (args.part,) if args.part else (1, 2):
            first, timing = benchmark(batch, part, gpu, args.repeats)
            if case == "example" and first != (3545, 40)[part - 1]:
                raise AssertionError("Wrong example answer")
            row = {
                "case": case,
                "programs": len(batch),
                "instructions": batch.shape[1],
                "conditions": int(np.count_nonzero(batch[0, :, 2])),
                "part": part,
                **timing,
            }
            if case != "synthetic":
                row["answer"] = first
            report["results"].append(row)
            print(
                case,
                len(batch),
                part,
                row.get("answer", ""),
                row["median_us"],
                flush=True,
            )
    if args.output:
        args.output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
