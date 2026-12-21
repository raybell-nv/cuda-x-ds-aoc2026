# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = [
#   "numpy==2.4.6", "numba==0.64.0", "pandas==3.0.6",
#   "cudf-cu13==26.12.0", "cupy-cuda13x[ctk]==14.3.0",
#   "cuvs-cu13==26.12.0", "libcuvs-cu13==26.12.0", "cuda-toolkit==13.4.3",
# ]
# ///
"""Day 1 selection only, from resident frequency counts to three IDs in Python."""

import argparse
import ctypes as ct
import json
import platform
from collections import Counter
from importlib.metadata import version
from pathlib import Path
from statistics import median
from time import perf_counter_ns

import numpy as np
import pandas as pd
from numba import njit

from data_processing import SEED, frequency_ids
from day01 import cpu_model, reference

ROOT = Path(__file__).resolve().parent
WARMUPS = 5


def table(ids):
    """Keep only observed IDs and avoid putting the three leaders first."""
    keys, counts = np.unique(ids, return_counts=True)
    if len(keys) < 3 or counts.max() > 2**24:
        raise ValueError(
            "Need at least three IDs and counts exactly representable in float32"
        )
    order = np.random.default_rng(SEED).permutation(len(keys))
    return keys[order].astype(np.int64), counts[order].astype(np.float32)


def rarest(ids):
    last = Counter(map(int, ids)).most_common()[-4:]
    if len(last) < 3 or (len(last) == 4 and last[0][1] == last[1][1]):
        raise ValueError("Need an unambiguous set of three rarest IDs")
    return sorted(key for key, _ in last[-3:])


class CuvsMinK:
    """Bind cuvs/selection/select_k.h from the 26.12 wheel without a compiler."""

    def __init__(self, scores, k):
        import cupy as cp
        import libcuvs
        from cuvs.common import Resources

        stream = cp.cuda.get_current_stream()
        self.handle = Resources(stream=stream.ptr)
        self.lib = next(
            lib for lib in libcuvs.load_library() if hasattr(lib, "cuvsSelectK")
        )
        self.lib.cuvsSelectK.argtypes = [
            ct.c_size_t,
            ct.c_void_p,
            ct.c_void_p,
            ct.c_void_p,
        ]
        self.lib.cuvsSelectK.restype = ct.c_int
        self.lib.cuvsGetLastErrorText.restype = ct.c_char_p
        if scores.ndim != 2 or not 1 <= k <= scores.shape[1] or scores.dtype != cp.float32:
            raise ValueError("Expected a float32 matrix with at least k columns")
        self.indices = cp.empty((len(scores), k), dtype=cp.int64)
        values = cp.empty((len(scores), k), dtype=cp.float32)
        # The C function borrows DLManagedTensor pointers. Keep their owning
        # capsules alive across calls, including the preallocated value output.
        self.capsules = [
            array.__dlpack__(stream=stream.ptr)
            for array in (scores, values, self.indices)
        ]
        pointer = ct.pythonapi.PyCapsule_GetPointer
        pointer.argtypes = [ct.py_object, ct.c_char_p]
        pointer.restype = ct.c_void_p
        self.tensors = [pointer(capsule, b"dltensor") for capsule in self.capsules]

    def positions(self):
        if self.lib.cuvsSelectK(self.handle.get_c_obj(), *self.tensors) != 1:
            raise RuntimeError(self.lib.cuvsGetLastErrorText())
        return self.indices


class CuvsMinThree(CuvsMinK):
    def __init__(self, scores):
        super().__init__(scores.reshape(1, -1), 3)

    def positions(self):
        return super().positions()[0]


def frame_select(series, smallest):
    top = series.nsmallest(3) if smallest else series.nlargest(3)
    return top.index.to_numpy().tolist()


def partition(xp, keys, counts, smallest):
    if smallest:
        idx = xp.argpartition(counts, 2)[:3]
    else:
        idx = xp.argpartition(counts, -3)[-3:]
    return keys[idx].tolist()


@njit
def scan(keys, counts, smallest):
    """Single-thread CPU control specialized to k=3."""
    a = b = c = -np.inf
    first = second = third = 0
    for i in range(len(counts)):
        score = -counts[i] if smallest else counts[i]
        if score > c:
            c, third = score, i
            if c > b:
                b, c, second, third = c, b, third, second
                if b > a:
                    a, b, first, second = b, a, second, first
    return [keys[first], keys[second], keys[third]]


def methods(keys, counts, smallest):
    import cudf
    import cupy as cp

    host = pd.Series(counts, index=keys)
    ids, freq = cp.asarray(keys), cp.asarray(counts)
    device = cudf.Series(freq, index=ids)
    # cuvsSelectK takes minima only. Charge the sign change to every top-three
    # call and time the same formulation with CuPy as a second control.
    scores = freq if smallest else cp.empty_like(freq)
    selector = CuvsMinThree(scores)

    def cuvs():
        if not smallest:
            cp.negative(freq, out=scores)
        return ids[selector.positions()].tolist()

    def cupy_negated():
        cp.negative(freq, out=scores)
        return partition(cp, ids, scores, True)

    cpu = {
        "numpy": lambda: partition(np, keys, counts, smallest),
        "pandas": lambda: frame_select(host, smallest),
        "numba": lambda: scan(keys, counts, smallest),
    }
    gpu = {
        "cudf": lambda: frame_select(device, smallest),
        "cupy": lambda: partition(cp, ids, freq, smallest),
        "cuvs": cuvs,
    }
    if not smallest:
        gpu["cupy_negated"] = cupy_negated
    return cpu, gpu


def count_and_select(ids, nkeys):
    """Second experiment. Start each query with the same raw IDs on the L4."""
    import cudf
    import cupy as cp

    raw = cudf.Series(cp.asarray(ids))
    scores = cp.empty(nkeys, dtype=cp.float32)
    selector = CuvsMinThree(scores)

    def select(method):
        counts = raw.value_counts(sort=False)
        keys = counts.index.values
        if method == "cupy":
            return partition(cp, keys, counts.values, False)
        # Include conversion of the integer counts in both minimum searches.
        cp.negative(counts.values, out=scores)
        if method == "cuvs":
            return keys[selector.positions()].tolist()
        return partition(cp, keys, scores, True)

    return {
        "cudf_sorted": lambda: raw.value_counts().index[:3].to_numpy().tolist(),
        "cudf_nlargest": lambda: frame_select(raw.value_counts(sort=False), False),
        "cudf_cupy": lambda: select("cupy"),
        "cudf_cupy_negated": lambda: select("cupy_negated"),
        "cudf_cuvs": lambda: select("cuvs"),
    }


def measure(cpu, gpu, sync, expected, repeats):
    """Rotate the first method each round and check every actual ID after timing."""
    runs = {**cpu, **gpu}
    names = list(runs)
    samples = {name: [] for name in names}
    sync()
    for trial in range(WARMUPS + repeats):
        for name in names:
            solve = runs[name]
            start = perf_counter_ns()
            ids = solve()
            if name in gpu:
                sync()
            elapsed = perf_counter_ns() - start
            if sorted(ids) != expected:
                raise AssertionError(f"{name} returned {ids}, expected {expected}")
            if trial >= WARMUPS:
                samples[name].append(elapsed)
        names.append(names.pop(0))
    return samples


def workloads():
    ids = np.loadtxt(ROOT / "inputs/day01.txt", dtype=np.int64)
    yield "input", ids, False
    yield "input", ids, True
    for keys in (100, 1_000_000):
        yield "synthetic", frequency_ids(10_000_000, keys), False


def timings(cpu, gpu, expected, repeats):
    import cupy as cp

    samples = measure(cpu, gpu, cp.cuda.runtime.deviceSynchronize, expected, repeats)
    times = {name: median(ns) / 1000 for name, ns in samples.items()}
    print(times, flush=True)
    return {"median_us": times, "samples_ns": samples}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repeats", type=int, default=51)
    parser.add_argument(
        "--output", type=Path, default=ROOT / "inputs/recheck/day01-selection-l4.json"
    )
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("Expected at least one timed trial")

    import cupy as cp
    from rmm import mr
    from rmm.allocators.cupy import rmm_cupy_allocator

    pool = mr.PoolMemoryResource(
        mr.get_current_device_resource(), initial_pool_size=256 << 20
    )
    mr.set_current_device_resource(pool)
    cp.cuda.set_allocator(rmm_cupy_allocator)
    env = {
        "cpu": cpu_model(),
        "gpu": cp.cuda.runtime.getDeviceProperties(0)["name"].decode(),
        "python": platform.python_version(),
        "cuda_driver": cp.cuda.runtime.driverGetVersion(),
        "cuda_runtime": cp.cuda.runtime.runtimeGetVersion(),
        "allocator": type(pool).__name__,
        **{
            name: version(name)
            for name in (
                "numpy",
                "pandas",
                "numba",
                "cupy-cuda13x",
                "cudf-cu13",
                "cuvs-cu13",
                "libcuvs-cu13",
                "rmm-cu13",
            )
        },
    }
    results = []
    with cp.cuda.Stream():
        for case, ids, smallest in workloads():
            keys, counts = table(ids)
            expected = rarest(ids) if smallest else reference(ids)
            part = 2 if smallest else 1
            print(case, part, len(keys), "selection", flush=True)
            row = {
                "case": case,
                "part": part,
                "rows": len(ids),
                "keys": len(keys),
                **timings(*methods(keys, counts, smallest), expected, args.repeats),
            }
            if len(keys) == 1_000_000:
                print("Counting and selection", flush=True)
                row["count_and_select"] = timings(
                    {}, count_and_select(ids, len(keys)), expected, args.repeats
                )
            results.append(row)
    report = {
        "environment": env,
        "seed": SEED,
        "warmups": WARMUPS,
        "repeats": args.repeats,
        "precomputed_counts": "float32",
        "selector": "libcuvs_c.cuvsSelectK",
        "ids": "int64",
        "results": results,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
