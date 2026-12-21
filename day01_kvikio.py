# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy>=2,<3", "cupy-cuda13x[ctk]>=14", "kvikio-cu13>=26.6"]
# ///
"""Day 1 Part 1 from warm files. Run with uv run day01_kvikio.py inputs/day01.txt."""

import json
import math
import random
import sys
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
from time import perf_counter_ns

import cupy as cp
import kvikio
import kvikio.defaults as defaults
import numpy as np


def measure(folder, ids, text):
    counts = np.bincount(ids)
    expected = sorted(np.argsort(counts)[-3:].tolist())
    if np.sort(counts)[-4] == min(counts[expected]):
        raise ValueError("Ambiguous top three")
    path = folder / ("ids.txt" if text else "ids.u16")
    conversion_ns = 0
    if text:
        # Each little-endian word holds three decimal digits and a newline.
        records = np.array([f"{i:03d}\n" for i in range(1000)], dtype="S4")
        records[ids].tofile(path)
    else:
        start = perf_counter_ns()
        data = (folder / "ids.txt").read_bytes()
        np.fromstring(data, dtype=np.uint16, sep="\n").tofile(path)
        conversion_ns = perf_counter_ns() - start
    dtype = np.uint32 if text else np.uint16
    device = cp.empty(ids.size, dtype=dtype)
    host = np.frombuffer(
        cp.cuda.alloc_pinned_memory(device.nbytes), dtype=dtype, count=ids.size
    )
    decoded = cp.empty(ids.size, dtype=cp.uint16)
    decode = cp.ElementwiseKernel(
        "uint32 x", "uint16 y", "y=100*(x&15)+10*((x>>8)&15)+((x>>16)&15);", "digits"
    )

    def pinned():
        with path.open("rb", buffering=0) as f:
            if f.readinto(host) != device.nbytes:
                raise IOError("Short read")
        device.set(host)

    def direct():
        with kvikio.CuFile(str(path), "r") as f:
            if f.read(device) != device.nbytes:
                raise IOError("Short KvikIO read")

    samples = {"pinned": [], "kvikio": []}
    methods = [pinned, direct]
    rng = random.Random(2026)
    for trial in range(-3, 31):
        rng.shuffle(methods)
        for read in methods:
            device.fill(0)
            cp.cuda.Device().synchronize()
            start = perf_counter_ns()
            read()
            values = decode(device, decoded) if text else device
            winners = cp.argpartition(cp.bincount(values), -3)[-3:].tolist()
            answer = math.prod(winners)
            elapsed = perf_counter_ns() - start
            if sorted(winners) != expected or answer != math.prod(expected):
                raise ValueError("Wrong answer")
            if trial == -3 and not np.array_equal(values.get(), ids):
                raise ValueError("Wrong IDs")
            if trial >= 0:
                samples["pinned" if read is pinned else "kvikio"].append(elapsed)
    times = {k: median(v) / 1000 for k, v in samples.items()}
    print(ids.size, path.stat().st_size, times, flush=True)
    return dict(
        rows=ids.size,
        format="text" if text else "uint16",
        bytes=path.stat().st_size,
        conversion_ns=conversion_ns,
        answer=answer,
        median_us=times,
        samples_ns=samples,
    )


if __name__ == "__main__":
    report = dict(
        gpu=cp.cuda.runtime.getDeviceProperties(0)["name"].decode(),
        cupy=cp.__version__,
        numpy=np.__version__,
        kvikio=kvikio.__version__,
        compat=str(defaults.get("compat_mode")),
        compat_preferred=defaults.is_compat_mode_preferred(),
        gds_threshold=defaults.get("gds_threshold"),
        results=[],
    )
    print(report, flush=True)
    original = Path(sys.argv[1]).read_bytes()
    for n in [0, 100_000, 1_000_000, 10_000_000]:
        if n:
            rng = np.random.default_rng(2026)
            ids = rng.integers(4, 101, size=n)
            ids[: n // 10] = 1
            ids[n // 10 : n * 18 // 100] = 2
            ids[n * 18 // 100 : n * 24 // 100] = 3
            rng.shuffle(ids)
            ids = ids.astype(np.uint16)
        else:
            ids = np.fromstring(original, dtype=np.uint16, sep="\n")
        with TemporaryDirectory(dir=".") as tmp:
            for text in [True, False]:
                report["results"].append(measure(Path(tmp), ids, text))
    Path("day01-kvikio.json").write_text(json.dumps(report, indent=2) + "\n")
