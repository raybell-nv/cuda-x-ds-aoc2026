# /// script
# requires-python = ">=3.12"
# dependencies = [
#   "numpy>=2,<3",
#   "pyarrow>=20",
#   "cupy-cuda13x[ctk]>=14.0.1",
#   "cudf-cu13==26.12.*",
# ]
# ///
"""Measure time to a synchronized, numeric GPU array on a CUDA 13 Linux machine."""

import argparse
import hashlib
import json
import random
import re
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
from time import perf_counter_ns

import cudf
import cupy as cp
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq


def loaders(path, folder, ids, fixed_width):
    raw = folder / "ids.u16"
    npy = folder / "ids.npy"
    parquet = folder / "ids.parquet"
    writes = {}
    for file, save in (
        (raw, lambda: ids.tofile(raw)),
        (npy, lambda: np.save(npy, ids)),
        (parquet, lambda: pq.write_table(pa.table({"id": ids}), parquet)),
    ):
        start = perf_counter_ns()
        save()
        writes[file.suffix] = perf_counter_ns() - start

    # Reuse the buffers only in the explicitly named preallocated cases.
    pinned = cp.cuda.alloc_pinned_memory(ids.nbytes)
    host = np.frombuffer(pinned, dtype=ids.dtype, count=ids.size)
    host[:] = ids
    device = cp.empty(ids.shape, dtype=ids.dtype)

    def copy_into(source):
        device.set(source)
        return device

    def read_into(file, buf):
        with file.open("rb", buffering=0) as f:
            if f.readinto(buf) != buf.nbytes:
                raise OSError(f"Short read from {file}")
        return buf

    def parse_text():
        return np.fromstring(path.read_bytes(), dtype="<u2", sep="\n")

    methods = {
        "array": lambda: cp.asarray(ids),
        "array_preallocated": lambda: copy_into(ids),
        "pinned_preallocated": lambda: copy_into(host),
        "text_numpy": lambda: cp.asarray(parse_text()),
        "text_numpy_preallocated": lambda: copy_into(parse_text()),
        "text_cudf": lambda: (
            cudf.read_csv(path, header=None, names=["id"], dtype={"id": "uint16"})[
                "id"
            ].values
        ),
        "raw": lambda: cp.asarray(np.frombuffer(raw.read_bytes(), dtype="<u2")),
        "raw_pinned_preallocated": lambda: copy_into(read_into(raw, host)),
        "npy": lambda: cp.load(npy, allow_pickle=False),
        "parquet_cudf": lambda: cudf.read_parquet(parquet)["id"].values,
        "parquet_arrow": lambda: cp.asarray(pq.read_table(parquet)["id"].to_numpy()),
    }
    if fixed_width:
        # Pack each ASCII "DDD\n" record into one little-endian 32-bit word.
        decode = cp.ElementwiseKernel(
            "uint32 row",
            "uint16 id",
            "id = 100*(row & 15) + 10*((row >> 8) & 15) + ((row >> 16) & 15);",
            "decode_three_digits",
        )

        def text_cuda():
            words = np.frombuffer(path.read_bytes(), dtype="<u4")
            return decode(cp.asarray(words))

        staging = cp.cuda.alloc_pinned_memory(ids.size * 4)
        records = np.frombuffer(staging, dtype="<u4", count=ids.size)
        gpu_records = cp.empty(ids.shape, dtype=cp.uint32)

        def text_cuda_preallocated():
            gpu_records.set(read_into(path, records))
            return decode(gpu_records, device)

        methods["text_cuda"] = text_cuda
        methods["text_cuda_preallocated"] = text_cuda_preallocated
    sizes = {file.suffix: file.stat().st_size for file in (path, raw, npy, parquet)}
    return methods, sizes, writes


def measure(methods, ids, repeats):
    sync = cp.cuda.Device().synchronize
    samples = {name: [] for name in methods}
    order = list(methods)
    rng = random.Random(2026)
    for trial in range(repeats + 3):
        rng.shuffle(order)
        for name in order:
            sync()
            start = perf_counter_ns()
            result = methods[name]()
            sync()
            elapsed = perf_counter_ns() - start
            if result.dtype != ids.dtype or not np.array_equal(cp.asnumpy(result), ids):
                raise AssertionError(f"Incorrect GPU values or dtype from {name}")
            del result
            if trial >= 3:
                samples[name].append(elapsed)
    return samples


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--repeats", type=int, default=101)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("Use at least one repeat.")
    data = args.input.read_bytes()
    values = [int(line) for line in data.splitlines()]
    if not values or min(values) < 0 or max(values) > 65535:
        parser.error("Expected one unsigned 16-bit ID per line.")
    ids = np.asarray(values, dtype="<u2")
    fixed_width = re.fullmatch(rb"(?:[0-9]{3}\n)+", data) is not None
    with TemporaryDirectory() as tmp:
        methods, sizes, writes = loaders(args.input, Path(tmp), ids, fixed_width)
        samples = measure(methods, ids, args.repeats)
    medians = {name: median(times) / 1000 for name, times in samples.items()}
    print(f"{len(ids):,} IDs, {args.repeats} warm trials. Bytes: {sizes}")
    for name, us in sorted(medians.items(), key=lambda item: item[1]):
        print(f"{name:28} {us:10.3f} us")
    if args.output:
        report = {
            "gpu": cp.cuda.runtime.getDeviceProperties(cp.cuda.Device().id)[
                "name"
            ].decode(),
            "numpy": np.__version__,
            "cupy": cp.__version__,
            "cudf": cudf.__version__,
            "pyarrow": pa.__version__,
            "rows": len(ids),
            "input_sha256": hashlib.sha256(data).hexdigest(),
            "file_bytes": sizes,
            "initial_write_ns": writes,
            "repeats": args.repeats,
            "median_us": medians,
            "samples_ns": samples,
        }
        args.output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
