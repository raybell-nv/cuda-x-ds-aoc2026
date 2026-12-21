# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = [
#   "numpy==2.4.6", "numba==0.64.0", "pandas==3.0.6",
#   "cudf-cu13==26.12.0", "cupy-cuda13x[ctk]==14.3.0",
#   "cuvs-cu13==26.12.0", "libcuvs-cu13==26.12.0", "cuda-toolkit==13.4.3",
# ]
# ///
"""Check cuVS selection and a dense-histogram alternative to cuDF counting."""

import argparse
import json
from functools import partial
from pathlib import Path

import day01_selection as selection


def histogram_select(cp, data, bins, selector):
    cp.negative(cp.bincount(data, minlength=len(bins)), out=bins)
    return selector.positions().tolist()


def run(args):
    import cupy as cp
    from rmm import mr
    from rmm.allocators.cupy import rmm_cupy_allocator

    pool = mr.PoolMemoryResource(
        mr.get_current_device_resource(), initial_pool_size=512 << 20
    )
    mr.set_current_device_resource(pool)
    cp.cuda.set_allocator(rmm_cupy_allocator)
    report = {
        "environment": {
            "gpu": cp.cuda.runtime.getDeviceProperties(0)["name"].decode(),
            "cupy": cp.__version__,
        },
        "warmups": selection.WARMUPS,
        "repeats": args.repeats,
        "count_repeats": args.count_repeats,
        "results": [],
    }
    with cp.cuda.Stream(non_blocking=True):
        for case, ids, smallest in selection.workloads():
            keys, counts = selection.table(ids)
            expected = selection.rarest(ids) if smallest else selection.reference(ids)
            row = {
                "case": case,
                "smallest": smallest,
                "keys": len(keys),
                **selection.timings(
                    *selection.methods(keys, counts, smallest), expected, args.repeats
                ),
            }
            if len(keys) == 1_000_000:
                # This experimental path specializes to the dense synthetic IDs.
                if ids.min() < 0 or ids.max() != len(keys):
                    raise ValueError("Histogram experiment requires dense IDs")
                methods = selection.count_and_select(ids, len(keys))
                data = cp.asarray(ids)
                bins = cp.empty(len(keys) + 1, cp.float32)
                selector = selection.CuvsMinThree(bins)
                methods["histogram_cuvs"] = partial(
                    histogram_select, cp, data, bins, selector
                )
                row["count_and_select"] = selection.timings(
                    {}, methods, expected, args.count_repeats
                )
            report["results"].append(row)
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repeats", type=int, default=31)
    parser.add_argument("--count-repeats", type=int, default=21)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if args.repeats < 1 or args.count_repeats < 1:
        parser.error("repeat counts must be positive")
    run(args)
