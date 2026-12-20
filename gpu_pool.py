"""Run a benchmark script with an RMM device pool for cuDF and cuGraph.

    python gpu_pool.py day05.py --gpu --output out.json

cuDF and pylibcugraph allocate through RMM, which defaults to a direct
cudaMalloc for every buffer. Reserving a pool up front removes allocation
from every timed call, the way a long-running data pipeline is configured.
CuPy keeps its own memory pool, which already reuses allocations and is safe
inside the CUDA graph captures several solvers use. The RMM pool takes half
of the free device memory so CuPy keeps the rest.
"""

import runpy
import sys


def setup(fraction=0.5):
    from rmm import mr

    free, _ = mr.available_device_memory()
    size = round(free * fraction / 256) * 256
    mr.set_current_device_resource(
        mr.PoolMemoryResource(mr.CudaMemoryResource(), initial_pool_size=size)
    )
    return {"memory_resource": "PoolMemoryResource", "pool_bytes": size}


if __name__ == "__main__":
    setup()
    script = sys.argv[1]
    sys.argv = sys.argv[1:]
    runpy.run_path(script, run_name="__main__")
