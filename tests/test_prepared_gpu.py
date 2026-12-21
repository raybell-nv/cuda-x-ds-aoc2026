"""GPU kernels, mapped results, and replay with changed inputs."""

import os
import unittest

import numpy as np

import prepared_gpu as prepared


@unittest.skipUnless(os.environ.get("PREPARED_TEST_GPU") == "1", "requires CUDA")
class TestPreparedGpu(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import cupy as cp

        cls.cp = cp

    def test_replay_recomputes_from_changed_input(self):
        cp = self.cp
        x = cp.arange(65, dtype=cp.int64)
        plan = prepared.Plan(lambda: x.sum())
        self.assertEqual(plan.solve().item(), sum(range(65)))
        x.fill(7)
        cp.cuda.get_current_stream().synchronize()
        self.assertEqual(plan.solve().item(), 65 * 7)

    def test_mapped_waypoints_with_changed_ranks(self):
        import day02

        cp = self.cp
        kernel = cp.RawKernel(prepared.WAYPOINTS, "waypoints")
        rng = np.random.default_rng(2026)
        for size in (1, 31, 32, 33, 994, 4097):
            ranks = rng.integers(0, 6, size, dtype=np.uint8)
            x = cp.asarray(ranks)
            for part in (1, 2):

                def launch(out, part=part, x=x, size=size):
                    kernel((1,), (32,), (x, np.int32(size), np.int32(part), out))

                plan = prepared.Plan(prepared.MappedCall(launch, (), np.int64))
                self.assertEqual(plan.solve().item(), day02.reference(ranks, part))
                changed = np.zeros_like(ranks)
                x.set(changed)
                cp.cuda.get_current_stream().synchronize()
                self.assertEqual(plan.solve().item(), day02.reference(changed, part))
                x.set(ranks)

    def test_histogram_counts_fresh_ids_and_breaks_ties(self):
        cp = self.cp
        kernel = cp.RawKernel(prepared.SMALL_HISTOGRAM, "top_ids")
        rng = np.random.default_rng(2026)
        ids = cp.zeros(1993, cp.int64)
        plan = prepared.Plan(
            prepared.MappedCall(
                lambda out: kernel((1,), (256,), (ids, np.int32(len(ids)), out)),
                (3,),
                np.int64,
            )
        )
        for _ in range(8):
            host = rng.integers(0, 1024, len(ids), dtype=np.int64)
            ids.set(host)
            cp.cuda.get_current_stream().synchronize()
            counts = np.bincount(host, minlength=1024)
            expected = sorted(np.lexsort((np.arange(1024), -counts))[:3])
            np.testing.assert_array_equal(plan.solve(), expected)

    def test_shared_room_distances_match_cpu(self):
        import day10

        cp = self.cp
        kernel = cp.RawKernel(prepared.SHARED_ROOMS, "shared_rooms")
        for count in (1, 8, 64):
            problem = day10.synthetic(count, np.random.default_rng(2026 + count))
            moves, robots = cp.asarray(problem.moves), cp.asarray(problem.robots)
            out = cp.empty(len(moves), cp.int32)
            max_room = int(np.diff(np.append(problem.robots[:, 0], len(moves))).max())
            kernel(
                (len(robots),),
                (32,),
                (moves, robots, np.int32(len(robots)), np.int32(len(moves)), out),
                shared_mem=24 * max_room,
            )
            np.testing.assert_array_equal(
                out.get(), day10.distances(problem.moves, problem.robots)
            )

    def test_warp_equations_match_cpu(self):
        import day07

        cp = self.cp
        kernel = cp.RawKernel(
            day07.CUDA.replace("__syncthreads()", "__syncwarp()"), "isolate"
        )
        for part in (1, 2):
            for seed in (12, 2026, 9000):
                batch, n, _ = day07.synthetic(part, 4, seed)
                for rows in batch:
                    x, out = cp.asarray(rows), cp.empty((1, 2), cp.float64)
                    kernel(
                        (1,),
                        (32,),
                        (x, np.int32(len(rows)), np.int32(n), out),
                        shared_mem=20 * n + 4 * len(rows),
                    )
                    np.testing.assert_array_equal(
                        out.get().ravel(), day07.cpu_solve(rows, n)
                    )


if __name__ == "__main__":
    unittest.main()
